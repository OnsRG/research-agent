"""
Run the benchmark for ONE configuration. Resumable: finished questions are cached in
eval/results/<config>.jsonl, so a crash or a daily-quota stop never loses work.

    python -m eval.run_eval --config naive          # baseline: 1 search + 1 LLM call
    python -m eval.run_eval --config full           # the whole agent
    python -m eval.run_eval --config no_planner     # ablations
    python -m eval.run_eval --config no_get_page
    python -m eval.run_eval --config no_verifier

Useful options:
    --dry-run            show what would run and a token estimate (no API calls)
    --limit 5            only the first 5 questions that still need work
    --subset ablation    only the 12 questions marked for ablations (use this for the ablation configs)
    --ids s01,m02        only these questions          --types single_hop,unanswerable
    --sequential         workers one after another (fewer 429 errors)
    --no-judge           skip the judge (run it later: run again without this flag)
    --fresh              delete the cache for this config first

Search runs with allow_web_search=False: this is the CLOSED-corpus benchmark.
"""
import argparse
import json
import os
import sys
import time
from datetime import date
from pathlib import Path

from eval.dataset import hit_rate, load_dataset
from eval.judge import judge_answer
from src import config
from src.resilience import DailyLimitError

CONFIGS = {
    "naive":        None,
    "full":         dict(use_planner=True,  use_verifier=True,  use_get_page=True),
    "no_planner":   dict(use_planner=False, use_verifier=True,  use_get_page=True),
    "no_get_page":  dict(use_planner=True,  use_verifier=True,  use_get_page=False),
    "no_verifier":  dict(use_planner=True,  use_verifier=False, use_get_page=True),
}

# Rough tokens per question, used only for --dry-run when no measured numbers exist yet
DEFAULT_TOKENS = {"naive": 3_000, "agent": 20_000, "judge": 3_000}
DEFAULT_CALLS = {"naive": 1, "agent": 11, "judge": 1}


def make_system(config_name: str, sequential: bool):
    """Return a function question -> state (state['final'] is the clean result)."""
    if config_name == "naive":
        from src.naive_rag import run_naive
        return run_naive
    from src.graph import run_agent
    flags = CONFIGS[config_name]
    return lambda question: run_agent(question, allow_web_search=False, parallel=not sequential, **flags)


# ---------------------------------------------------------------- cache

def load_cache(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    return {r["id"]: r for r in (json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip())}


def save_cache(path: Path, records: dict[str, dict], order: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text("\n".join(json.dumps(records[i], ensure_ascii=False) for i in order if i in records) + "\n",
                   encoding="utf-8")
    os.replace(tmp, path)                          # atomic: a crash can never leave half a file


# ---------------------------------------------------------------- one question

def run_one(item: dict, system_fn, config_name: str, pages=None) -> dict:
    started = time.time()
    record = {"id": item["id"], "type": item["type"], "question": item["question"],
              "gold_answer": item["gold_answer"], "config": config_name, "error": None, "judge": None}
    try:
        final = system_fn(item["question"])["final"]
    except DailyLimitError:
        raise
    except Exception as error:                     # one bad question must not stop the benchmark
        record.update(answer="", abstained=True, partial=False, verification_status="crashed", citations=[],
                      evidence=[], sub_queries=[], llm_calls=0, input_tokens=0, output_tokens=0,
                      hit_rate=None, error=f"{type(error).__name__}: {error}"[:300],
                      latency_s=round(time.time() - started, 1))
        return record
    record.update(
        answer=final["answer"], abstained=final["abstained"], partial=final.get("partial", False),
        verification_status=final["verification_status"], citations=final["citations"],
        evidence=final["evidence"], sub_queries=final["sub_queries"], llm_calls=final["llm_calls"],
        input_tokens=final["input_tokens"], output_tokens=final["output_tokens"],
        hit_rate=hit_rate(item, final["evidence"], pages) if item["type"] != "unanswerable" else None,
        latency_s=round(time.time() - started, 1))
    return record


def needs_judge(record: dict) -> bool:
    return record["type"] != "unanswerable" and not record.get("error") and record.get("judge") is None


# ---------------------------------------------------------------- the loop

def run(config_name: str, items: list[dict], results_dir: Path, system_fn, judge_fn=judge_answer,
        use_judge: bool = True, limit: int | None = None, log=print, pages=None) -> dict:
    """Returns {"records": {...}, "stopped_by_quota": bool}. Progress is saved after every step."""
    path = results_dir / f"{config_name}.jsonl"
    order = [i["id"] for i in items]
    records = {k: v for k, v in load_cache(path).items() if k in order}
    by_id = {i["id"]: i for i in items}
    ran, stopped = 0, False
    try:
        for item in items:
            record = records.get(item["id"])
            if record is None or record.get("error"):
                if limit is not None and ran >= limit:
                    continue
                log(f"[{config_name}] {item['id']} ({item['type']}) running ...")
                record = run_one(item, system_fn, config_name, pages)
                records[item["id"]] = record
                ran += 1
                save_cache(path, records, order)
                log(f"    {record['latency_s']}s, {record['llm_calls']} calls, "
                    f"{'ABSTAINED' if record['abstained'] else 'answered'}"
                    f"{', ERROR ' + record['error'] if record['error'] else ''}")
            if use_judge and needs_judge(record):
                log(f"[{config_name}] {item['id']} judging ...")
                record["judge"] = judge_fn(by_id[item["id"]], {
                    "abstained": record["abstained"], "answer": record["answer"],
                    "citations": record["citations"], "evidence": record["evidence"]})
                save_cache(path, records, order)
    except DailyLimitError as error:
        stopped = True
        log(f"\nSTOPPED: {error}\nProgress is saved in {path}. Run the same command again later to resume.")
    return {"records": records, "stopped_by_quota": stopped}


def write_meta(results_dir: Path, config_name: str, sequential: bool) -> None:
    from src.llm import llm_info
    meta = {"config": config_name, "date": date.today().isoformat(), "sequential": sequential,
            "models": {role: "/".join(llm_info(role)) for role in ("planner", "worker", "synthesizer", "verifier", "judge")},
            "top_k": config.DEFAULT_TOP_K, "max_worker_steps": config.MAX_WORKER_STEPS,
            "max_sub_queries": config.MAX_SUB_QUERIES, "allow_web_search": False}
    (results_dir / f"{config_name}.meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def dry_run(config_name: str, items: list[dict], cache: dict, use_judge: bool,
            daily_requests: int, daily_tokens: int) -> None:
    kind = "naive" if config_name == "naive" else "agent"
    todo = [i for i in items if i["id"] not in cache or cache[i["id"]].get("error")]
    to_judge = [i for i in items if i["type"] != "unanswerable"
                and (i["id"] not in cache or cache[i["id"]].get("judge") is None)] if use_judge else []
    done = [r for r in cache.values() if not r.get("error")]
    tokens_q = sum(r["input_tokens"] + r["output_tokens"] for r in done) / len(done) if done else DEFAULT_TOKENS[kind]
    calls_q = sum(r["llm_calls"] for r in done) / len(done) if done else DEFAULT_CALLS[kind]
    tokens = len(todo) * tokens_q + len(to_judge) * DEFAULT_TOKENS["judge"]
    calls = len(todo) * calls_q + len(to_judge) * DEFAULT_CALLS["judge"]
    days = max(tokens / daily_tokens, calls / daily_requests)
    src = "measured" if done else "rough default"
    print(f"{config_name}: {len(todo)} question(s) to run, {len(to_judge)} to judge")
    print(f"  per question: ~{tokens_q:,.0f} tokens, ~{calls_q:.0f} LLM calls ({src})")
    print(f"  total: ~{tokens:,.0f} tokens, ~{calls:,.0f} requests")
    print(f"  vs. a quota of {daily_requests} requests and {daily_tokens:,} tokens per day on ONE model: "
          f"~{days:.1f} day(s) if everything uses one model")
    print("  Options: --limit N per day and resume the next day / give each role its own model or provider "
          "(.env.example) / run the eval on a provider with a larger quota.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, choices=list(CONFIGS))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--subset", choices=["ablation"])
    parser.add_argument("--ids")
    parser.add_argument("--daily-requests", type=int, default=100, help="your quota, for --dry-run (default: Groq gpt-oss-120b free)")
    parser.add_argument("--daily-tokens", type=int, default=200_000)
    parser.add_argument("--types")
    parser.add_argument("--sequential", action="store_true")
    parser.add_argument("--no-judge", action="store_true")
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--results-dir", type=Path, help="directory for this run's cached results")
    args = parser.parse_args()

    items = load_dataset()
    if args.subset == "ablation":
        items = [i for i in items if i.get("ablation")]
    if args.ids:
        items = [i for i in items if i["id"] in args.ids.split(",")]
    if args.types:
        items = [i for i in items if i["type"] in args.types.split(",")]

    results_dir = args.results_dir.resolve() if args.results_dir else config.RESULTS_DIR
    path = results_dir / f"{args.config}.jsonl"
    if args.fresh and path.exists():
        path.unlink()

    if args.dry_run:
        dry_run(args.config, items, load_cache(path), not args.no_judge, args.daily_requests, args.daily_tokens)
        return

    results_dir.mkdir(parents=True, exist_ok=True)
    write_meta(results_dir, args.config, args.sequential)
    outcome = run(args.config, items, results_dir, make_system(args.config, args.sequential),
                  use_judge=not args.no_judge, limit=args.limit)
    from eval.metrics import summarize
    summary = summarize(list(outcome["records"].values()))
    print("\n" + json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in summary.items()}, indent=2))
    print("\nNext: python -m eval.report")
    if outcome["stopped_by_quota"]:
        sys.exit(2)


if __name__ == "__main__":
    main()
