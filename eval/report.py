"""
Build the benchmark tables from eval/results/*.jsonl.

    python -m eval.report                    # print the tables
    python -m eval.report --write            # also save docs/results.md (paste it into the README)
"""
import argparse
import json
from pathlib import Path

from eval.metrics import summarize
from src import config

ORDER = ["naive", "full", "no_planner", "no_get_page", "no_verifier"]
LABELS = {"naive": "Naive RAG", "full": "Agentic RAG (full)", "no_planner": "  - without Planner",
          "no_get_page": "  - without get_page tool", "no_verifier": "  - without Verifier"}


def pct(value):
    return "n/a" if value is None else f"{100 * value:.0f}%"


def num(value, digits=1):
    return "n/a" if value is None else f"{value:.{digits}f}"


def load_all() -> dict[str, list[dict]]:
    results = {}
    for path in sorted(config.RESULTS_DIR.glob("*.jsonl")):
        rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
        if rows:
            results[path.stem] = rows
    return results


def table(rows: list[list[str]], header: list[str]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] + ["---:"] * (len(header) - 1)) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def _quality_row(label, s):
    return [label, str(s["n"]), pct(s["retrieval_hit_rate"]), pct(s["correctness_single"]),
            pct(s["correctness_multi"]), pct(s["correctness"]), pct(s["faithfulness"]),
            pct(s["abstention_accuracy"]), pct(s["false_abstention"])]


def _cost_row(label, s):
    return [label, num(s["latency_s"]), num(s["llm_calls"]),
            f"{s['tokens']:,.0f}" if s["tokens"] is not None else "n/a",
            pct(s["partial_rate"])]


def build_report(results: dict[str, list[dict]]) -> str:
    sums = {n: summarize(rows) for n, rows in results.items()}
    main = [n for n in ("naive", "full") if n in results]
    ablations = [n for n in ("no_planner", "no_get_page", "no_verifier") if n in results]

    lines = ["## Benchmark results", "",
             "Closed-corpus benchmark (web search off). Gold pages are found by text matching, not by the retriever. "
             "Correctness and faithfulness are scored by an LLM judge.", ""]
    if main:
        lines += ["### Naive RAG vs. Agentic RAG", "",
                  table([_quality_row(LABELS[n].strip(), sums[n]) for n in main],
                        ["Configuration", "Questions", "Retrieval hit", "Correct (single)", "Correct (multi-hop)",
                         "Correct (all)", "Citation faithfulness", "Abstains when unanswerable", "Wrongly abstains"]),
                  "", "### Speed and token usage", "",
                  table([_cost_row(LABELS[n].strip(), sums[n]) for n in main],
                        ["Configuration", "Latency (s)", "LLM calls", "Tokens / question",
                         "Partial answers"]), ""]

    if ablations and "full" in results:
        # Compare on the questions that EVERY ablation run has: same questions, same difficulty.
        common = set.intersection(*(({r["id"] for r in results[n]}) for n in ablations))
        base_rows = [r for r in results["full"] if r["id"] in common]
        base = summarize(base_rows)
        rows = [["Full agent", str(base["n"]), pct(base["correctness"]), pct(base["correctness_multi"]),
                 pct(base["faithfulness"]), pct(base["abstention_accuracy"]), num(base["latency_s"]),
                 f"{base['tokens']:,.0f}" if base["tokens"] is not None else "n/a"]]
        deltas = []
        for n in ablations:
            s = summarize([r for r in results[n] if r["id"] in common])
            rows.append([LABELS[n].strip(" -"), str(s["n"]), pct(s["correctness"]), pct(s["correctness_multi"]),
                         pct(s["faithfulness"]), pct(s["abstention_accuracy"]), num(s["latency_s"]),
                         f"{s['tokens']:,.0f}" if s["tokens"] is not None else "n/a"])
            deltas.append([LABELS[n].strip(" -")] + [
                "n/a" if None in (s[k], base[k]) else f"{100 * (base[k] - s[k]):+.0f} pts"
                for k in ("correctness", "correctness_multi", "faithfulness", "abstention_accuracy")] + [
                "n/a" if None in (s["latency_s"], base["latency_s"]) else f"{base['latency_s'] - s['latency_s']:+.1f} s"])
        count_label = "question" if len(common) == 1 else "questions"
        lines += [f"### Ablation: what does each component add? ({len(common)} {count_label}, the same for every row)", "",
                  table(rows, ["Configuration", "Questions", "Correct (all)", "Correct (multi-hop)", "Faithfulness",
                               "Abstains when unanswerable", "Latency (s)", "Tokens / question"]), "",
                  "Difference = full agent minus the ablated version. Positive: the component helps. "
                  "Negative: removing it helped. Latency: positive = removing the part saves that much time.", "",
                  table(deltas, ["Removed part", "Correctness", "Multi-hop correctness", "Faithfulness",
                                 "Abstention", "Latency saved"]), ""]

    errors = {n: s["n_errors"] for n, s in sums.items() if s["n_errors"]}
    unjudged = {n: s["n_answerable"] - s["n_judged"] for n, s in sums.items() if s["n_answerable"] > s["n_judged"]}
    notes = ["*Notes*",
             "- Results are from a small, closed-corpus dataset. Treat small gaps as noise.",
             "- Token and call counts describe the agent runs; judge usage and actual provider charges are not included."]
    if ablations and "full" in results and len(common) < 12:
        notes.append(f"- Ablations are preliminary. Only {len(common)} of the planned 12 questions are shared across the runs; component effects cannot be generalized.")
    if errors:
        notes.append(f"- Crashed questions (counted as wrong): {errors}")
    if unjudged:
        notes.append(f"- Answerable questions not judged yet (run again without --no-judge): {unjudged}")
    return "\n".join(lines + notes) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true", help="save docs/results.md")
    parser.add_argument("--results-dir", type=Path, help="read results from this directory")
    args = parser.parse_args()
    if args.results_dir:
        config.RESULTS_DIR = args.results_dir.resolve()
    results = load_all()
    if not results:
        raise SystemExit(f"No results in {config.RESULTS_DIR}. Run: python -m eval.run_eval --config naive")
    report = build_report(results)
    print(report)
    if args.write:
        out = config.ROOT / "docs" / "results.md"
        out.parent.mkdir(exist_ok=True)
        out.write_text(report, encoding="utf-8")
        print(f"Saved {out.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
