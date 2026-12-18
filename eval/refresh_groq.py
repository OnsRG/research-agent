"""Rerun the nine Groq questions with Kimi in staging, then merge explicitly.

    python -m eval.refresh_groq
    python -m eval.refresh_groq --merge

The first command makes paid API calls. The second only updates local files.
"""
import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path
from shutil import copy2

from eval.dataset import load_dataset
from eval.run_eval import load_cache, make_system, run, save_cache, write_meta
from src import config
from src.llm import llm_info


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--merge", action="store_true", help="merge completed staged records locally")
    parser.add_argument("--dry-run", action="store_true", help="show the target IDs without API calls")
    args = parser.parse_args()
    if args.merge and args.dry_run:
        parser.error("Choose either --merge or --dry-run.")

    active = config.RESULTS_DIR / "full.jsonl"
    active_meta = config.RESULTS_DIR / "full.meta.json"
    original = config.EVAL_DIR / "backups" / "groq" / "full.jsonl"
    stage = config.EVAL_DIR / "reruns" / "kimi_k3_first9"
    marker = stage / "source.sha256"
    ids = set(load_cache(original))
    if ids != {f"s{i:02d}" for i in range(1, 10)}:
        raise SystemExit("The Groq backup does not contain exactly s01 through s09. Stopping.")
    items = load_dataset()
    order = [item["id"] for item in items]
    current = load_cache(active)
    if set(current) != set(order) or len(order) != len(set(order)):
        raise SystemExit("The active full results do not match the complete dataset. Stopping.")
    roles = ("planner", "worker", "synthesizer", "verifier", "judge")
    models = {role: "/".join(llm_info(role)) for role in roles}
    if any(model != "moonshot/kimi-k3" for model in models.values()):
        raise SystemExit("Configure all roles for moonshot/kimi-k3 before continuing.")
    if json.loads(active_meta.read_text(encoding="utf-8"))["models"] != models:
        raise SystemExit("Active metadata differs from the configured Kimi roles. Stopping.")
    if args.dry_run:
        print("Would rerun with Kimi only: " + ", ".join(sorted(ids)))
        print(f"The other {len(current) - len(ids)} records will be preserved.")
        return

    if marker.exists():
        if marker.read_text(encoding="utf-8").strip() != digest(active):
            raise SystemExit("Active results changed since staging began. Stopping.")
        stage_meta = json.loads((stage / "full.meta.json").read_text(encoding="utf-8"))
        if stage_meta["models"] != models:
            raise SystemExit("Staged model metadata differs. Stopping.")
    elif args.merge or stage.exists():
        raise SystemExit("Staging is missing its source marker. Stopping.")
    else:
        stage.mkdir(parents=True)
        write_meta(stage, "full", True)
        marker.write_text(digest(active), encoding="utf-8")

    staged = load_cache(stage / "full.jsonl")
    if not set(staged).issubset(ids):
        raise SystemExit("Staging contains unexpected question IDs. Stopping.")
    if not args.merge:
        print(f"Running only {len(ids)} questions in {stage}")
        outcome = run("full", [i for i in items if i["id"] in ids], stage,
                      make_system("full", sequential=True))
        if outcome["stopped_by_quota"]:
            raise SystemExit(2)
        print("When all nine records are complete, run python -m eval.refresh_groq --merge")
        return

    if set(staged) != ids or any(r.get("error") or not r.get("judge") for r in staged.values()):
        raise SystemExit("The nine staged records must all succeed and have judge results. Stopping.")
    backup = config.EVAL_DIR / "backups" / ("before_kimi_merge_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    backup.mkdir(parents=True)
    copy2(active, backup / active.name)
    copy2(active_meta, backup / active_meta.name)
    current.update(staged)
    save_cache(active, current, order)
    print(f"Replaced {len(staged)} records. The previous results are backed up in {backup}")


if __name__ == "__main__":
    main()
