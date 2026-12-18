"""
Check that the LLM judge can be trusted: grade ~10 answers yourself, then compare with the judge.

    python -m eval.review_sample --config full -n 10         # writes eval/review_full.csv
    (open the CSV, fill the human_score column with 0, 0.5 or 1, save)
    python -m eval.review_sample --agreement eval/review_full.csv

Mention the agreement number in your README ("judge agreed with my grading on 9/10 answers").
"""
import argparse
import csv
import random

from src import config
from eval.report import load_all

parser = argparse.ArgumentParser()
parser.add_argument("--config", default="full")
parser.add_argument("-n", type=int, default=10)
parser.add_argument("--agreement", metavar="CSV")
args = parser.parse_args()

if args.agreement:
    with open(args.agreement, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["human_score"].strip()]
    if not rows:
        raise SystemExit("Fill the human_score column first.")
    same = sum(float(r["human_score"]) == float(r["judge_score"]) for r in rows)
    diff = sum(abs(float(r["human_score"]) - float(r["judge_score"])) for r in rows) / len(rows)
    print(f"Exact agreement: {same}/{len(rows)} ({100 * same / len(rows):.0f}%), mean absolute difference {diff:.2f}")
else:
    rows = [r for r in load_all().get(args.config, []) if r["type"] != "unanswerable" and r.get("judge")]
    random.Random(0).shuffle(rows)                       # fixed seed: same sample every time
    out = config.EVAL_DIR / f"review_{args.config}.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "question", "gold_answer", "system_answer", "judge_score", "judge_reason", "human_score"])
        for r in rows[: args.n]:
            writer.writerow([r["id"], r["question"], r["gold_answer"], r["answer"],
                             r["judge"]["correctness"], r["judge"]["reason"], ""])
    print(f"Wrote {out}. Fill human_score (0, 0.5 or 1), then run with --agreement {out}")
