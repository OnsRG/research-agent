"""
Ask the agent a question from the terminal.

    python -m scripts.ask "What is ReAct?"
    python -m scripts.ask "Compare Self-RAG and Corrective RAG" --trace
    python -m scripts.ask "..." --web            # allow web search
    python -m scripts.ask "..." --no-planner     # ablation
    python -m scripts.ask "..." --no-verifier    # ablation
    python -m scripts.ask "..." --no-get-page    # ablation
    python -m scripts.ask "..." --sequential     # workers one by one (debugging / rate limits)
    python -m scripts.ask "..." --json out.json  # save the full state
"""
import argparse
import json
import time

from src.graph import run_agent
from src.resilience import DailyLimitError

parser = argparse.ArgumentParser()
parser.add_argument("question")
parser.add_argument("--web", action="store_true")
parser.add_argument("--no-planner", action="store_true")
parser.add_argument("--no-verifier", action="store_true")
parser.add_argument("--no-get-page", action="store_true")
parser.add_argument("--sequential", action="store_true")
parser.add_argument("--trace", action="store_true", help="print every step of every node")
parser.add_argument("--json", metavar="FILE")
args = parser.parse_args()

start = time.time()
try:
    state = run_agent(args.question, allow_web_search=args.web, use_planner=not args.no_planner,
                      use_verifier=not args.no_verifier, use_get_page=not args.no_get_page,
                      parallel=not args.sequential)
except DailyLimitError as error:
    raise SystemExit(f"\nSTOPPED: {error}")
elapsed = time.time() - start
final = state["final"]

print("=" * 80)
print(f"QUESTION: {final['question']}")
print(f"SUB-QUERIES: {final['sub_queries']}")
for report in final["worker_reports"]:
    print(f"  - [{report['status']}] {report['sub_query']} ({report['steps_used']} steps)")
    print(f"      queries: {report['queries_tried']}")
    print(f"      note: {report['note']}")

if args.trace:
    print("-" * 80 + "\nTRACE")
    for t in state["trace"]:
        print(f"  {t['node']:<17} {t['ms']:>6} ms  {t['detail']}")
        for step in t.get("steps", []):
            print(f"  {'':<26}{step}")

print("-" * 80)
print(f"ANSWER ({'ABSTAINED' if final['abstained'] else 'partial' if final['partial'] else 'answered'}, "
      f"verification: {final['verification_status']}, retries: {final['verify_retries']}):\n")
print(final["answer"])
if final["citations"]:
    print("\nSOURCES:")
    for c in {c["id"]: c for c in final["citations"]}.values():
        where = c["source"] if c["origin"] == "web" else f"{c['title']}, p.{c['page']}"
        print(f"  [{c['id']}] {where}")
if final["unverified_draft"]:
    print(f"\n(Rejected draft, failed verification:)\n{final['unverified_draft']}")
print("-" * 80)
print(f"{elapsed:.1f}s | {final['llm_calls']} LLM calls | "
      f"{final['input_tokens']} input + {final['output_tokens']} output tokens")

if args.json:
    with open(args.json, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2, ensure_ascii=False, default=str)
    print(f"Full state saved to {args.json}")
