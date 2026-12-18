"""
Turn per-question records into the benchmark numbers.

Answerable questions (single_hop, multi_hop):
  retrieval_hit_rate : did the evidence include a gold page? (partial credit for multi-hop)
  correctness        : judge score 0 / 0.5 / 1 (an abstention or a crash counts as 0)
  false_abstention   : the system refused although the documents contain the answer
  faithfulness       : share of cited claims that the cited evidence really supports
Unanswerable questions:
  abstention_accuracy: the system refused (partial answers and normal answers count as NOT refusing)
All questions:
  latency, tokens, estimated cost, LLM calls
"""
from src import config


def _mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def cost_usd(input_tokens: int, output_tokens: int) -> float:
    return (input_tokens * config.PRICE_INPUT_PER_M + output_tokens * config.PRICE_OUTPUT_PER_M) / 1_000_000


def summarize(records: list[dict]) -> dict:
    answerable = [r for r in records if r["type"] != "unanswerable"]
    unanswerable = [r for r in records if r["type"] == "unanswerable"]
    judged = [r for r in answerable if r.get("judge")]

    def correctness(rows):
        return _mean([r["judge"]["correctness"] for r in rows if r.get("judge")])

    faithfulness = _mean([
        sum(r["judge"]["claim_support"]) / len(r["judge"]["claim_support"])
        for r in judged if r["judge"]["claim_support"]])

    tokens = [r["input_tokens"] + r["output_tokens"] for r in records]
    costs = [cost_usd(r["input_tokens"], r["output_tokens"]) for r in records]
    return {
        "n": len(records),
        "n_answerable": len(answerable),
        "n_unanswerable": len(unanswerable),
        "n_judged": len(judged),
        "n_errors": sum(bool(r.get("error")) for r in records),
        "retrieval_hit_rate": _mean([r.get("hit_rate") for r in answerable]),
        "correctness": correctness(answerable),
        "correctness_single": correctness([r for r in answerable if r["type"] == "single_hop"]),
        "correctness_multi": correctness([r for r in answerable if r["type"] == "multi_hop"]),
        "faithfulness": faithfulness,
        "abstention_accuracy": _mean([float(r["abstained"]) for r in unanswerable]),
        "false_abstention": _mean([float(r["abstained"]) for r in answerable]),
        "partial_rate": _mean([float(r.get("partial", False)) for r in records]),
        "latency_s": _mean([r["latency_s"] for r in records]),
        "tokens": _mean(tokens),
        "cost_usd": _mean(costs),
        "llm_calls": _mean([r["llm_calls"] for r in records]),
    }
