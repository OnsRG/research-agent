"""
LLM-as-a-judge: ONE call per answered question gives
  - correctness (1.0 / 0.5 / 0.0) against the gold answer
  - claim_support: is each cited claim really stated by the evidence it cites (-> citation faithfulness)

It is independent of the agent's own verifier (the verifier is one of the things being measured).
Tip: use a DIFFERENT model for the judge than for the agent (LLM_JUDGE_PROVIDER / LLM_JUDGE_MODEL in .env),
because models tend to favour their own style of answer. Then check ~10 answers by hand (eval.review_sample).
"""
from pydantic import BaseModel, Field

from src import prompts
from src.nodes import _short, _structured_call


class JudgeResult(BaseModel):
    correctness: float = Field(description="1.0, 0.5 or 0.0")
    reason: str
    claim_support: list[bool]


def judge_answer(item: dict, final: dict) -> dict:
    """Return {"correctness", "claim_support", "reason"}. Raises DailyLimitError when the quota is gone."""
    if final["abstained"]:                                   # nothing to grade: no API call
        return {"correctness": 0.0, "claim_support": [], "reason": "system abstained"}

    evidence = {e["id"]: e for e in final.get("evidence", [])}
    claims = final["citations"]
    block = "\n\n".join(
        f"CLAIM {i}: {c['claim']}\nEVIDENCE [{c['id']}]: {_short(evidence.get(c['id'], {}).get('text', ''), 200)}"
        for i, c in enumerate(claims, start=1)) or "(the answer cites nothing)"
    prompt = prompts.JUDGE.format(question=item["question"], gold=item["gold_answer"],
                                  answer=final["answer"], claims=block, n_claims=len(claims))
    parsed, _usage, error = _structured_call(JudgeResult, prompt, "judge", "judge")
    if parsed is None:
        raise RuntimeError(f"judge failed: {error}")

    score = min((0.0, 0.5, 1.0), key=lambda s: abs(s - parsed.correctness))      # snap to 0 / 0.5 / 1
    support = list(parsed.claim_support)[: len(claims)]
    support += [False] * (len(claims) - len(support))                            # missing verdicts = unsupported
    return {"correctness": score, "claim_support": support, "reason": parsed.reason}
