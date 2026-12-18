"""Small display helpers shared by the Streamlit app (and testable without it)."""
import re

_BRACKET = re.compile(r"\[([^\[\]]+)\]")


def number_citations(answer: str, evidence: list[dict]) -> tuple[str, list[dict]]:
    """Replace raw evidence ids such as [react_2210.03629#p1c0] with numbers [1], [2]... in order of
    first appearance. Returns (text, sources) where sources are the evidence items that were cited."""
    by_id = {e["id"]: e for e in evidence}
    order: dict[str, int] = {}

    def replace(match: re.Match) -> str:
        parts = [p.strip() for p in re.split(r"[;,]", match.group(1)) if p.strip()]
        if not parts or not all(p in by_id for p in parts):
            return match.group(0)                    # not a citation: leave untouched
        numbers = []
        for part in parts:
            order.setdefault(part, len(order) + 1)
            numbers.append(order[part])
        return "[" + ", ".join(str(n) for n in numbers) + "]"

    text = _BRACKET.sub(replace, answer)
    sources = [{"n": n, **by_id[i]} for i, n in sorted(order.items(), key=lambda kv: kv[1])]
    return text, sources


def status_badge(final: dict) -> tuple[str, str]:
    """(label, kind) with kind in {'success','warning','error','info'} for the UI."""
    if final["abstained"]:
        return "Not answerable from the documents", "error"
    status = final["verification_status"]
    if status == "passed":
        return "Verified: every claim is supported by its cited passage", "success"
    if status == "partial":
        return "Partially verified: unsupported statements were removed", "warning"
    if status == "error":
        return "Unverified: the verifier failed on this run", "warning"
    if status == "none":
        return "No verification step (baseline mode)", "info"
    return "Verification skipped", "info"
