"""
Phase 2 - Graph state and structured outputs.

Two kinds of objects live here:
1. TypedDicts  -> the data that flows through the LangGraph graph (state).
2. Pydantic    -> the exact JSON shape we force the LLM to return (structured output).

Graph (built in Phase 3):
    Planner -> [Send] retrieval_worker x N (parallel) -> Synthesizer -> Verifier -> Finalize
                                                          ^                |
                                                          +-- retry once --+
"""
import operator
from typing import Annotated, Literal, TypedDict

from pydantic import BaseModel, Field


# ================================================================ Evidence

class Evidence(TypedDict):
    """One piece of evidence found by a tool. The `id` is what the LLM cites."""
    id: str                         # "react_2210.03629#p1c0" (chunk), "react_2210.03629#p1" (page), "web#a1b2c3d4"
    origin: Literal["corpus", "web"]
    source: str                     # PDF file name, or URL for web results
    title: str
    page: int | None                # None for web results
    text: str
    score: float | None


def add_unique_evidence(existing: list[Evidence], new: list[Evidence]) -> list[Evidence]:
    """Reducer: parallel workers each add evidence; this merges their lists WITHOUT duplicates.

    LangGraph calls this automatically whenever a node returns {"evidence": [...]}.
    """
    seen = {e["id"] for e in existing}
    merged = list(existing)
    for item in new:
        if item["id"] not in seen:
            seen.add(item["id"])
            merged.append(item)
    return merged


# ================================================================ Graph state

class WorkerReport(TypedDict):
    """Short summary each retrieval worker returns about its own sub-query."""
    sub_query: str
    status: Literal["found", "incomplete", "no_evidence"]   # incomplete = hit max_steps
    steps_used: int
    queries_tried: list[str]
    note: str                                               # worker's one-line summary


class AgentState(TypedDict, total=False):
    # ---- input
    question: str
    allow_web_search: bool                       # False during the corpus benchmark
    use_planner: bool                            # ablation switch (False = 1 worker on the raw question)
    use_verifier: bool                           # ablation switch
    use_get_page: bool                           # ablation switch (False = workers cannot call get_page)

    # ---- planner
    sub_queries: list[str]

    # ---- workers (written in parallel -> need reducers)
    evidence: Annotated[list[Evidence], add_unique_evidence]
    worker_reports: Annotated[list[WorkerReport], operator.add]

    # ---- synthesizer + verifier
    answer: dict                                 # FinalAnswer.model_dump()
    verification: dict                           # VerificationResult.model_dump()
    verify_retries: int

    # ---- final output (built by the finalize node)
    final: dict

    # ---- observability
    trace: Annotated[list[dict], operator.add]   # one entry per node: what it did and how long it took
    usage: Annotated[list[dict], operator.add]   # tokens per LLM call (for cost in Phase 4)


class WorkerState(TypedDict):
    """Private input for one retrieval worker (sent with LangGraph's Send)."""
    question: str            # the full original question, for context
    sub_query: str           # the part this worker must answer
    allow_web_search: bool
    disabled_tools: list[str]   # tools the worker must not get (ablation)


# ================================================================ Structured LLM outputs

class Plan(BaseModel):
    """Planner output."""
    reasoning: str = Field(description="One or two sentences: is the question simple or does it need several parts?")
    sub_queries: list[str] = Field(
        description="1 sub-query for a simple question; 2-3 only for comparisons or multi-part questions. "
                    "Each sub-query must be a complete, specific search question."
    )


class WorkerSelection(BaseModel):
    """Used when a worker hits its step limit: pick the useful evidence from a fresh, short prompt."""
    note: str = Field(description="One sentence: what the evidence says about the sub-query, or 'No evidence found'")
    relevant_ids: list[str] = Field(description="Evidence ids that directly help, best first. Empty if none.")


class Citation(BaseModel):
    evidence_id: str = Field(description="Exact id of the evidence, e.g. 'react_2210.03629#p1c0'")
    claim: str = Field(description="The sentence of the answer that this evidence supports")


class FinalAnswer(BaseModel):
    """Synthesizer output."""
    answer: str = Field(description="Answer with inline citations like [react_2210.03629#p1c0]")
    citations: list[Citation]
    abstained: bool = Field(description="True if the evidence is not enough and the answer says so")


class ClaimCheck(BaseModel):
    claim: str
    evidence_id: str
    supported: bool = Field(description="True only if the cited evidence text clearly supports the claim")
    reason: str


class VerificationResult(BaseModel):
    """Verifier output."""
    checks: list[ClaimCheck]
    is_grounded: bool = Field(description="True if every claim is supported by its cited evidence")
    feedback: str = Field(description="If not grounded: what to fix. Empty if grounded.")
