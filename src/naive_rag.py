"""
Naive RAG baseline for the benchmark: ONE hybrid search with the raw question, ONE LLM call, no agent.

Fairness: it uses the SAME search function, the SAME top-k, the SAME synthesizer prompt and the SAME
finalize step as the agent. The only differences are the agentic parts (planner, tool-calling workers,
verifier) - which is exactly what the benchmark should measure.
"""
from src import config
from src.nodes import finalize, synthesizer
from src.tools import chunk_evidence
from src.vectorstore import hybrid_search


def _merge(state: dict, update: dict) -> dict:
    for key, value in update.items():
        if key in ("usage", "trace"):
            state[key] = state.get(key, []) + value        # same behaviour as the graph's list reducers
        else:
            state[key] = value
    return state


def run_naive(question: str, top_k: int = config.DEFAULT_TOP_K) -> dict:
    evidence = [chunk_evidence(h) for h in hybrid_search(question, top_k=top_k)]
    state = {"question": question, "evidence": evidence, "sub_queries": [question],
             "worker_reports": [], "verify_retries": 0, "usage": [], "trace": []}
    state = _merge(state, synthesizer(state))
    state["verification"] = {"is_grounded": True, "status": "none", "feedback": ""}   # no verifier here
    return _merge(state, finalize(state))
