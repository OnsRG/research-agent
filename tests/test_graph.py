"""
Graph tests with a scripted FAKE LLM and fake search (see conftest.py).
They test the WIRING and the failure handling, not answer quality.
"""
import pytest

from src.graph import run_agent, stream_agent
from src.resilience import DailyLimitError
from tests.conftest import FakeLLM


def test_two_parallel_workers_and_no_duplicate_evidence():
    state = run_agent("Compare ReAct and Self-RAG")
    assert len(state["worker_reports"]) == 2
    ids = [e["id"] for e in state["evidence"]]
    assert len(ids) == len(set(ids)) == 3          # shared chunk kept only once
    final = state["final"]
    assert not final["abstained"] and final["verification_status"] == "passed"
    assert final["citations"][0]["page"] == 1
    assert final["llm_calls"] > 0 and final["input_tokens"] > 0
    assert {e["id"] for e in final["evidence"]} == set(ids)      # evidence is exposed for UI and eval


def test_worker_finishes_normally_when_it_uses_all_tool_steps():
    """Regression: the final reply used to count as one of the steps, so every worker looked 'incomplete'."""
    FakeLLM.sub_queries = ["What is ReAct?"]
    FakeLLM.repeat_query = True                     # 2 tool steps, then the agent stops by itself
    state = run_agent("What is ReAct?")
    assert state["worker_reports"][0]["status"] == "found"


def test_budget_exhaustion_uses_a_fresh_selection_prompt():
    FakeLLM.sub_queries = ["What is ReAct?"]
    FakeLLM.never_stop = True                       # never writes a final reply
    state = run_agent("What is ReAct?")
    report = state["worker_reports"][0]
    assert report["status"] == "incomplete"
    assert report["note"] == "picked after limit"   # came from the WorkerSelection call, not a forced summary
    assert len(state["evidence"]) == 2
    assert state["final"]["abstained"] is False


def test_worker_llm_error_does_not_crash_the_run():
    FakeLLM.sub_queries = ["What is ReAct?"]
    FakeLLM.worker_error = RuntimeError("503 service unavailable")
    state = run_agent("What is ReAct?")
    assert state["worker_reports"][0]["status"] == "no_evidence"
    assert state["final"]["abstained"]


def test_daily_limit_stops_the_run_with_a_clear_error():
    FakeLLM.worker_error = RuntimeError("Rate limit reached on tokens per day (TPD): Limit 200000, Used 198830")
    with pytest.raises(DailyLimitError):
        run_agent("What is ReAct?")


def test_verifier_json_failure_falls_back_to_plain_json():
    FakeLLM.structured_fails = ("VerificationResult",)
    state = run_agent("What is ReAct?")
    assert state["final"]["verification_status"] == "passed"
    verifier_trace = [t for t in state["trace"] if t["node"] == "verifier"][0]
    assert "passed" in verifier_trace["detail"]


def test_planner_disabled_uses_one_worker():
    state = run_agent("What is ReAct?", use_planner=False)
    assert state["sub_queries"] == ["What is ReAct?"]
    assert len(state["worker_reports"]) == 1


def test_get_page_can_be_disabled_for_ablation(monkeypatch):
    seen = {}

    class Spy(FakeLLM):
        def bind_tools(self, tool_list, **kwargs):
            seen["tools"] = [t.name for t in tool_list]
            return self

    monkeypatch.setattr("src.nodes.get_llm", lambda *a, **k: Spy())
    run_agent("What is ReAct?", use_get_page=False)
    assert "get_page" not in seen["tools"] and "search_papers" in seen["tools"]


def test_verifier_failure_triggers_one_retry():
    FakeLLM.verifier_script = [[False], [True]]
    state = run_agent("What is ReAct?")
    assert state["final"]["verify_retries"] == 1
    assert state["final"]["verification_status"] == "passed"


def test_partial_answer_keeps_only_verified_claims():
    FakeLLM.n_claims = 2
    FakeLLM.verifier_script = [[True, False], [True, False]]   # claim 2 stays unsupported after the retry
    final = run_agent("What is ReAct?")["final"]
    assert final["verification_status"] == "partial" and final["partial"] and not final["abstained"]
    assert "Claim 1." in final["answer"] and "Claim 2." not in final["answer"]
    assert len(final["citations"]) == 1


def test_all_claims_unsupported_abstains():
    FakeLLM.verifier_script = [[False], [False]]
    final = run_agent("What is ReAct?")["final"]
    assert final["abstained"] and final["unverified_draft"] is not None


def test_invented_citation_id_ends_in_abstention():
    FakeLLM.invent_id = True                      # fails the rule check twice -> refuse
    final = run_agent("What is ReAct?")["final"]
    assert final["abstained"] and final["unverified_draft"] is not None


def test_no_evidence_abstains():
    FakeLLM.search_results = False
    state = run_agent("Something not in the papers")
    assert state["final"]["abstained"]
    assert all(r["status"] == "no_evidence" for r in state["final"]["worker_reports"])


def test_repeated_search_is_blocked():
    FakeLLM.sub_queries = ["What is ReAct?"]
    FakeLLM.repeat_query = True
    state = run_agent("What is ReAct?")
    worker_trace = [t for t in state["trace"] if t["node"] == "retrieval_worker"][0]
    assert any("BLOCKED (repeat)" in step for step in worker_trace["steps"])


def test_stream_yields_node_updates_and_final():
    updates = list(stream_agent("What is ReAct?"))
    nodes_seen = [name for update in updates for name in update]
    assert nodes_seen[0] == "planner" and nodes_seen[-1] == "finalize"
    assert "final" in updates[-1]["finalize"]
