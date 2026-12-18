"""Shared fake LLM + fake search for offline tests. No API key, no Qdrant, runs in seconds."""
import json
import re

import pytest
from langchain_core.messages import AIMessage, ToolMessage

import src.nodes as nodes
import src.tools as tools
from src.state import FinalAnswer, Plan, VerificationResult, WorkerSelection

PAPERS = [{"source": "react_2210.03629.pdf", "title": "ReAct", "pages": 10},
          {"source": "selfrag_2310.11511.pdf", "title": "Self-RAG", "pages": 12}]

USAGE = {"input_tokens": 100, "output_tokens": 10, "total_tokens": 110}


class FakeLLM:
    """Plays every role. Behaviour is controlled by class attributes that each test can change."""
    sub_queries = ["What is ReAct?", "What is Self-RAG?"]
    search_results = True            # False -> search finds nothing
    repeat_query = False             # True -> worker repeats the same search once
    never_stop = False               # True -> worker keeps calling tools (budget exhaustion)
    worker_error = None              # an Exception instance raised by the worker's LLM call
    n_claims = 1                     # citations in the synthesized answer
    invent_id = False                # True -> synthesizer cites an id that does not exist
    verifier_script = None           # list of lists of bools, one list per verifier call (last one repeats)
    structured_fails = ()            # schema names whose structured output raises a 400 JSON error
    verify_calls = 0
    counter = 0

    def bind_tools(self, tool_list, **kwargs):
        return self

    def with_structured_output(self, schema, include_raw=False):
        return _FakeStructured(schema)

    def invoke(self, messages):
        # plain-JSON fallback: the prompt is a string that ends with a JSON schema
        if isinstance(messages, str):
            if "VerificationResult" in messages:
                return AIMessage(content='noise {"checks": [{"claim": "Answer.", "evidence_id": "x", '
                                         '"supported": true, "reason": "ok"}], "is_grounded": true, '
                                         '"feedback": ""} noise', usage_metadata=USAGE)
            return AIMessage(content="not json at all", usage_metadata=USAGE)

        if FakeLLM.worker_error is not None:
            raise FakeLLM.worker_error
        tool_msgs = [m for m in messages if isinstance(m, ToolMessage)]
        ids = re.findall(r"\[([^\]]+#p\d+c\d+)\]", " ".join(str(m.content) for m in tool_msgs))
        sub_query = messages[1].content.replace("Find evidence for: ", "")
        keep_going = (not tool_msgs) or FakeLLM.never_stop or (FakeLLM.repeat_query and len(tool_msgs) == 1)
        if keep_going:
            FakeLLM.counter += 1
            query = sub_query if (not FakeLLM.never_stop) else f"{sub_query} variant {FakeLLM.counter}"
            return AIMessage(content="", tool_calls=[{"name": "search_papers", "args": {"query": query},
                                                      "id": f"c{FakeLLM.counter}", "type": "tool_call"}],
                             usage_metadata=USAGE)
        relevant = ", ".join(dict.fromkeys(ids)) if ids else "NONE"
        return AIMessage(content=f"NOTE: done\nRELEVANT: {relevant}",
                         usage_metadata={"input_tokens": 200, "output_tokens": 20, "total_tokens": 220})


class _FakeStructured:
    def __init__(self, schema):
        self.schema = schema

    def invoke(self, prompt):
        name = self.schema.__name__
        if name in FakeLLM.structured_fails:
            raise RuntimeError("Error code: 400 - Failed to parse tool call arguments as JSON")
        raw = AIMessage(content="", usage_metadata={"input_tokens": 50, "output_tokens": 5, "total_tokens": 55})
        ids = re.findall(r"^\[([^\]]+)\]", prompt, re.MULTILINE)
        if self.schema is Plan:
            parsed = Plan(reasoning="test", sub_queries=FakeLLM.sub_queries)
        elif self.schema is WorkerSelection:
            parsed = WorkerSelection(note="picked after limit", relevant_ids=ids[:2])
        elif self.schema is FinalAnswer:
            cites = ["made_up#p99c9"] if FakeLLM.invent_id else ids[:FakeLLM.n_claims]
            parsed = FinalAnswer(answer="Answer " + " ".join(f"[{c}]" for c in cites) + ".",
                                 citations=[{"evidence_id": c, "claim": f"Claim {i}."} for i, c in enumerate(cites, 1)],
                                 abstained=False)
        elif self.schema is VerificationResult:
            FakeLLM.verify_calls += 1
            script = FakeLLM.verifier_script or [[True] * FakeLLM.n_claims]
            flags = script[min(FakeLLM.verify_calls, len(script)) - 1]
            parsed = VerificationResult(
                checks=[{"claim": f"Claim {i}.", "evidence_id": "x", "supported": ok, "reason": "test"}
                        for i, ok in enumerate(flags, 1)],
                is_grounded=all(flags), feedback="" if all(flags) else "Some claims are unsupported.")
        elif name == "JudgeResult":
            n_claims = prompt.count("\nCLAIM ") + (1 if prompt.count("CLAIM 1:") and not prompt.count("\nCLAIM ") else 0)
            parsed = self.schema(correctness=0.8, reason="looks right", claim_support=[True] * n_claims)
        else:
            raise AssertionError(f"unexpected schema {name}")
        return {"raw": raw, "parsed": parsed, "parsing_error": None}


def fake_search(query, top_k=5, source=None):
    if not FakeLLM.search_results:
        return []
    src = "selfrag_2310.11511.pdf" if "self-rag" in query.lower() else "react_2210.03629.pdf"
    # Both workers also get the SAME shared chunk -> tests duplicate removal
    return [{"source": src, "title": src, "page": 1, "chunk_index": 0, "text": f"About {query}", "score": 5.0},
            {"source": "react_2210.03629.pdf", "title": "ReAct", "page": 2, "chunk_index": 3,
             "text": "Shared chunk", "score": 4.0}]


@pytest.fixture(autouse=True)
def fakes(monkeypatch):
    defaults = dict(sub_queries=["What is ReAct?", "What is Self-RAG?"], search_results=True, repeat_query=False,
                    never_stop=False, worker_error=None, n_claims=1, invent_id=False, verifier_script=None,
                    structured_fails=(), verify_calls=0, counter=0)
    for attr, value in defaults.items():
        setattr(FakeLLM, attr, value)
    monkeypatch.setattr(nodes, "get_llm", lambda *a, **k: FakeLLM())
    monkeypatch.setattr(tools, "hybrid_search", fake_search)
    monkeypatch.setattr(tools, "_papers", lambda: PAPERS)
    monkeypatch.setattr("src.resilience._sleep", lambda s: None)   # retries must not slow the tests down
