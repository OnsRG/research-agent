"""API and UI tests (offline, fake LLM)."""
import json

from pathlib import Path

from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from src import api, config
from src.render import number_citations, status_badge
from src.resilience import DailyLimitError
from tests.conftest import FakeLLM

EVIDENCE = [{"id": "react_2210.03629#p1c0", "origin": "corpus", "source": "r.pdf", "title": "ReAct", "page": 1, "text": "t1"},
            {"id": "self_rag#p3c1", "origin": "corpus", "source": "s.pdf", "title": "Self-RAG", "page": 3, "text": "t2"}]


# ---------------------------------------------------------------- render helpers

def test_citations_are_numbered_in_order_of_first_use():
    text, sources = number_citations("B [self_rag#p3c1]. A [react_2210.03629#p1c0, self_rag#p3c1]. See [note].", EVIDENCE)
    assert text == "B [1]. A [2, 1]. See [note]."                 # "[note]" is not a citation: untouched
    assert [s["title"] for s in sources] == ["Self-RAG", "ReAct"] and sources[0]["n"] == 1


def test_unknown_ids_are_left_alone():
    text, sources = number_citations("Claim [made_up#p9c9].", EVIDENCE)
    assert text == "Claim [made_up#p9c9]." and sources == []


def test_status_badges():
    assert status_badge({"abstained": True, "verification_status": "x"})[1] == "error"
    assert status_badge({"abstained": False, "verification_status": "passed"})[1] == "success"
    assert status_badge({"abstained": False, "verification_status": "partial"})[1] == "warning"
    assert status_badge({"abstained": False, "verification_status": "none"})[1] == "info"


# ---------------------------------------------------------------- API

APP = str(Path(__file__).resolve().parent.parent / "app.py")
client = TestClient(api.app)


def test_health_and_validation():
    assert client.get("/health").json() == {"status": "ok"}
    assert client.post("/ask", json={"question": "x"}).status_code == 422          # too short


def test_ask_returns_final_and_trace():
    body = client.post("/ask", json={"question": "What is ReAct?", "sequential": True}).json()
    assert body["final"]["verification_status"] == "passed" and body["final"]["citations"]
    assert [t["node"] for t in body["trace"]][0] == "planner" and body["trace"][-1]["node"] == "finalize"


def parse_sse(text: str) -> list[tuple[str, dict]]:
    events = []
    for block in text.strip().split("\n\n"):
        name, data = block.split("\n", 1)
        events.append((name.removeprefix("event: "), json.loads(data.removeprefix("data: "))))
    return events


def test_stream_sends_node_events_then_final():
    response = client.post("/ask/stream", json={"question": "What is ReAct?"})
    assert response.headers["content-type"].startswith("text/event-stream")
    events = parse_sse(response.text)
    names = [e[0] for e in events]
    assert names[-1] == "final" and names.count("node") >= 4
    assert events[0][1]["node"] == "planner" and events[-1][1]["answer"]


def test_daily_limit_becomes_429_and_a_stream_error():
    FakeLLM.worker_error = RuntimeError("Rate limit: tokens per day (TPD): Limit 200000, Used 199999")
    assert client.post("/ask", json={"question": "What is ReAct?"}).status_code == 429
    events = parse_sse(client.post("/ask/stream", json={"question": "What is ReAct?"}).text)
    assert events[-1][0] == "error" and events[-1][1]["kind"] == "daily_limit"


def test_papers_endpoint_reads_the_index_file(monkeypatch, tmp_path):
    f = tmp_path / "papers.json"
    f.write_text(json.dumps([{"source": "a.pdf", "title": "A", "pages": 3}]))
    monkeypatch.setattr(config, "PAPERS_FILE", f)
    assert client.get("/papers").json()[0]["title"] == "A"
    monkeypatch.setattr(config, "PAPERS_FILE", tmp_path / "missing.json")
    assert client.get("/papers").status_code == 503


# ---------------------------------------------------------------- Streamlit app

def test_streamlit_app_runs_and_shows_answer_and_trace():
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    at.text_input(key="question").set_value("What is ReAct?").run()
    at.button[next(i for i, b in enumerate(at.button) if b.label == "Ask")].click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("Verified" in s.value for s in at.success)             # status badge
    assert any("[1]" in m.value for m in at.markdown)                 # numbered citation in the answer
    assert any("Agent trace" in e.label for e in at.expander)
    assert len(at.metric) == 4


def test_streamlit_app_shows_a_friendly_message_on_daily_limit():
    FakeLLM.worker_error = RuntimeError("Rate limit: tokens per day (TPD): Limit 200000, Used 199999")
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.text_input(key="question").set_value("What is ReAct?").run()
    at.button[next(i for i, b in enumerate(at.button) if b.label == "Ask")].click().run()
    assert any("quota" in e.value.lower() for e in at.error)
