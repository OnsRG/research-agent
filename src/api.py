"""
FastAPI backend.

    uvicorn src.api:app --reload
    open http://127.0.0.1:8000/docs         (interactive documentation)

    POST /ask          -> final answer + citations + trace, as one JSON response
    POST /ask/stream   -> Server-Sent Events: one `node` event each time a graph node finishes,
                          then a `final` event (this is what a live UI would use)
    GET  /papers       -> the papers in the collection
    GET  /health

Local Qdrant allows ONE process at a time: do not run this API and the Streamlit app together
(app.py calls the graph directly). Stop one before starting the other.
"""
import json

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from src import config
from src.graph import run_agent, stream_agent
from src.resilience import DailyLimitError

app = FastAPI(title="Research Agent", description="Agentic RAG over a collection of AI research papers",
              version="1.0")


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    allow_web_search: bool = False
    use_planner: bool = True
    use_verifier: bool = True
    sequential: bool = Field(False, description="run workers one after another (fewer rate-limit errors)")

    def options(self) -> dict:
        return {"allow_web_search": self.allow_web_search, "use_planner": self.use_planner,
                "use_verifier": self.use_verifier, "parallel": not self.sequential}


def _sse(event: str, data) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False, default=str)}\n\n"


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/papers")
def papers() -> list[dict]:
    if not config.PAPERS_FILE.exists():
        raise HTTPException(503, "The index is empty. Run: python -m src.ingest --recreate")
    return json.loads(config.PAPERS_FILE.read_text(encoding="utf-8"))


@app.post("/ask")
def ask(request: AskRequest) -> dict:
    try:
        state = run_agent(request.question, **request.options())
    except DailyLimitError as error:
        raise HTTPException(429, str(error))
    return {"final": state["final"], "trace": state["trace"]}


@app.post("/ask/stream")
def ask_stream(request: AskRequest) -> StreamingResponse:
    def events():
        try:
            for update in stream_agent(request.question, **request.options()):
                for node, payload in update.items():
                    payload = payload or {}
                    for entry in payload.get("trace", []):
                        yield _sse("node", entry)
                    if "final" in payload:
                        yield _sse("final", payload["final"])
        except DailyLimitError as error:
            yield _sse("error", {"kind": "daily_limit", "message": str(error)})
        except Exception as error:                       # tell the client instead of silently cutting the stream
            yield _sse("error", {"kind": "failed", "message": f"{type(error).__name__}: {error}"})

    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
