"""
Streamlit UI: question box, live agent trace, answer with numbered citations, source passages.

    streamlit run app.py

It calls the graph directly (no API server needed). Local Qdrant allows one process at a time:
do not run `uvicorn src.api:app` at the same time.
"""
import time

import streamlit as st

from src.graph import stream_agent
from src.render import number_citations, status_badge
from src.resilience import DailyLimitError

EXAMPLES = [
    "What is ReAct?",
    "Compare Self-RAG and Corrective RAG",
    "What learning rate did Reflexion use?",
]

st.set_page_config(page_title="Research Agent", page_icon="🔎", layout="wide")
st.title("🔎 Agentic RAG research assistant")
st.caption("Ask about the AI research papers in the collection. Each claim is cited and fact-checked.")

with st.sidebar:
    st.header("Agent settings")
    allow_web = st.toggle("Allow web search", value=False,
                          help="Off: answers only from the papers. On: web results are labelled as outside the corpus.")
    use_planner = st.toggle("Planner", value=True, help="Split multi-part questions into sub-questions.")
    use_verifier = st.toggle("Verifier", value=True, help="Fact-check every claim against its cited passage.")
    sequential = st.toggle("Run workers one by one", value=True, help="Fewer rate-limit errors on free API tiers.")
    st.divider()
    st.subheader("Try an example")
    for example in EXAMPLES:
        st.button(example, key=f"ex_{example}", use_container_width=True,
                  on_click=lambda e=example: st.session_state.update(question=e))

question = st.text_input("Your question", key="question", placeholder="e.g. How does Self-RAG decide when to retrieve?")
ask = st.button("Ask", type="primary", disabled=not question.strip())


def show_trace(trace: list[dict]) -> None:
    for entry in trace:
        st.markdown(f"**{entry['node']}** · {entry['ms']} ms · {entry['detail']}")
        for step in entry.get("steps", []):
            st.code(step, language=None)


if ask and question.strip():
    trace, final, started = [], None, time.time()
    with st.status("Agent working...", expanded=True) as status:
        try:
            for update in stream_agent(question.strip(), allow_web_search=allow_web, use_planner=use_planner,
                                       use_verifier=use_verifier, parallel=not sequential):
                for _node, payload in update.items():
                    payload = payload or {}
                    for entry in payload.get("trace", []):
                        trace.append(entry)
                        st.write(f"**{entry['node']}**: {entry['detail']}")
                    if "final" in payload:
                        final = payload["final"]
            status.update(label=f"Done in {time.time() - started:.0f} s", state="complete", expanded=False)
        except DailyLimitError as error:
            status.update(label="Daily API quota reached", state="error")
            st.error(f"{error}\n\nTry again later, or switch model/provider in `.env`.")
        except Exception as error:
            status.update(label="The agent failed", state="error")
            st.error(f"{type(error).__name__}: {error}")
    st.session_state["result"] = {"final": final, "trace": trace, "seconds": time.time() - started}

result = st.session_state.get("result")
if result and result["final"]:
    final = result["final"]
    label, kind = status_badge(final)
    {"success": st.success, "warning": st.warning, "error": st.error, "info": st.info}[kind](label)

    text, sources = number_citations(final["answer"], final["evidence"])
    st.markdown(text)

    if sources:
        st.subheader("Sources")
        for s in sources:
            where = f"[web] {s['source']}" if s["origin"] == "web" else f"{s['title']}, p.{s['page']}"
            with st.expander(f"[{s['n']}] {where}"):
                st.write(s["text"])
                if s["origin"] == "corpus":
                    st.caption(f"File: {s['source']}")

    cols = st.columns(4)
    cols[0].metric("Time", f"{result['seconds']:.0f} s")
    cols[1].metric("LLM calls", final["llm_calls"])
    cols[2].metric("Tokens", f"{final['input_tokens'] + final['output_tokens']:,}")
    cols[3].metric("Sub-questions", len(final["sub_queries"]))

    with st.expander("Agent trace (every step the agent took)"):
        show_trace(result["trace"])
    if final.get("unverified_draft"):
        with st.expander("Rejected draft (failed fact-checking)"):
            st.write(final["unverified_draft"])
