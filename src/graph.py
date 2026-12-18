"""
Phase 3 - LangGraph assembly.

    START -> planner --(Send x N)--> retrieval_worker --> synthesizer --> verifier --> finalize -> END
                                                             ^               |
                                                                   +--- retry -----+

Print the Mermaid diagram (for the README):
    python -m src.graph
"""
from functools import lru_cache

from langgraph.graph import END, START, StateGraph

from src.nodes import (fan_out, finalize, planner, retrieval_worker, route_after_verify,
                       synthesizer, verifier)
from src.state import AgentState


@lru_cache(maxsize=1)
def build_graph():
    graph = StateGraph(AgentState)
    graph.add_node("planner", planner)
    graph.add_node("retrieval_worker", retrieval_worker)
    graph.add_node("synthesizer", synthesizer)
    graph.add_node("verifier", verifier)
    graph.add_node("finalize", finalize)

    graph.add_edge(START, "planner")
    # fan_out returns one Send per sub-query -> workers run in parallel
    graph.add_conditional_edges("planner", fan_out, ["retrieval_worker"])
    # The synthesizer waits until ALL workers have finished
    graph.add_edge("retrieval_worker", "synthesizer")
    graph.add_edge("synthesizer", "verifier")
    graph.add_conditional_edges("verifier", route_after_verify, ["synthesizer", "finalize"])
    graph.add_edge("finalize", END)
    return graph.compile()


def _prepare(question: str, allow_web_search: bool, use_planner: bool, use_verifier: bool,
             use_get_page: bool, parallel: bool) -> tuple[dict, dict]:
    inputs = {
        "question": question,
        "allow_web_search": allow_web_search,
        "use_planner": use_planner,
        "use_verifier": use_verifier,
        "use_get_page": use_get_page,
    }
    run_config = {
        "run_name": "research-agent",
        "tags": ["agentic-rag"],
        # Visible in LangSmith: lets you filter runs by configuration (useful for ablations)
        "metadata": {"web": allow_web_search, "planner": use_planner, "verifier": use_verifier,
                     "get_page": use_get_page},
    }
    if not parallel:
        run_config["max_concurrency"] = 1     # workers one after another (easier debugging, fewer 429s)
    return inputs, run_config


def run_agent(question: str, allow_web_search: bool = False, use_planner: bool = True,
              use_verifier: bool = True, use_get_page: bool = True, parallel: bool = True) -> dict:
    """Run the full agent and return the whole final state (state["final"] is the clean result)."""
    inputs, run_config = _prepare(question, allow_web_search, use_planner, use_verifier, use_get_page, parallel)
    return build_graph().invoke(inputs, config=run_config)


def stream_agent(question: str, allow_web_search: bool = False, use_planner: bool = True,
                 use_verifier: bool = True, use_get_page: bool = True, parallel: bool = True):
    """Same run, but yields one {node_name: state_update} dict each time a node finishes (for live UIs)."""
    inputs, run_config = _prepare(question, allow_web_search, use_planner, use_verifier, use_get_page, parallel)
    yield from build_graph().stream(inputs, config=run_config, stream_mode="updates")


if __name__ == "__main__":
    from src import config
    mermaid = build_graph().get_graph().draw_mermaid()
    out = config.ROOT / "docs" / "graph.mmd"
    out.parent.mkdir(exist_ok=True)
    out.write_text(mermaid, encoding="utf-8")
    print(mermaid)
    print(f"\nSaved to {out.relative_to(config.ROOT)} (paste it into the README inside a ```mermaid block)")
