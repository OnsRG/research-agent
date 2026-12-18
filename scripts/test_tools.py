"""
Phase 2 check 1: call each tool directly (no LLM, no API key needed).

    python -m scripts.test_tools
"""
from src.tools import get_page, list_papers, resolve_source, search_papers


def show(title: str, tool, args: dict) -> list:
    print("=" * 80)
    print(f"{title}\n  call: {tool.name}({args})")
    # Invoking with a ToolCall returns a ToolMessage: .content (for the LLM) + .artifact (for our state)
    msg = tool.invoke({"name": tool.name, "args": args, "id": "test", "type": "tool_call"})
    print("-" * 80)
    print(msg.content[:1200] + ("\n[...]" if len(msg.content) > 1200 else ""))
    print(f"-> {len(msg.artifact)} evidence item(s): {[e['id'] for e in msg.artifact][:5]}")
    return msg.artifact


show("1. Which papers exist?", list_papers, {})

hits = show("2. Search the whole collection", search_papers, {"query": "What is ReAct?"})

react_file, _ = resolve_source("react")   # finds the ReAct file even without the exact name
if react_file:
    show("3. Same question, ONLY inside the ReAct paper", search_papers,
         {"query": "What is ReAct?", "source": react_file})
    show("4. Full page 1 of the ReAct paper", get_page, {"source": react_file, "page": 1})
else:
    print("\n(No file name close to 'react': skipped tests 3 and 4. Edit this script for your papers.)")

show("5. Error handling: wrong file name", search_papers, {"query": "memory", "source": "reactt_paper"})
show("6. Error handling: wrong page", get_page, {"source": hits[0]["source"] if hits else "x.pdf", "page": 999})
