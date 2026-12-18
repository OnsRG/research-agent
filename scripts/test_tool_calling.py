"""
Phase 2 check 2: can YOUR model call the tools correctly?

This is a tiny version of the Phase 3 retrieval worker: a ReAct-style loop
(LLM -> tool calls -> results -> LLM ...) with a hard step limit.
Run it BEFORE building the graph. If the model calls tools badly, switch models now.

    python -m scripts.test_tool_calling
    python -m scripts.test_tool_calling "How does Self-RAG decide when to retrieve?"
"""
import sys
import time

from langchain_core.messages import HumanMessage, SystemMessage

from src.llm import get_llm
from src.tools import get_tools

MAX_STEPS = 4

SYSTEM = """You are a research assistant that finds evidence in a collection of AI research papers.
Use the tools to find passages that answer the question.
- If the question names a paper or method, call list_papers first, then search inside that paper with the source argument.
- Write descriptive search queries, not short vague ones.
- If results are not relevant, search again with DIFFERENT words. Never repeat the same query.
- Stop as soon as you have enough evidence. Then write a short answer citing evidence ids like [react_2210.03629#p1c0].
- If you cannot find evidence, say "No evidence found"."""

question = " ".join(sys.argv[1:]) or "What is ReAct?"
llm = get_llm().bind_tools(get_tools(allow_web_search=False))
tools_by_name = {t.name: t for t in get_tools(allow_web_search=False)}

messages = [SystemMessage(SYSTEM), HumanMessage(question)]
evidence, queries_tried = [], []
start = time.time()

print(f"QUESTION: {question}\n")
for step in range(1, MAX_STEPS + 1):
    response = llm.invoke(messages)
    messages.append(response)

    if not response.tool_calls:          # the model decided it is done
        print(f"--- step {step}: FINAL ANSWER\n{response.content}")
        break

    for call in response.tool_calls:
        print(f"--- step {step}: {call['name']}({call['args']})")
        if call["name"] == "search_papers":
            q = call["args"].get("query", "")
            if q in queries_tried:
                print("    WARNING: repeated query")
            queries_tried.append(q)
        tool_message = tools_by_name[call["name"]].invoke(call)
        messages.append(tool_message)
        evidence.extend(tool_message.artifact or [])
        print(f"    -> {len(tool_message.artifact or [])} evidence: "
              f"{[e['id'] for e in (tool_message.artifact or [])][:3]}")
else:
    print(f"--- stopped: hit MAX_STEPS={MAX_STEPS} (in Phase 3 this becomes status='incomplete')")

usage = getattr(messages[-1], "usage_metadata", None) or {}
print(f"\nSteps: {step} | evidence collected: {len(evidence)} | "
      f"time: {time.time() - start:.1f}s | last call tokens: {usage.get('total_tokens', '?')}")
print("\nWhat to check:"
      "\n  1. Did it call tools with valid arguments (no errors)?"
      "\n  2. For 'What is ReAct?', did it use list_papers + source filter, or a better query?"
      "\n  3. Does the final answer cite real evidence ids from the results?")
