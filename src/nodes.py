"""
Graph nodes.

planner           : question -> 1-3 sub-queries                       (LLM, structured output)
fan_out           : one Send per sub-query -> parallel workers         (no LLM)
retrieval_worker  : mini ReAct agent: chooses tools until it has enough (LLM + tools, step budget)
synthesizer       : evidence -> answer with [evidence_id] citations     (LLM, structured output)
verifier          : checks each claim against its cited evidence       (rules + LLM)
route_after_verify: grounded -> finalize | retry once -> synthesizer    (no LLM)
finalize          : builds the clean final result                       (no LLM)

Every node adds one entry to `trace` and its token counts to `usage`.

Failure policy: a node never crashes the run because ONE LLM call failed (it falls back and says so in
the trace). The only exception is DailyLimitError (quota used up): nothing can work, so it propagates.
"""
import json
import re
import time

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langgraph.types import Send

from src import config, prompts
from src.llm import get_llm
from src.resilience import DailyLimitError, invoke_with_retries
from src.state import (AgentState, Evidence, FinalAnswer, Plan, VerificationResult, WorkerSelection,
                       WorkerState)
from src.tools import get_tools

# Matches evidence ids: "react_2210.03629#p1c0", "react_2210.03629#p1", "web#a1b2c3d4"
EVIDENCE_ID = re.compile(r"web#[0-9a-f]{8}|[\w.\-]+#p\d+(?:c\d+)?")


# ================================================================ helpers

def _trace(node: str, detail: str, started: float, **extra) -> dict:
    return {"node": node, "detail": detail, "ms": int((time.time() - started) * 1000), **extra}


def _usage(node: str, message) -> dict:
    u = getattr(message, "usage_metadata", None) or {}
    return {"node": node, "input_tokens": u.get("input_tokens", 0), "output_tokens": u.get("output_tokens", 0)}


def _json_fallback(schema, prompt: str, node: str, role: str):
    """Last resort when structured output keeps failing: ask for plain JSON text and parse it ourselves."""
    instructions = ("\n\nReply with ONLY one JSON object that matches this JSON schema. "
                    "No explanation, no code fences.\n" + json.dumps(schema.model_json_schema()))
    message = invoke_with_retries(get_llm(role), prompt + instructions, role=role)
    text = message.text
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("no JSON object in the reply")
    return schema.model_validate_json(text[start:end + 1]), [_usage(node, message)]


def _structured_call(schema, prompt: str, node: str, role: str):
    """LLM call that must return `schema`. Returns (parsed_or_None, usage_list, error_or_None).

    1. normal structured output (tool calling), with retries for 429 / malformed output
    2. if that fails: plain-JSON fallback
    """
    usage, error = [], None
    try:
        out = invoke_with_retries(get_llm(role).with_structured_output(schema, include_raw=True),
                                  prompt, role=role)
        if out.get("raw") is not None:
            usage.append(_usage(node, out["raw"]))
        if out.get("parsed") is not None:
            return out["parsed"], usage, None
        error = out.get("parsing_error") or "empty structured output"
    except DailyLimitError:
        raise
    except Exception as exc:
        error = exc
    try:
        parsed, more = _json_fallback(schema, prompt, node, role)
        return parsed, usage + more, None
    except DailyLimitError:
        raise
    except Exception as exc:
        return None, usage, f"{error} | JSON fallback also failed: {exc}"


def _short(text: str, n_words: int) -> str:
    words = text.split()
    return " ".join(words[:n_words]) + (" ..." if len(words) > n_words else "")


def _format_evidence(evidence: list[Evidence]) -> str:
    blocks = []
    for e in evidence:
        where = f"(WEB) {e['source']}" if e["origin"] == "web" else f"{e['title']}, p.{e['page']}"
        blocks.append(f"[{e['id']}] {where}\n{_short(e['text'], config.SYNTH_EVIDENCE_WORDS)}")
    return "\n\n".join(blocks)


# ================================================================ planner + fan-out

def planner(state: AgentState) -> dict:
    started = time.time()
    question = state["question"]

    if not state.get("use_planner", True):        # ablation: no planning
        return {"sub_queries": [question],
                "trace": [_trace("planner", "disabled -> 1 sub-query = original question", started)]}

    plan, usage, error = _structured_call(Plan, prompts.PLANNER.format(question=question), "planner", "planner")
    sub_queries = [s.strip() for s in (plan.sub_queries if plan else []) if s and s.strip()]
    sub_queries = sub_queries[: config.MAX_SUB_QUERIES] or [question]   # never empty

    detail = f"{len(sub_queries)} sub-quer{'y' if len(sub_queries) == 1 else 'ies'}"
    if error:
        detail += f" (planner failed, fell back to the original question: {error})"
    return {"sub_queries": sub_queries, "usage": usage,
            "trace": [_trace("planner", detail, started, sub_queries=sub_queries,
                             reasoning=plan.reasoning if plan else "")]}


def fan_out(state: AgentState) -> list[Send]:
    """Conditional edge: start one retrieval_worker per sub-query. LangGraph runs them in parallel."""
    disabled = [] if state.get("use_get_page", True) else ["get_page"]
    return [
        Send("retrieval_worker", {
            "question": state["question"],
            "sub_query": sub_query,
            "allow_web_search": state.get("allow_web_search", False),
            "disabled_tools": disabled,
        })
        for sub_query in state["sub_queries"]
    ]


# ================================================================ retrieval worker (the real agent)

def _run_tool(call: dict, tools_by_name: dict, seen_searches: set, queries_tried: list,
              collected: dict[str, Evidence]) -> tuple[ToolMessage, str]:
    """Execute one tool call safely. Returns (message for the LLM, one-line log)."""
    name, args = call["name"], call.get("args") or {}
    call_id = call.get("id") or name
    log = f"{name}({', '.join(f'{k}={v!r}' for k, v in args.items())})"

    if name not in tools_by_name:
        return ToolMessage(f"ERROR: unknown tool '{name}'. Available: {', '.join(tools_by_name)}",
                           tool_call_id=call_id), log + " -> unknown tool"

    # Guard against the classic agent failure: searching the same thing again
    if name in ("search_papers", "web_search"):
        key = (name, str(args.get("query", "")).strip().lower(), args.get("source"))
        if key in seen_searches:
            return ToolMessage("You already ran exactly this search. Use different words, "
                               "another source, or get_page.", tool_call_id=call_id), log + " -> BLOCKED (repeat)"
        seen_searches.add(key)
        queries_tried.append(str(args.get("query", "")))

    try:
        message = tools_by_name[name].invoke(call)
    except Exception as error:          # bad arguments etc. -> tell the LLM, don't crash
        return ToolMessage(f"ERROR: {error}", tool_call_id=call_id), log + f" -> error: {error}"

    found = message.artifact or []
    for item in found:
        collected.setdefault(item["id"], item)
    return message, log + f" -> {len(found)} evidence"


def _parse_worker_reply(text: str, collected: dict[str, Evidence]) -> tuple[str, list[str] | None]:
    """Read 'NOTE: ... RELEVANT: ...'. Returns (note, ids). ids=None means the format was not followed."""
    note_match = re.search(r"NOTE:\s*(.+)", text)
    note = note_match.group(1).strip() if note_match else text.strip()[:200]
    relevant_match = re.search(r"RELEVANT:\s*(.+)", text, re.DOTALL)
    if not relevant_match:
        return note, None
    ids = [i for i in EVIDENCE_ID.findall(relevant_match.group(1)) if i in collected]
    return note, list(dict.fromkeys(ids))          # unique, keep order


def _heuristic_ids(collected: dict[str, Evidence]) -> list[str]:
    """No LLM available: full pages first, then by search score."""
    ranked = sorted(collected.values(), key=lambda e: (e["score"] is not None, -(e["score"] or 0)))
    return [e["id"] for e in ranked]


def _select_evidence(sub_query: str, collected: dict[str, Evidence], use_llm: bool):
    """After the step budget: choose useful evidence with a FRESH short prompt. -> (note, ids, usage)."""
    if not collected:
        return "No evidence found", [], []
    if use_llm:
        listing = "\n\n".join(f"[{e['id']}] {e['title']}, p.{e['page']}\n{_short(e['text'], 60)}"
                              for e in collected.values())
        prompt = prompts.WORKER_SELECT.format(sub_query=sub_query, k=config.MAX_KEEP_PER_WORKER, evidence=listing)
        parsed, usage, _ = _structured_call(WorkerSelection, prompt, "worker_select", "worker")
        if parsed is not None:
            ids = [i for i in dict.fromkeys(parsed.relevant_ids) if i in collected]
            return parsed.note or "selected after the step limit", ids, usage
    return "step limit reached: kept the best-scored evidence", _heuristic_ids(collected), []


def retrieval_worker(ws: WorkerState) -> dict:
    started = time.time()
    tools = get_tools(ws["allow_web_search"], ws.get("disabled_tools", []))
    tools_by_name = {t.name: t for t in tools}
    llm_with_tools = get_llm("worker").bind_tools(tools)

    system = prompts.WORKER.format(
        question=ws["question"], sub_query=ws["sub_query"], max_steps=config.MAX_WORKER_STEPS,
        page_rule=prompts.PAGE_RULE_ON if "get_page" in tools_by_name else prompts.PAGE_RULE_OFF,
        web_rule=prompts.WORKER_WEB_ON if ws["allow_web_search"] else prompts.WORKER_WEB_OFF,
    )
    messages = [SystemMessage(system), HumanMessage(f"Find evidence for: {ws['sub_query']}")]

    collected: dict[str, Evidence] = {}
    seen_searches: set = set()
    queries_tried: list[str] = []
    steps_log: list[str] = []
    usage: list[dict] = []
    final_text, error_note, steps = None, "", 0

    # MAX_WORKER_STEPS tool-using steps + one extra turn so the worker can write its final reply.
    for step in range(1, config.MAX_WORKER_STEPS + 2):
        try:
            response = invoke_with_retries(llm_with_tools, messages, role="worker")
        except DailyLimitError:
            raise
        except Exception as error:       # keep what was found so far instead of crashing the whole run
            error_note = f"LLM call failed: {error}"
            steps_log.append(f"step {step}: {error_note}")
            break
        steps = step
        usage.append(_usage("worker", response))
        if not response.tool_calls:                  # the agent decided it is done
            final_text = response.text
            break
        if step > config.MAX_WORKER_STEPS:           # asked for more tools after the budget: ignore
            steps_log.append(f"step {step}: asked for another tool after the step limit -> ignored")
            break
        messages.append(response)
        results = []
        for call in response.tool_calls:
            tool_message, log = _run_tool(call, tools_by_name, seen_searches, queries_tried, collected)
            results.append(tool_message)
            steps_log.append(f"step {step}: {log}")
        left = config.MAX_WORKER_STEPS - step        # tell the agent how much budget remains
        hint = prompts.STEP_HINT.format(left=left) if left > 0 else prompts.STEP_HINT_LAST
        results[-1].content = f"{results[-1].content}\n\n{hint}"
        messages.extend(results)

    ended_by_agent = final_text is not None
    if ended_by_agent:
        note, relevant_ids = _parse_worker_reply(final_text, collected)
        if relevant_ids is None:
            relevant_ids = _heuristic_ids(collected)
            steps_log.append("reply format not followed -> kept best-scored evidence")
    else:
        note, relevant_ids, extra_usage = _select_evidence(ws["sub_query"], collected, use_llm=not error_note)
        usage.extend(extra_usage)
        steps_log.append("step limit reached -> evidence selected from a fresh prompt")

    kept = [collected[i] for i in relevant_ids[: config.MAX_KEEP_PER_WORKER]]
    status = "no_evidence" if not kept else ("found" if ended_by_agent else "incomplete")
    report = {"sub_query": ws["sub_query"], "status": status, "steps_used": steps,
              "queries_tried": queries_tried, "note": note or error_note}
    detail = f"'{ws['sub_query'][:60]}' -> {status}, kept {len(kept)}/{len(collected)} evidence in {steps} steps"
    return {"evidence": kept, "worker_reports": [report], "usage": usage,
            "trace": [_trace("retrieval_worker", detail, started, steps=steps_log, note=note or error_note)]}


# ================================================================ synthesizer

def synthesizer(state: AgentState) -> dict:
    started = time.time()
    evidence = state.get("evidence", [])
    retrying = bool(state.get("verification")) and not state["verification"].get("is_grounded", True)
    verify_retries = state.get("verify_retries", 0) + (1 if retrying else 0)

    if not evidence:                                 # nothing found: abstain without spending a call
        answer = FinalAnswer(answer="The documents do not contain enough evidence to answer this question.",
                             citations=[], abstained=True).model_dump()
        answer["invalid_citations"] = []
        return {"answer": answer, "verify_retries": verify_retries,
                "trace": [_trace("synthesizer", "no evidence -> abstain", started)]}

    feedback = ""
    if retrying:
        feedback = prompts.SYNTHESIZER_FEEDBACK.format(feedback=state["verification"].get("feedback", ""))
    prompt = prompts.SYNTHESIZER.format(question=state["question"],
                                        evidence=_format_evidence(evidence), feedback=feedback)
    parsed, usage, error = _structured_call(FinalAnswer, prompt, "synthesizer", "synthesizer")

    if parsed is None:
        answer = {"answer": f"Could not generate an answer ({error}).", "citations": [],
                  "abstained": True, "invalid_citations": []}
        return {"answer": answer, "usage": usage, "verify_retries": verify_retries,
                "trace": [_trace("synthesizer", f"failed: {error}", started)]}

    # Rule-based check: every cited id must exist (LLMs sometimes invent ids)
    valid_ids = {e["id"] for e in evidence}
    answer = parsed.model_dump()
    answer["invalid_citations"] = [c["evidence_id"] for c in answer["citations"]
                                   if c["evidence_id"] not in valid_ids]
    detail = (f"{'retry ' if retrying else ''}answer with {len(answer['citations'])} citations"
              f"{', ABSTAINED' if answer['abstained'] else ''}"
              f"{f', {len(answer['invalid_citations'])} invalid ids' if answer['invalid_citations'] else ''}")
    return {"answer": answer, "usage": usage, "verify_retries": verify_retries,
            "trace": [_trace("synthesizer", detail, started)]}


# ================================================================ verifier

def verifier(state: AgentState) -> dict:
    started = time.time()
    answer = state["answer"]

    def done(result: dict, detail: str, usage=None) -> dict:
        return {"verification": result, "usage": usage or [], "trace": [_trace("verifier", detail, started)]}

    if not state.get("use_verifier", True):
        return done({"is_grounded": True, "status": "skipped", "feedback": ""}, "disabled (ablation)")
    if answer["abstained"]:
        return done({"is_grounded": True, "status": "skipped", "feedback": ""}, "answer abstained -> nothing to check")

    # Cheap rule-based checks first (no LLM call needed)
    if answer["invalid_citations"]:
        return done({"is_grounded": False, "status": "failed",
                     "feedback": f"These evidence ids do not exist: {answer['invalid_citations']}. "
                                 "Use only ids from the evidence list."}, "invalid citation ids")
    if not answer["citations"]:
        return done({"is_grounded": False, "status": "failed",
                     "feedback": "The answer has no citations. Cite evidence for every factual sentence."},
                    "no citations")

    by_id = {e["id"]: e for e in state.get("evidence", [])}
    claims = "\n\n".join(
        f"CLAIM {i}: {c['claim']}\nCITED [{c['evidence_id']}]: "
        f"{_short(by_id[c['evidence_id']]['text'], config.SYNTH_EVIDENCE_WORDS)}"
        for i, c in enumerate(answer["citations"], start=1)
    )
    parsed, usage, error = _structured_call(
        VerificationResult, prompts.VERIFIER.format(question=state["question"], claims=claims),
        "verifier", "verifier")

    if parsed is None:   # verifier broke twice: keep the answer but mark it as unverified
        return done({"is_grounded": True, "status": "error", "feedback": str(error)},
                    f"verifier failed ({error}) -> answer kept as UNVERIFIED", usage)

    result = parsed.model_dump()
    result["status"] = "passed" if parsed.is_grounded else "failed"
    # Map each check back to the answer's own claim by position (the LLM may reword claims or ids).
    # Used by finalize to build a partial answer from the supported claims only.
    if len(parsed.checks) == len(answer["citations"]):
        result["supported_claims"] = [
            {"claim": c["claim"], "evidence_id": c["evidence_id"]}
            for c, check in zip(answer["citations"], parsed.checks) if check.supported
        ]
    else:
        result["supported_claims"] = []
    unsupported = sum(not c.supported for c in parsed.checks)
    return done(result, f"{result['status']}: {unsupported}/{len(parsed.checks)} claims unsupported", usage)


def route_after_verify(state: AgentState) -> str:
    if state["verification"].get("is_grounded"):
        return "finalize"
    if state.get("verify_retries", 0) < config.MAX_VERIFY_RETRIES:
        return "synthesizer"
    return "finalize"


# ================================================================ finalize

def finalize(state: AgentState) -> dict:
    started = time.time()
    answer, verification = state["answer"], state.get("verification", {})
    evidence_by_id = {e["id"]: e for e in state.get("evidence", [])}
    grounded = verification.get("is_grounded", False)
    status = verification.get("status", "none")
    partial = False
    cited = list(answer["citations"])

    if grounded or answer["abstained"]:
        text, abstained = answer["answer"], answer["abstained"]
    else:
        # Still unsupported after the retry. Keep the claims that WERE verified instead of throwing
        # everything away; if none were verified, refuse.
        kept = [c for c in verification.get("supported_claims", []) if c["evidence_id"] in evidence_by_id]
        if kept and getattr(config, "ALLOW_PARTIAL_ANSWERS", True):
            lines = [f"- {c['claim'].strip()} [{c['evidence_id']}]" for c in kept]
            text = ("Partial answer. Statements I could not verify against the documents were removed:\n"
                    + "\n".join(lines))
            abstained, partial, status, cited = False, True, "partial", kept
        else:
            text = ("Insufficient evidence: I could not write an answer fully supported by the documents.")
            abstained = True

    citations = []
    for c in ([] if abstained else cited):
        e = evidence_by_id.get(c["evidence_id"])
        if e:
            citations.append({"id": e["id"], "claim": c["claim"], "origin": e["origin"],
                              "source": e["source"], "title": e["title"], "page": e["page"]})

    usage = state.get("usage", [])
    final = {
        "question": state["question"],
        "answer": text,
        "abstained": abstained,
        "partial": partial,
        "verification_status": status,
        "citations": citations,
        "evidence": [{"id": e["id"], "origin": e["origin"], "source": e["source"], "title": e["title"],
                      "page": e["page"], "text": _short(e["text"], config.SYNTH_EVIDENCE_WORDS)}
                     for e in state.get("evidence", [])],
        "sub_queries": state.get("sub_queries", []),
        "worker_reports": state.get("worker_reports", []),
        "unverified_draft": None if (grounded or answer["abstained"] or partial) else answer["answer"],
        "verify_retries": state.get("verify_retries", 0),
        "llm_calls": len(usage),
        "input_tokens": sum(u["input_tokens"] for u in usage),
        "output_tokens": sum(u["output_tokens"] for u in usage),
    }
    return {"final": final,
            "trace": [_trace("finalize", "abstained" if abstained else
                             f"{'partial answer, ' if partial else ''}{len(citations)} citations", started)]}
