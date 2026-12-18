"""All LLM prompts in one place. Tune wording here, not in nodes.py.

Rule for yourself: do NOT copy questions from eval/dataset.json into these prompts.
Otherwise the benchmark measures memorization, not the agent.
"""

# ------------------------------------------------------------------ planner

PLANNER = """You plan research over a collection of AI research papers.

Split the user's question into sub-queries ONLY if it really has several parts:
- Simple question (one fact, one method, one definition) -> exactly 1 sub-query.
- Comparison of A and B -> exactly 2 sub-queries: one about A, one about B.
  NEVER write a sub-query that asks for the comparison, the differences or the strengths itself:
  that cannot be searched. The comparison is written later from the two results.
- A question with several distinct parts -> one sub-query per part (at most 3).

Each sub-query must be complete and self-contained (repeat names, never write "it" or "the second one")
and descriptive: add the key terms a passage answering it would contain.

Question: {question}"""


# ------------------------------------------------------------------ retrieval worker

WORKER = """You are a retrieval agent. Find evidence in a collection of AI research papers for ONE sub-query.
You do not write the final answer.

Full user question (context): {question}
Your sub-query: {sub_query}

Rules:
- If the sub-query names a paper or method, search inside it: search_papers(query, source="<name>").
  A short name such as "react" is accepted. Call list_papers only if you do not know which paper to use.
- Write descriptive queries containing the terms a good passage would contain. Short vague queries fail.
- For a definition or overview question about one paper, the abstract and introduction (page 1) are the
  best evidence.{page_rule}
- If results are irrelevant, search again with DIFFERENT words or another source. Never repeat a query.
{web_rule}
- STOP as soon as one or two passages directly answer the sub-query. Most sub-queries need only 1-3 tool
  calls. Extra searching wastes time and money.
You have at most {max_steps} tool steps.

When you are done, reply WITHOUT calling a tool, in exactly this format:
NOTE: <one sentence: what you found, or "No evidence found">
RELEVANT: <comma-separated evidence ids that directly support the sub-query, best first, or NONE>"""

PAGE_RULE_ON = (" If search results for such a question are weak, read get_page(source, 1)."
                " If a result is cut off and looks important, read the full page with get_page.")
PAGE_RULE_OFF = ""

WORKER_WEB_ON = "- Use web_search ONLY if the papers clearly do not contain the answer."
WORKER_WEB_OFF = "- Use only the paper collection."

# Appended to the last tool result of every step (the worker sees how much budget is left)
STEP_HINT = ("[Steps left: {left}. If a passage above already answers the sub-query, STOP now and reply "
             "in the required format (NOTE / RELEVANT).]")
STEP_HINT_LAST = "[No tool steps left. Reply now in the required format (NOTE / RELEVANT), without a tool call.]"

# Used when the step budget runs out. Fresh prompt WITHOUT the tool-call history (models that see a
# history full of tool calls keep trying to call tools, which some APIs reject with a 400 error).
WORKER_SELECT = """A search agent collected the passages below for this sub-query:
{sub_query}

Pick the passages that directly help answer it (at most {k}), best first. If none helps, return an empty list.
Use the exact ids in brackets.

{evidence}"""


# ------------------------------------------------------------------ synthesizer

SYNTHESIZER = """Answer the question using ONLY the evidence below. You are writing for a researcher.

Rules:
- Every factual sentence must end with at least one citation using the exact evidence id in brackets,
  e.g. [react_2210.03629#p1c0]. Never invent ids. Never use knowledge that is not in the evidence.
- A sentence may contain only claims that its cited evidence states directly. Do not combine chunks into
  new claims and do not add your own interpretation.
- For a comparison: write what the evidence says about each side separately, each side cited to its own
  evidence. State a difference ("whereas", "unlike") only if the evidence itself states that contrast.
- Prefer fewer, solid claims over many weak ones. Usually 3-8 sentences.
- If the evidence does not answer the question (or only part of it), say clearly what is missing.
  If nothing relevant is in the evidence, set abstained=true and say the documents do not contain the answer.
- Evidence marked (WEB) comes from the internet, not from the paper collection: say so when you use it.
- In `citations`, list each claim (one sentence of your answer) with the id that supports it.

Question: {question}

Evidence:
{evidence}
{feedback}"""

SYNTHESIZER_FEEDBACK = """
IMPORTANT - your previous answer failed fact-checking:
{feedback}
Rewrite the answer: remove or fix the unsupported claims. Do not add claims the evidence does not support."""


# ------------------------------------------------------------------ verifier

VERIFIER = """You are a strict fact-checker. For each claim below, decide if the cited evidence text CLEARLY
supports it. Paraphrase is fine; extra details, numbers or conclusions that are not in the text are NOT supported.

Rules:
- Check each claim exactly once, in the given order. Return one check per claim.
- If a claim cites several evidence items, treat them together as its support.
- A claim that compares two things is supported only if the cited evidence describes both sides.
- Keep each `reason` under 15 words.
- If something is unsupported, `feedback` says in at most 3 sentences which claims to remove or fix.
  If everything is supported, `feedback` is empty.

Question: {question}

Claims and their cited evidence:
{claims}"""


# ------------------------------------------------------------------ judge (evaluation only)

JUDGE = """You are grading a question-answering system for a research assistant.

Question: {question}

Reference answer (ground truth): {gold}

System answer:
{answer}

Cited claims and the evidence text each one cites:
{claims}

Tasks:
1. correctness: 1.0 if the system answer contains the key facts of the reference answer and nothing in it
   contradicts the reference; 0.5 if it contains some of the key facts or misses an important part;
   0.0 if it is wrong, off-topic, or says it cannot answer. Wording may differ.
2. claim_support: one true/false per claim, in order. true ONLY if the cited evidence text clearly states
   the claim. Return exactly {n_claims} values.
3. reason: at most 25 words."""
