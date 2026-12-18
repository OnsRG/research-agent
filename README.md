# Research Agent: Agentic RAG over AI research papers

An agentic question-answering system over a collection of ~30 arXiv papers (LLM agents, RAG, MCP, evaluation, security).
It plans, searches with tools, writes an answer with **page-level citations**, fact-checks its own claims, and
**refuses** when the documents do not contain the answer. It is benchmarked against a plain RAG baseline.

> **Results:** see [Benchmark](#benchmark). Everything is reproducible with the commands below.

## Architecture

![Research agent brain: paper memory, retrieval, reasoning and verification](docs/agent-brain.svg)

```mermaid
flowchart TD
    Q([Question]) --> P[Planner<br/>1 sub-query, or 2-3 for comparisons]
    P -->|"Send: one worker per sub-query (parallel)"| W1[Retrieval worker 1]
    P --> W2[Retrieval worker 2]
    subgraph Agent ["Agentic core: the LLM chooses its tools (max 4 steps)"]
        W1 --- T["list_papers · search_papers(source) · get_page · web_search (optional)"]
    end
    W1 --> S[Synthesizer<br/>answer + citations]
    W2 --> S
    S --> V{Verifier<br/>rules + LLM claim check}
    V -->|every claim supported| F[Finalize]
    V -->|unsupported: retry once| S
    V -->|still unsupported| F
    F --> A([Answer · partial answer · "Insufficient evidence"])
```

**Workflow or agent?** Both, on purpose. The skeleton (plan → fan-out → synthesize → verify) is a deterministic
workflow, which keeps cost and failures predictable. Inside it, each retrieval worker is a real tool-calling agent:
it decides whether to list papers, search inside one paper, read a full page, or search again with different words,
under a hard step budget, with repeated searches blocked.

| Component | What it does | Why |
|---|---|---|
| Hybrid search | dense vectors + BM25, fused with RRF, then a cross-encoder reranker | meaning *and* exact terms ("HotpotQA") |
| Chunk headers | each chunk is embedded as `Paper: <title> \| Page N` + text | chunks *from* a paper beat chunks that only *mention* it |
| Reference filter | cuts the bibliography and drops citation-heavy chunks | reference lists match every keyword and carry no content |
| Planner | one sub-query per item of a comparison, never a "compare" query | a comparison cannot be searched, its parts can |
| Verifier | rule checks (ids exist) + LLM claim-by-claim check, one retry | unsupported claims are removed, not shipped |
| Partial answers | if some claims still fail, keep the verified ones | better than refusing everything |
| Resilience layer | token pacing, 429 waits, JSON-failure fallback, clean stop on daily quota | free-tier APIs fail in many ways |

## Quick start

```bash
python -m venv .venv
.venv\Scripts\activate                 # Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
Copy-Item .env.example .env            # PowerShell; Mac/Linux: cp .env.example .env

python scripts/download_papers.py      # PDFs into data/
python -m src.ingest --recreate        # parse, chunk, index (first run downloads small embedding models)

python -m scripts.ask "What is ReAct?" --trace
streamlit run app.py                   # the UI
# or: uvicorn src.api:app --reload     # the API (docs at /docs). Do not run both: local Qdrant allows 1 process.
```

Useful switches: `--web` (allow web search), `--no-planner`, `--no-verifier`, `--no-get-page` (ablations),
`--sequential` (workers one by one, fewer rate-limit errors).

API: `POST /ask` (one JSON answer) and `POST /ask/stream` (Server-Sent Events: one event per graph node, then the answer).
Run the API and UI one at a time. Both use the local Qdrant store. Stop the running process with Ctrl+C before starting the other.
Set `LLM_PROVIDER`, `LLM_MODEL` and the corresponding API key in `.env`. Moonshot, Groq and Google are supported. Asking a question uses the configured provider's quota or credits.

## Benchmark

26 questions (`eval/dataset.json`): 10 single-hop, 8 multi-hop (compare two papers), 8 **unanswerable**
(details of held-out papers such as Reflexion and Voyager, and false-premise questions about papers that are in the corpus).

**Method**
- *Closed corpus*: web search is off, so abstention is measured cleanly.
- *Fair baseline*: Naive RAG uses the same search, top-k, model, synthesizer prompt and output step. It only lacks the agentic parts.
- *Retrieval hit*: gold pages are found by **text matching** over the PDFs (not by the retriever), so the retriever is never graded against itself.
- *Correctness and citation faithfulness*: one LLM-judge call per answer, independent of the agent's own verifier.
  Manual agreement with the judge has not been measured yet. The review tool exports answers for hand grading.
- *Abstention*: reported together with the **wrong-abstention rate**, because a system that always refuses would otherwise score 100%.
- Ablations target a fixed 12-question subset. The results below cover only one shared question per configuration.

<!-- RESULTS:START -->
### Benchmark results

Closed-corpus benchmark (web search off). Gold pages are found by text matching, not by the retriever. Correctness and faithfulness are scored by an LLM judge.

#### Naive RAG vs. Agentic RAG

| Configuration | Questions | Retrieval hit | Correct (single) | Correct (multi-hop) | Correct (all) | Citation faithfulness | Abstains when unanswerable | Wrongly abstains |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Naive RAG | 26 | 83% | 100% | 50% | 78% | 95% | 100% | 0% |
| Agentic RAG (full) | 26 | 94% | 100% | 94% | 97% | 95% | 100% | 0% |

#### Speed and token usage

| Configuration | Latency (s) | LLM calls | Tokens / question | Partial answers |
|---|---:|---:|---:|---:|
| Naive RAG | 30.6 | 1.0 | 3,515 | 0% |
| Agentic RAG (full) | 174.4 | 7.6 | 20,383 | 0% |

#### Ablation: what does each component add? (1 question, the same for every row)

| Configuration | Questions | Correct (all) | Correct (multi-hop) | Faithfulness | Abstains when unanswerable | Latency (s) | Tokens / question |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full agent | 1 | 100% | n/a | 100% | n/a | 117.8 | 10,195 |
| without Planner | 1 | 100% | n/a | 80% | n/a | 49.0 | 8,374 |
| without get_page tool | 1 | 100% | n/a | 100% | n/a | 167.9 | 19,654 |
| without Verifier | 1 | 100% | n/a | 100% | n/a | 84.0 | 7,021 |

Difference = full agent minus the ablated version. Positive: the component helps. Negative: removing it helped. Latency: positive = removing the part saves that much time.

| Removed part | Correctness | Multi-hop correctness | Faithfulness | Abstention | Latency saved |
|---|---:|---:|---:|---:|---:|
| without Planner | +0 pts | n/a | +20 pts | n/a | +68.8 s |
| without get_page tool | +0 pts | n/a | +0 pts | n/a | -50.1 s |
| without Verifier | +0 pts | n/a | +0 pts | n/a | +33.8 s |

*Notes*
- Results are from a small, closed-corpus dataset. Treat small gaps as noise.
- Token and call counts describe the agent runs; judge usage and actual provider charges are not included.
- Ablations are preliminary. Only 1 of the planned 12 questions are shared across the runs; component effects cannot be generalized.
<!-- RESULTS:END -->

**What the results show / limits**

The full agent scored 97% correctness on answerable questions, compared with 78% for Naive RAG. The largest gap was on the eight multi-hop questions, where scores were 94% and 50% respectively. The agent averaged 174 seconds and 20,383 tokens per question, compared with 31 seconds and 3,515 tokens for the baseline. Kimi K3 served as both answer model and judge, so judge bias is possible. The small dataset and single-question ablations limit how broadly these results can be applied.

### Reproduce

Evaluation runs call the configured LLM and may spend credits. Use a separate results directory for each model.
The commands below reproduce the complete baseline and full-agent runs. The optional ablations cost additional calls.

```powershell
python -m eval.validate_dataset                      # check gold pages against YOUR PDFs (no API key)
python -m eval.run_eval --config naive --results-dir eval/kimi_results --dry-run
python -m eval.run_eval --config naive --sequential --results-dir eval/kimi_results
python -m eval.run_eval --config full --sequential --results-dir eval/kimi_results
# Optional full ablations
foreach ($c in "no_planner", "no_get_page", "no_verifier") {
    python -m eval.run_eval --config $c --subset ablation --sequential --results-dir eval/kimi_results
}
python -m eval.report --results-dir eval/kimi_results --write
```
Runs are **resumable**: results are cached after every question, and a daily-quota stop saves its progress.
Run the same command again the next day.

### Running the benchmark on a free API tier
Free tiers limit both tokens and *requests* per day (at the time of writing Groq lists 100 requests and 200K tokens
per day for `gpt-oss-120b`), and one agent question makes roughly 8-19 LLM calls. Options: use `--limit N` per day;
give each role its own model or provider in `.env` (quotas are per model); run the judge on a different provider
(also fairer grading); or run the benchmark on a pay-as-you-go key (a few dollars).

## Project structure

```
src/
  ingest.py       PDF -> title + clean pages -> chunks -> Qdrant (dense + sparse vectors)
  vectorstore.py  hybrid_search: RRF fusion + cross-encoder rerank + optional per-paper filter
  tools.py        list_papers, search_papers, get_page, web_search
  state.py        graph state, reducers, structured outputs (Pydantic)
  prompts.py      every prompt in one file
  nodes.py        planner, retrieval worker (agent), synthesizer, verifier, finalize
  graph.py        LangGraph assembly, run_agent, stream_agent
  naive_rag.py    the baseline
  resilience.py   pacing, retries, daily-limit handling
  llm.py          Groq / Google / Moonshot, per-role models
  api.py          FastAPI (+ SSE streaming)       render.py  citation numbering for the UI
app.py            Streamlit UI (live trace, numbered citations, source passages)
eval/             dataset, gold-page resolver, judge, runner, report, validators
tests/            offline tests with a fake LLM (no API key): graph wiring, failure handling, API, UI, eval
```

## Design notes and limitations
- **Gold terms, not gold pages**: no page number is typed by hand, so the dataset survives re-ingestion. The validator tells you when a question does not match your PDFs.
- **Held-out papers**: Reflexion, Voyager and Gorilla are not in the corpus, but surveys describe them. `eval.validate_dataset` warns when an "unanswerable" question is actually answerable.
- **Judge bias**: an LLM judge favours answers in its own style; use a different model than the agent and check a sample by hand.
- **Local Qdrant** is single-process. For several users, move to Qdrant in Docker (only `get_client()` changes).
- **English papers only** by default; for French/Arabic documents switch the embedding model in `src/config.py`.
- The corpus is a snapshot: the agent cannot know about papers that are not indexed (that is what the abstention tests check).
