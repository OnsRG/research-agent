## Benchmark results

Closed-corpus benchmark (web search off). Gold pages are found by text matching, not by the retriever. Correctness and faithfulness are scored by an LLM judge.

### Naive RAG vs. Agentic RAG

| Configuration | Questions | Retrieval hit | Correct (single) | Correct (multi-hop) | Correct (all) | Citation faithfulness | Abstains when unanswerable | Wrongly abstains |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Naive RAG | 26 | 83% | 100% | 50% | 78% | 95% | 100% | 0% |
| Agentic RAG (full) | 26 | 94% | 100% | 94% | 97% | 95% | 100% | 0% |

### Speed and token usage

| Configuration | Latency (s) | LLM calls | Tokens / question | Partial answers |
|---|---:|---:|---:|---:|
| Naive RAG | 30.6 | 1.0 | 3,515 | 0% |
| Agentic RAG (full) | 174.4 | 7.6 | 20,383 | 0% |

### Ablation: what does each component add? (1 question, the same for every row)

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
