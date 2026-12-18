"""Central settings for the project. Change values here, not inside other files."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# ------------------------------------------------------------------ Folders
DATA_DIR = ROOT / "data"                                   # your PDFs go here
PROCESSED_DIR = DATA_DIR / "processed"
PAGES_FILE = PROCESSED_DIR / "pages.jsonl"                 # cleaned full pages (used by get_page)
PAPERS_FILE = PROCESSED_DIR / "papers.json"                # list of papers + titles (used by list_papers)
FILTERED_FILE = PROCESSED_DIR / "filtered_chunks.jsonl"    # chunks dropped as reference lists (check them!)
QDRANT_PATH = ROOT / "qdrant_db"                           # local Qdrant storage (no Docker needed)

# ------------------------------------------------------------------ Qdrant
COLLECTION = "papers"

# ------------------------------------------------------------------ Models (FastEmbed, CPU)
DENSE_MODEL = "BAAI/bge-small-en-v1.5"        # meaning-based search (English only)
DENSE_DIM = 384                               # must match DENSE_MODEL
# French/Arabic documents? Use a multilingual model, for example:
# DENSE_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"; DENSE_DIM = 384
SPARSE_MODEL = "Qdrant/bm25"                  # keyword-based search
RERANK_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"

# ------------------------------------------------------------------ Cleaning
CUT_REFERENCES = True   # True for research papers. Set False for reports, manuals, contracts...

# Safety net: drop chunks that look like a reference list even if the "References" cut failed.
# A chunk is dropped when it has at least this many citation markers (et al., arXiv, [12], Proceedings...).
REF_MARKER_THRESHOLD = 8

# If a title is detected wrongly, fix it here: {"file_name.pdf": "Correct Title"}
TITLE_OVERRIDES = {
    "agent_security_bench_2410.02644.pdf": "Agent Security Bench (ASB): Formalizing and Benchmarking Attacks and Defenses in LLM-based Agents",
    "agentbench_2308.03688.pdf": "AgentBench: Evaluating LLMs as Agents",
    "agentic_rag_survey_2501.09136.pdf": "Agentic Retrieval-Augmented Generation: A Survey on Agentic RAG",
    "autogen_2308.08155.pdf": "AutoGen: Enabling Next-Gen LLM Applications via Multi-Agent Conversation",
    "injecagent_2403.02691.pdf": "InjecAgent: Benchmarking Indirect Prompt Injections in Tool-Integrated Large Language Model Agents",
    "metagpt_2308.00352.pdf": "MetaGPT: Meta Programming for A Multi-Agent Collaborative Framework",
    "ragchecker_2408.08067.pdf": "RAGChecker: A Fine-grained Framework for Diagnosing Retrieval-Augmented Generation",
    "react_2210.03629.pdf": "ReAct: Synergizing Reasoning and Acting in Language Models",
    "self_rag_2310.11511.pdf": "Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection",
    "swe_bench_2310.06770.pdf": "SWE-bench: Can Language Models Resolve Real-World GitHub Issues?",
    "toolllm_2307.16789.pdf": "ToolLLM: Facilitating Large Language Models to Master 16000+ Real-world APIs",
}
# ------------------------------------------------------------------ Chunking (counted in words)
CHUNK_WORDS = 220
CHUNK_OVERLAP = 40

# ------------------------------------------------------------------ Search
PREFETCH_LIMIT = 20      # candidates taken from each search (dense and sparse) before fusion
RERANK_CANDIDATES = 40   # fused candidates sent to the cross-encoder
DEFAULT_TOP_K = 5

# ------------------------------------------------------------------ Agent tools
TOOL_TEXT_WORDS = 120    # words per chunk shown to the LLM in search results (keeps context small)
MAX_PAGE_WORDS = 1500    # cap for get_page output
WEB_MAX_RESULTS = 3

# ------------------------------------------------------------------ Agent loop (Phase 3)
MAX_SUB_QUERIES = 3        # planner never creates more than this
MAX_WORKER_STEPS = 4       # LLM calls per retrieval worker before it must stop
MAX_KEEP_PER_WORKER = 6    # evidence items a worker passes to the synthesizer
MAX_VERIFY_RETRIES = 1     # synthesizer retries after a failed verification
SYNTH_EVIDENCE_WORDS = 250 # words per evidence item shown to synthesizer / verifier

# --- Phase 4 settings ---
# (appended by scripts/patch_config.py)
TOOL_TEXT_WORDS = 100           # words per chunk shown to the LLM in search results (smaller = fewer tokens)
MAX_PAGE_WORDS = 800            # cap for get_page output (page 1 = abstract + intro fits; fewer tokens re-sent each step)
ALLOW_PARTIAL_ANSWERS = True    # keep verified claims when the full answer fails verification

# Evaluation
EVAL_DIR = ROOT / "eval"
DATASET_FILE = EVAL_DIR / "dataset.json"
RESULTS_DIR = EVAL_DIR / "results"
# USD per 1M tokens, used for the "cost per question" column. EDIT to your provider's current price.
PRICE_INPUT_PER_M = 0.15
PRICE_OUTPUT_PER_M = 0.60
