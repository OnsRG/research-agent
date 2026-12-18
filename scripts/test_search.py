"""
Phase 1 check: does hybrid search return relevant chunks with exact page numbers?

Run from the project root:
    python -m scripts.test_search
    python -m scripts.test_search "your own question"
"""
import sys

from src.vectorstore import hybrid_search
from src.vectorstore import get_client

DEFAULT_QUESTIONS = [
    "How does ReAct combine reasoning traces and actions?",
    "What problem does Lost in the Middle describe?",
    "How do generative agents use memory and reflection?",
]

questions = sys.argv[1:] or DEFAULT_QUESTIONS
for question in questions:
    print("=" * 80)
    print(f"Q: {question}")
    for rank, hit in enumerate(hybrid_search(question, top_k=3), start=1):
        preview = hit["text"][:160].replace("\n", " ")
        print(f"  {rank}. [{hit['source']}, p.{hit['page']}] score={hit['score']}")
        print(f"     {preview}...")

get_client().close()