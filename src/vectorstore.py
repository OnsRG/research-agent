"""
Hybrid search over local Qdrant.

1. Dense search (meaning) + sparse BM25 search (exact keywords)
2. Fused with Reciprocal Rank Fusion (RRF)
3. Reranked with a cross-encoder (reads query + chunk together, more precise)

Optional `source` filter: search only inside one paper.

Note: local Qdrant (path=...) allows only ONE process at a time per folder.
Use get_client() everywhere so the whole app shares the same client.
"""
import atexit
import threading
from functools import lru_cache

from fastembed import SparseTextEmbedding, TextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder
from qdrant_client import QdrantClient, models

from src import config
from src.ingest import chunk_header

# Local Qdrant + CPU models are not safe for parallel calls. When LangGraph runs
# workers in parallel, this lock makes searches wait their turn instead of crashing.
_search_lock = threading.Lock()


@lru_cache(maxsize=1)
def get_client() -> QdrantClient:
    client = QdrantClient(path=str(config.QDRANT_PATH))
    atexit.register(client.close)   # close cleanly when Python exits (releases the folder lock)
    return client


@lru_cache(maxsize=1)
def _dense_model() -> TextEmbedding:
    return TextEmbedding(config.DENSE_MODEL)


@lru_cache(maxsize=1)
def _sparse_model() -> SparseTextEmbedding:
    return SparseTextEmbedding(config.SPARSE_MODEL)


@lru_cache(maxsize=1)
def _reranker() -> TextCrossEncoder:
    return TextCrossEncoder(config.RERANK_MODEL)


def hybrid_search(query: str, top_k: int = config.DEFAULT_TOP_K, source: str | None = None) -> list[dict]:
    """Return the top_k chunks: {chunk_id, source, title, page, chunk_index, text, score}.

    source: optional file name (e.g. "react_2210.03629.pdf") to search inside one paper only.
    """
    query_filter = None
    if source:
        query_filter = models.Filter(
            must=[models.FieldCondition(key="source", match=models.MatchValue(value=source))]
        )

    with _search_lock:
        # query_embed (not passage_embed): models treat questions and documents slightly differently
        dense = next(iter(_dense_model().query_embed(query)))
        sparse = next(iter(_sparse_model().query_embed(query)))

        response = get_client().query_points(
            collection_name=config.COLLECTION,
            prefetch=[
                models.Prefetch(query=dense.tolist(), using="dense",
                                limit=config.PREFETCH_LIMIT, filter=query_filter),
                models.Prefetch(
                    query=models.SparseVector(indices=sparse.indices.tolist(), values=sparse.values.tolist()),
                    using="sparse", limit=config.PREFETCH_LIMIT, filter=query_filter,
                ),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=max(top_k, config.RERANK_CANDIDATES),
            with_payload=True,
        )
        candidates = [point.payload for point in response.points]
        if not candidates:
            return []

        # Rerank with the same header used at indexing time, so the reranker
        # knows which paper each chunk comes from.
        texts = [chunk_header(c.get("title", c["source"]), c["page"]) + c["text"] for c in candidates]
        scores = list(_reranker().rerank(query, texts))

    ranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)[:top_k]
    return [{**payload, "score": round(float(score), 4)} for payload, score in ranked]
