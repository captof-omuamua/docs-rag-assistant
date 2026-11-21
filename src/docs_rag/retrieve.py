"""Search: dense or hybrid (dense + BM25 fused with RRF), optional doc filter, optional rerank."""

from dataclasses import dataclass

from qdrant_client import QdrantClient, models

# The GPU models (torch, fastembed) are imported inside the functions that use them, so the
# light install used in CI can import this module and test the pure logic.
BM25 = "Qdrant/bm25"
_bm25 = None


def bm25_query(text: str) -> models.SparseVector:
    from fastembed import SparseTextEmbedding

    global _bm25
    _bm25 = _bm25 or SparseTextEmbedding(BM25)
    s = next(iter(_bm25.query_embed(text)))
    return models.SparseVector(indices=s.indices.tolist(), values=s.values.tolist())


@dataclass
class Hit:
    chunk_id: str
    doc_name: str
    pages: list[int]
    text: str
    context: str  # text with document name + section headings, for the reranker
    score: float  # search score, or reranker probability after rerank


def _filter(include_docs=None, exclude_companies=None) -> models.Filter | None:
    must = (
        [models.FieldCondition(key="doc_name", match=models.MatchAny(any=include_docs))]
        if include_docs
        else []
    )
    must_not = (
        [models.FieldCondition(key="company", match=models.MatchAny(any=exclude_companies))]
        if exclude_companies
        else []
    )
    return models.Filter(must=must, must_not=must_not) if (must or must_not) else None


def search(
    client: QdrantClient,
    collection: str,
    query: str,
    embed_model: str,
    mode: str = "dense",
    limit: int = 50,
    include_docs: list[str] | None = None,
    exclude_companies: list[str] | None = None,
) -> list[Hit]:
    flt = _filter(include_docs, exclude_companies)
    from docs_rag.models import embed_query

    dense = embed_query(embed_model, query)
    if mode == "dense":
        res = client.query_points(
            collection, query=dense, using="dense", limit=limit, query_filter=flt
        )
    elif mode == "hybrid":
        res = client.query_points(
            collection,
            prefetch=[
                models.Prefetch(query=dense, using="dense", limit=limit, filter=flt),
                models.Prefetch(query=bm25_query(query), using="bm25", limit=limit, filter=flt),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=limit,
        )
    else:
        raise ValueError(mode)
    return [
        Hit(
            p.payload["chunk_id"],
            p.payload["doc_name"],
            p.payload["pages"],
            p.payload["text"],
            p.payload.get("context", p.payload["text"]),
            p.score,
        )
        for p in res.points
    ]


def gold_hits(client: QdrantClient, collection: str, doc_name: str, pages: list[int]) -> list[Hit]:
    """Diagnostic only: every chunk of `doc_name` that sits on one of the gold `pages`."""
    flt = models.Filter(
        must=[
            models.FieldCondition(key="doc_name", match=models.MatchValue(value=doc_name)),
            models.FieldCondition(key="pages", match=models.MatchAny(any=pages)),
        ]
    )
    points, _ = client.scroll(collection, scroll_filter=flt, limit=200, with_payload=True)
    return [
        Hit(
            p.payload["chunk_id"],
            p.payload["doc_name"],
            p.payload["pages"],
            p.payload["text"],
            p.payload.get("context", p.payload["text"]),
            1.0,
        )
        for p in points
    ]


def rerank(query: str, hits: list[Hit], model: str | None, top_k: int = 5) -> list[Hit]:
    if not model:  # no reranker: keep the search order (and its scores), load nothing
        return hits[:top_k]
    if not hits:
        return []
    from docs_rag.models import reranker

    scores = reranker(model).score(query, [h.context for h in hits])
    for h, s in zip(hits, scores, strict=True):
        h.score = s
    return sorted(hits, key=lambda h: h.score, reverse=True)[:top_k]
