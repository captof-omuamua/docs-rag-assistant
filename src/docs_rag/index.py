"""Write chunks into Qdrant with two vectors per chunk: dense (meaning) and BM25 (exact words)."""

import uuid

from fastembed import SparseTextEmbedding
from qdrant_client import QdrantClient, models

from docs_rag.chunk import Chunk
from docs_rag.models import embed_docs
from docs_rag.retrieve import BM25


def create_collection(client: QdrantClient, name: str, dim: int, reset: bool = True) -> None:
    if client.collection_exists(name):
        if not reset:
            return
        client.delete_collection(name)
    client.create_collection(
        name,
        vectors_config={"dense": models.VectorParams(size=dim, distance=models.Distance.COSINE)},
        # IDF is computed by Qdrant across the collection, which is what makes it BM25.
        sparse_vectors_config={"bm25": models.SparseVectorParams(modifier=models.Modifier.IDF)},
    )
    client.create_payload_index(name, "doc_name", models.PayloadSchemaType.KEYWORD)
    client.create_payload_index(name, "company", models.PayloadSchemaType.KEYWORD)


def index_chunks(
    client: QdrantClient, name: str, chunks: list[Chunk], meta: dict, embed_model: str
) -> None:
    """meta: doc_name -> {"company", "doc_type", "period"} used for payload filters."""
    bm25 = SparseTextEmbedding(BM25)
    for i in range(0, len(chunks), 256):
        batch = chunks[i : i + 256]
        texts = [c.embed_text for c in batch]
        dense = embed_docs(embed_model, texts)
        sparse = list(bm25.embed(texts))
        client.upsert(
            name,
            points=[
                models.PointStruct(
                    # Stable id from "<doc>:<n>": re-indexing a document overwrites its own
                    # chunks instead of colliding with another document's.
                    id=str(uuid.uuid5(uuid.NAMESPACE_URL, c.id)),
                    vector={
                        "dense": d,
                        "bm25": models.SparseVector(
                            indices=s.indices.tolist(), values=s.values.tolist()
                        ),
                    },
                    payload={
                        "chunk_id": c.id,
                        "doc_name": c.doc_name,
                        "pages": c.pages,
                        "headings": c.headings,
                        "text": c.text,
                        "context": c.embed_text,
                        **meta.get(c.doc_name, {}),
                    },
                )
                for c, d, s in zip(batch, dense, sparse, strict=True)
            ],
        )
