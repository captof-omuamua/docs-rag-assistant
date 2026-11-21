"""Chunk every parsed filing and load it into Qdrant (dense + BM25).

Run: make index
"""

import json
import time

from qdrant_client import QdrantClient

from docs_rag.chunk import chunk_document, load_chunks, make_chunker, save_chunks
from docs_rag.config import settings
from docs_rag.index import create_collection, index_chunks


def doc_meta() -> dict:
    rows = [
        json.loads(line) for line in open(settings.data_dir / "financebench" / "questions.jsonl")
    ]
    return {
        r["doc_name"]: {
            "company": r["company"],
            "doc_type": r["doc_type"],
            "period": r["doc_period"],
        }
        for r in rows
    }


def main() -> None:
    fb = settings.data_dir / "financebench"
    meta = doc_meta()
    chunks_path = fb / "chunks.jsonl"

    if not chunks_path.exists():
        chunker = make_chunker(settings.embed_model)
        chunks = []
        for f in sorted((fb / "parsed").glob("*.json")):
            m = meta[f.stem]
            title = f"{m['company']} {m['doc_type'].upper()} {m['period']} ({f.stem})"
            chunks += chunk_document(chunker, f, title)
            print(f"chunked {f.stem}", flush=True)
        save_chunks(chunks, chunks_path)
    chunks = load_chunks(chunks_path)
    print(f"{len(chunks)} chunks from {len({c.doc_name for c in chunks})} filings", flush=True)

    client = QdrantClient(
        settings.qdrant_url, api_key=settings.qdrant_api_key or None, timeout=120
    )
    create_collection(client, settings.collection, dim=1024)
    t = time.time()
    index_chunks(client, settings.collection, chunks, meta, settings.embed_model)
    print(f"indexed in {time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    main()
