"""Add one uploaded file (PDF, DOCX, Markdown) to the index: parse -> chunk -> embed -> Qdrant."""

import tempfile
from functools import cache
from pathlib import Path

from qdrant_client import QdrantClient

from docs_rag.chunk import chunk_document, make_chunker
from docs_rag.config import settings
from docs_rag.index import create_collection, index_chunks
from docs_rag.parse import make_converter, parse_pdf


@cache
def _converter():
    return make_converter(ocr=True)  # uploads may be scans: OCR bitmap regions with RapidOCR


@cache
def _chunker():
    return make_chunker(settings.embed_model)


def ingest_file(client: QdrantClient, path: Path, company: str = "uploaded") -> int:
    """Index one file under doc_name = its file stem. Returns the number of chunks."""
    create_collection(client, settings.collection, dim=1024, reset=False)
    with tempfile.TemporaryDirectory() as tmp:
        parsed = parse_pdf(_converter(), path, Path(tmp))  # Docling also reads DOCX / MD
        chunks = chunk_document(_chunker(), parsed, title=path.stem)
    index_chunks(
        client, settings.collection, chunks, {path.stem: {"company": company}}, settings.embed_model
    )
    return len(chunks)
