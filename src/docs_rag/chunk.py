"""DoclingDocument -> chunks of ~512 tokens with page numbers, ready to index.

Docling's HybridChunker splits along the document structure (sections, paragraphs, tables),
merges small neighbours up to the token limit, and repeats a table's header when it has to split
a table. Each chunk's embedded text starts with the document name and its section headings, so
"Revenue ... 2018" stays findable even when the chunk itself never names the company.
"""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from docling.chunking import HybridChunker
from docling_core.transforms.chunker.hierarchical_chunker import (
    ChunkingDocSerializer,
    ChunkingSerializerProvider,
)
from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer
from docling_core.transforms.serializer.markdown import MarkdownTableSerializer
from docling_core.types.doc import DoclingDocument
from transformers import AutoTokenizer


class MarkdownTables(ChunkingSerializerProvider):
    """Write tables as markdown rows: ~3x fewer tokens than the default "row, col = value"."""

    def get_serializer(self, doc):
        return ChunkingDocSerializer(doc=doc, table_serializer=MarkdownTableSerializer())


@dataclass
class Chunk:
    id: str  # "<doc_name>:<n>"
    doc_name: str
    pages: list[int]  # 1-based pages this chunk's text comes from
    headings: list[str]
    text: str  # what the LLM reads and the citation quotes from
    embed_text: str  # text + document/heading context, used for search


def make_chunker(tokenizer_name: str, max_tokens: int = 512) -> HybridChunker:
    tok = HuggingFaceTokenizer(
        tokenizer=AutoTokenizer.from_pretrained(tokenizer_name), max_tokens=max_tokens
    )
    return HybridChunker(tokenizer=tok, serializer_provider=MarkdownTables())


def chunk_document(chunker: HybridChunker, doc_json: Path, title: str) -> list[Chunk]:
    doc = DoclingDocument.model_validate(json.loads(doc_json.read_text()))
    chunks = []
    for n, c in enumerate(chunker.chunk(doc)):
        pages = sorted({p.page_no for item in c.meta.doc_items for p in item.prov})
        headings = c.meta.headings or []
        chunks.append(
            Chunk(
                id=f"{doc_json.stem}:{n}",
                doc_name=doc_json.stem,
                pages=pages,
                headings=headings,
                text=c.text,
                embed_text=f"{title}\n{' > '.join(headings)}\n{c.text}".strip(),
            )
        )
    return chunks


def save_chunks(chunks: list[Chunk], path: Path) -> None:
    path.write_text("\n".join(json.dumps(asdict(c)) for c in chunks))


def load_chunks(path: Path) -> list[Chunk]:
    return [Chunk(**json.loads(line)) for line in path.read_text().splitlines()]
