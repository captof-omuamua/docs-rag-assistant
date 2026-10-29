"""HTTP API. Run: make api  ->  docs at http://localhost:8080/docs, chat UI at /ui

Every route except /health needs the header  X-API-Key: <RAG_API_KEY>.
"""

import shutil
import tempfile
from pathlib import Path

import gradio as gr
from fastapi import Depends, FastAPI, Header, HTTPException, UploadFile
from pydantic import BaseModel
from qdrant_client import QdrantClient

from docs_rag.answer import answer
from docs_rag.config import settings
from docs_rag.ingest import ingest_file

app = FastAPI(title="docs-rag-assistant", version="0.1.0")
client = QdrantClient(settings.qdrant_url)


def require_key(x_api_key: str = Header(default="")) -> None:
    if x_api_key != settings.api_key:
        raise HTTPException(status_code=401, detail="missing or wrong X-API-Key")


class ChatRequest(BaseModel):
    question: str
    documents: list[str] | None = None  # restrict the search to these doc_names


class CitationOut(BaseModel):
    n: int
    document: str
    pages: list[int]
    quote: str


class ChatResponse(BaseModel):
    answer: str
    refused: bool
    reason: str
    citations: list[CitationOut]
    seconds: float


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "qdrant": client.collection_exists(settings.collection)}


@app.post("/chat", response_model=ChatResponse, dependencies=[Depends(require_key)])
def chat(req: ChatRequest) -> ChatResponse:
    a = answer(
        req.question,
        client,
        include_docs=req.documents,
        threshold=settings.threshold,
        strategy=settings.strategy,
    )
    return ChatResponse(
        answer=a.text,
        refused=a.refused,
        reason=a.reason,
        citations=[
            CitationOut(n=c.n, document=c.doc_name, pages=c.pages, quote=c.quote)
            for c in a.citations
        ],
        seconds=round(a.seconds, 2),
    )


@app.get("/documents", dependencies=[Depends(require_key)])
def documents() -> list[dict]:
    if not client.collection_exists(settings.collection):
        return []
    facets = client.facet(settings.collection, key="doc_name", limit=10_000).hits
    return sorted(
        ({"document": f.value, "chunks": f.count} for f in facets), key=lambda d: d["document"]
    )


@app.post("/ingest", dependencies=[Depends(require_key)])
def ingest(file: UploadFile) -> dict:
    suffix = Path(file.filename or "upload.pdf").suffix.lower()
    if suffix not in {".pdf", ".docx", ".md"}:
        raise HTTPException(status_code=400, detail="upload a .pdf, .docx or .md file")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / Path(file.filename).name
        with path.open("wb") as f:
            shutil.copyfileobj(file.file, f)
        n = ingest_file(client, path)
    return {"document": path.stem, "chunks": n}


# The Gradio chat + upload UI is served from the same process at /ui.
from docs_rag.ui import build_ui  # noqa: E402

app = gr.mount_gradio_app(app, build_ui(client), path="/ui")
