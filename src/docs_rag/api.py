"""HTTP API. Run: make api  ->  docs at http://localhost:8080/docs, chat UI at /ui

Every route except /health needs the header  X-API-Key: <RAG_API_KEY>  (/metrics also accepts
Authorization: Bearer <key>, which is what Prometheus sends).

Service rules, all set by environment variables (see ServiceSettings):
- refuses to start while the API key is still the default "change-me"
- /ingest answers 404 unless RAG_ENABLE_INGEST=1
- /chat: question length limit, per-key rate limit, daily spend cap
- answering errors become a clean JSON 502/503 with a trace id
"""

import logging
import secrets
import shutil
import tempfile
import threading
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel
from pydantic_settings import BaseSettings, SettingsConfigDict
from qdrant_client import QdrantClient

from docs_rag import observe
from docs_rag.answer import answer
from docs_rag.config import ROOT, settings

log = logging.getLogger("docs_rag.api")
VERSION = "0.1.0"
DEFAULT_KEY = "change-me"


class ServiceSettings(BaseSettings):
    """Service rules. Read from RAG_* environment variables (or .env); other keys are ignored."""

    model_config = SettingsConfigDict(env_file=".env", env_prefix="RAG_", extra="ignore")

    allow_default_key: bool = False  # only for local development and tests
    enable_ingest: bool = False  # /ingest is off unless asked for
    enable_ui: bool = True  # the Gradio page at /ui
    preload: bool = False  # RAG_PRELOAD=1: load the search model and run one query at start-up
    enable_demo_page: bool = True  # the one-page demo at GET /
    enable_docs: bool = True  # /docs, /redoc, /openapi.json (off in Lambda: they need no key)
    max_question_chars: int = 2000
    rate_per_min: int = 30  # per API key
    daily_usd_cap: float = 1.0
    metrics_public: bool = False
    request_log: Path = ROOT / "logs" / "requests.jsonl"


_svc = ServiceSettings()
spend = observe.DailySpend()


class RateLimiter:
    """Sliding one-minute window per key, in memory (one process; resets on restart)."""

    def __init__(self) -> None:
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def retry_after(self, who: str, limit: int, now: float | None = None) -> int:
        """0 if the request may go ahead (and is counted); else seconds until it may."""
        now = time.monotonic() if now is None else now
        with self._lock:
            hits = self._hits[who]
            while hits and now - hits[0] >= 60:
                hits.popleft()
            if len(hits) >= limit:
                return max(1, int(60 - (now - hits[0])) + 1)
            hits.append(now)
            return 0


limiter = RateLimiter()


def check_start_up(svc: ServiceSettings, api_key: str) -> None:
    """Refuse to run with a guessable key: a public service with 'change-me' is an open door."""
    if (api_key == DEFAULT_KEY or not api_key) and not svc.allow_default_key:
        raise RuntimeError(
            "RAG_API_KEY is unset or still the default 'change-me'. Set a real key, "
            "or RAG_ALLOW_DEFAULT_KEY=1 for local development only."
        )


def start_up() -> None:
    """Load settings, check the key, rebuild today's spend from the log. Runs at import."""
    global _svc, limiter
    _svc = ServiceSettings()
    check_start_up(_svc, settings.api_key)
    limiter = RateLimiter()
    spend.rebuild(_svc.request_log)
    observe.DAILY_CAP.set(_svc.daily_usd_cap)
    observe.set_build_info(VERSION, settings.llm_provider, settings.llm_model)


def warm_up() -> None:
    """Load the search model and embed one dummy query, so the first real call is fast."""
    from docs_rag.models import embed_query

    embed_query(settings.embed_model, "warm-up")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    if _svc.preload:
        warm_up()
    yield


start_up()

app = FastAPI(
    lifespan=lifespan,
    title="docs-rag-assistant",
    version=VERSION,
    docs_url="/docs" if _svc.enable_docs else None,
    redoc_url="/redoc" if _svc.enable_docs else None,
    openapi_url="/openapi.json" if _svc.enable_docs else None,
)
client = QdrantClient(settings.qdrant_url, api_key=settings.qdrant_api_key or None)


@app.middleware("http")
async def add_trace_id(request: Request, call_next):
    """One id per request: in the response header and in the log line."""
    request.state.trace_id = observe.new_trace_id()
    response = await call_next(request)
    response.headers["X-Trace-Id"] = request.state.trace_id
    return response


def _same(a: str, b: str) -> bool:
    return secrets.compare_digest(a.encode(), b.encode())  # constant time: no timing leak


def require_key(x_api_key: str = Header(default="")) -> str:
    """Returns the short key id (for the log) once the key checks out."""
    if not _same(x_api_key, settings.api_key):
        raise HTTPException(status_code=401, detail="missing or wrong X-API-Key")
    return observe.key_id(x_api_key)


def require_key_or_public_metrics(
    x_api_key: str = Header(default=""), authorization: str = Header(default="")
) -> None:
    if _svc.metrics_public:
        return
    bearer = authorization.removeprefix("Bearer ").strip()
    if not (_same(x_api_key, settings.api_key) or _same(bearer, settings.api_key)):
        raise HTTPException(status_code=401, detail="missing or wrong key")


def require_ingest_enabled() -> None:
    if not _svc.enable_ingest:
        raise HTTPException(status_code=404, detail="Not Found")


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
    trace_id: str = ""
    model: str = ""


# The demo page is one HTML file, read once at start-up. It holds no key and no data.
DEMO_HTML = (Path(__file__).parent / "static" / "demo.html").read_text(encoding="utf-8")


if _svc.enable_demo_page:

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def demo_page() -> str:
        return DEMO_HTML


@app.get("/health")
def health() -> dict:
    try:
        up = client.collection_exists(settings.collection)
    except Exception:  # noqa: BLE001 - the container health probe must answer, not crash
        up = False
    return {"status": "ok", "qdrant": up}


@app.get("/metrics")
def metrics(_: None = Depends(require_key_or_public_metrics)) -> Response:
    body, content_type = observe.render_metrics()
    return Response(body, media_type=content_type)


def _finish(trace_id: str, kid: str, qchars: int, started: float, outcome: str, a=None) -> None:
    """Write the log line and update the metrics and the spend total for one /chat request."""
    seconds = round(time.perf_counter() - started, 3)
    # getattr with defaults: these fields are added to Answer by another change.
    timings = dict(getattr(a, "timings", None) or {})
    in_tok = int(getattr(a, "in_tokens", 0) or 0)
    out_tok = int(getattr(a, "out_tokens", 0) or 0)
    usd = float(getattr(a, "usd", None) or getattr(a, "cost_usd", 0) or 0)
    observe.write_log_line(
        _svc.request_log,
        {
            "ts": observe.now_iso(),
            "trace_id": trace_id,
            "outcome": outcome,
            "seconds": seconds,
            "timings": timings,
            "provider": settings.llm_provider,
            "model": getattr(a, "model", "") or settings.llm_model,
            "in_tokens": in_tok,
            "out_tokens": out_tok,
            "usd": usd,
            "question_chars": qchars,  # the length only, never the question
            "key_id": kid,
        },
    )
    observe.record_metrics(outcome, seconds, timings, in_tok, out_tok, usd)
    spend.add(usd)


def _error(trace_id: str, status: int, detail: str, headers: dict | None = None) -> JSONResponse:
    return JSONResponse(
        {"detail": detail, "trace_id": trace_id}, status_code=status, headers=headers
    )


def _answer_error(exc: Exception) -> tuple[int, str, str]:
    """(http status, outcome kind, message) for a failure inside the answering code."""
    kind = getattr(exc, "kind", None)  # LLMError carries a kind
    if kind in {"rate_limit", "connection"}:
        return 503, kind, "the language model is busy or unreachable; try again shortly"
    if kind:
        return 502, kind, "the language model could not answer this request"
    return 503, "backend", "a backend service failed; try again shortly"


class Rejected(Exception):
    """A request stopped by a service rule or an answering failure (already logged)."""

    def __init__(self, status: int, kind: str, detail: str, headers: dict | None = None):
        super().__init__(detail)
        self.status, self.kind, self.detail, self.headers = status, kind, detail, headers


def guarded_chat(question: str, documents: list[str] | None, kid: str, trace_id: str):
    """The one path to the model, used by /chat and by the web UI: limits, log, metrics, spend.

    The caller has already checked the key and passes its short id. Raises Rejected.
    """
    started = time.perf_counter()
    qchars = len(question)

    def reject(status: int, kind: str, detail: str, headers: dict | None = None):
        _finish(trace_id, kid, qchars, started, f"error:{kind}")
        raise Rejected(status, kind, detail, headers)

    if qchars > _svc.max_question_chars:
        reject(422, "too_long", f"question is over {_svc.max_question_chars} characters")
    wait = limiter.retry_after(kid, _svc.rate_per_min)
    if wait:
        reject(429, "over_rate", "too many requests", {"Retry-After": str(wait)})
    if spend.total() >= _svc.daily_usd_cap:
        reject(503, "over_budget", "daily budget reached")

    try:
        a = answer(
            question,
            client,
            include_docs=documents,
            threshold=settings.threshold,
            strategy=settings.strategy,
        )
    except Exception as exc:  # noqa: BLE001 - any failure must become clean JSON, not a trace
        status, kind, message = _answer_error(exc)
        log.exception("answering failed trace_id=%s kind=%s", trace_id, kind)
        reject(status, kind, message)

    outcome = "answered" if not a.refused else f"refused:{a.reason}"
    _finish(trace_id, kid, qchars, started, outcome, a)
    return a


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest, request: Request, kid: str = Depends(require_key)):
    trace_id = request.state.trace_id
    try:
        a = guarded_chat(req.question, req.documents, kid, trace_id)
    except Rejected as r:
        return _error(trace_id, r.status, r.detail, r.headers)
    return ChatResponse(
        answer=a.text,
        refused=a.refused,
        reason=a.reason,
        citations=[
            CitationOut(n=c.n, document=c.doc_name, pages=c.pages, quote=c.quote)
            for c in a.citations
        ],
        seconds=round(a.seconds, 2),
        trace_id=trace_id,
        model=getattr(a, "model", "") or settings.llm_model,
    )


def valid_ui_key(key: str) -> str | None:
    """Short key id if the access key typed into the web page is right, else None."""
    return observe.key_id(key) if key and _same(key, settings.api_key) else None


def ui_chat(question: str, documents: list[str] | None, key: str) -> str:
    """Web-page chat: same rules as /chat. Returns the text to show; never raises."""
    from docs_rag.ui import format_answer  # lazy: needs gradio

    kid = valid_ui_key(key)
    if kid is None:
        return "Enter a valid access key to ask a question."  # no model call is made
    try:
        return format_answer(guarded_chat(question, documents, kid, observe.new_trace_id()))
    except Rejected as r:
        return f"Sorry: {r.detail}."


@app.get("/documents", dependencies=[Depends(require_key)])
def documents() -> list[dict]:
    if not client.collection_exists(settings.collection):
        return []
    facets = client.facet(settings.collection, key="doc_name", limit=10_000).hits
    return sorted(
        ({"document": f.value, "chunks": f.count} for f in facets), key=lambda d: d["document"]
    )


@app.post("/ingest", dependencies=[Depends(require_ingest_enabled), Depends(require_key)])
def ingest(file: UploadFile) -> dict:
    from docs_rag.ingest import ingest_file  # heavy (docling); only needed when ingest is on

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
if _svc.enable_ui:
    import gradio as gr

    from docs_rag.ui import build_ui

    try:
        app = gr.mount_gradio_app(
            app, build_ui(client, ui_chat, valid_ui_key, _svc.enable_ingest), path="/ui"
        )
    except Exception:  # noqa: BLE001 - building the page lists documents, so it needs the database
        log.exception("chat UI not mounted: database unreachable at start-up; the API still runs")
