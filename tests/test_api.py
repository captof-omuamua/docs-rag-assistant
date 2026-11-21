"""API service rules, with the answering code replaced by a fake (no database, GPU or network)."""

import json
import os
from dataclasses import dataclass, field

# Must be set before docs_rag.api is imported: it checks the key at import time.
os.environ["RAG_ALLOW_DEFAULT_KEY"] = "1"
os.environ["RAG_ENABLE_UI"] = "0"  # no Gradio page: it would query the database while building

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from docs_rag import api  # noqa: E402

QUESTION = "What was the zebra-unique-phrase capex?"


@dataclass
class FakeAnswer:
    text: str = "42"
    refused: bool = False
    reason: str = "answered"
    citations: list = field(default_factory=list)
    seconds: float = 1.5
    timings: dict = field(default_factory=lambda: {"search": 0.2, "read": 1.3})
    in_tokens: int = 100
    out_tokens: int = 20
    usd: float = 0.01
    model: str = "fake-model"


@pytest.fixture
def make_client(monkeypatch, tmp_path):
    """Build a client after applying env settings; the log goes to a temp folder."""
    log = tmp_path / "requests.jsonl"

    def make(**env) -> TestClient:
        monkeypatch.setenv("RAG_REQUEST_LOG", str(log))
        for k, v in env.items():
            monkeypatch.setenv(k, str(v))
        monkeypatch.setattr(api, "answer", lambda *a, **k: FakeAnswer())
        api.start_up()  # re-read the environment, reset the limiter, rebuild spend from the log
        return TestClient(api.app)

    make.log = log
    yield make
    monkeypatch.undo()
    api.start_up()


def post(c, question=QUESTION, key=None):
    return c.post(
        "/chat", json={"question": question}, headers={"X-API-Key": key or api.settings.api_key}
    )


def test_refuses_to_start_with_default_key(monkeypatch):
    monkeypatch.delenv("RAG_ALLOW_DEFAULT_KEY")
    monkeypatch.setattr(api.settings, "api_key", "change-me")
    with pytest.raises(RuntimeError, match="change-me"):
        api.start_up()
    monkeypatch.setenv("RAG_ALLOW_DEFAULT_KEY", "1")
    api.start_up()  # the development escape hatch works
    monkeypatch.setattr(api.settings, "api_key", "a-real-key")
    monkeypatch.delenv("RAG_ALLOW_DEFAULT_KEY")
    api.start_up()  # a real key starts fine without it


def test_routes_need_the_api_key(make_client):
    c = make_client()
    assert c.post("/chat", json={"question": "hi"}).status_code == 401
    assert c.get("/documents", headers={"X-API-Key": "wrong"}).status_code == 401
    assert post(c, key="wrong").status_code == 401


def test_chat_ok_keeps_old_fields_and_adds_new(make_client):
    r = post(make_client())
    body = r.json()
    assert r.status_code == 200
    assert {"answer", "refused", "reason", "citations", "seconds"} <= set(body)
    assert body["trace_id"] == r.headers["X-Trace-Id"]
    assert body["model"] == "fake-model"


def test_ingest_is_off_by_default(make_client):
    c = make_client()
    files = {"file": ("a.md", b"hello")}
    assert (
        c.post("/ingest", files=files, headers={"X-API-Key": api.settings.api_key}).status_code
        == 404
    )


def test_long_question_is_422(make_client):
    c = make_client(RAG_MAX_QUESTION_CHARS=10)
    assert post(c, "x" * 11).status_code == 422
    assert post(c, "x" * 10).status_code == 200


def test_rate_limit_is_429_with_retry_after(make_client):
    c = make_client(RAG_RATE_PER_MIN=2)
    assert post(c).status_code == 200
    assert post(c).status_code == 200
    r = post(c)
    assert r.status_code == 429
    assert int(r.headers["Retry-After"]) >= 1


def test_rate_limiter_window_expires():
    lim = api.RateLimiter()
    assert lim.retry_after("k", 1, now=0) == 0
    assert lim.retry_after("k", 1, now=30) > 0
    assert lim.retry_after("k", 1, now=61) == 0


def test_spend_cap_is_503(make_client):
    c = make_client(RAG_DAILY_USD_CAP=0.015)
    assert post(c).status_code == 200  # costs 0.01, under the cap
    assert post(c).status_code == 200  # total 0.02, now over it
    r = post(c)
    assert r.status_code == 503
    assert r.json()["detail"] == "daily budget reached"


def test_spend_is_rebuilt_from_the_log_at_start(make_client):
    c = make_client()
    post(c)
    post(c)
    c2 = make_client(RAG_DAILY_USD_CAP=0.02)  # restart: reads the two lines back
    assert post(c2).status_code == 503


def test_metrics_need_key_and_show_counters(make_client):
    c = make_client()
    post(c)
    assert c.get("/metrics").status_code == 401
    r = c.get("/metrics", headers={"X-API-Key": api.settings.api_key})
    assert r.status_code == 200
    for name in (
        "rag_requests_total",
        "rag_request_seconds",
        "rag_stage_seconds",
        "rag_tokens_total",
        "rag_cost_usd_total",
        "rag_daily_spend_usd",
        "rag_build_info",
    ):
        assert name in r.text
    bearer = {"Authorization": f"Bearer {api.settings.api_key}"}
    assert c.get("/metrics", headers=bearer).status_code == 200  # what Prometheus sends


def test_metrics_can_be_public(make_client):
    assert make_client(RAG_METRICS_PUBLIC=1).get("/metrics").status_code == 200


def test_log_line_has_the_fields_and_no_secrets(make_client):
    c = make_client()
    r = post(c)
    raw = make_client.log.read_text()
    rec = json.loads(raw.splitlines()[-1])
    assert set(rec) == {
        "ts",
        "trace_id",
        "outcome",
        "seconds",
        "timings",
        "provider",
        "model",
        "in_tokens",
        "out_tokens",
        "usd",
        "question_chars",
        "key_id",
    }
    assert rec["trace_id"] == r.headers["X-Trace-Id"]
    assert rec["outcome"] == "answered"
    assert rec["question_chars"] == len(QUESTION)
    assert rec["timings"] == {"search": 0.2, "read": 1.3}
    assert len(rec["key_id"]) == 8
    assert "zebra-unique-phrase" not in raw
    assert api.settings.api_key not in raw


def test_refusal_outcome_names_the_reason(make_client, monkeypatch):
    c = make_client()
    monkeypatch.setattr(
        api, "answer", lambda *a, **k: FakeAnswer(refused=True, reason="low_retrieval_score")
    )
    post(c)
    rec = json.loads(make_client.log.read_text().splitlines()[-1])
    assert rec["outcome"] == "refused:low_retrieval_score"


def test_trace_id_on_every_response(make_client):
    c = make_client()
    assert "X-Trace-Id" in c.get("/health").headers
    assert "X-Trace-Id" in post(c, key="wrong").headers


class FakeLLMError(Exception):
    def __init__(self, kind):
        super().__init__(kind)
        self.kind = kind


@pytest.mark.parametrize(
    ("exc", "status"),
    [
        (FakeLLMError("api_error"), 502),
        (FakeLLMError("rate_limit"), 503),
        (ConnectionError("qdrant down: secret-host:6333"), 503),
    ],
)
def test_answer_errors_become_clean_json(make_client, monkeypatch, exc, status):
    c = make_client()

    def boom(*a, **k):
        raise exc

    monkeypatch.setattr(api, "answer", boom)
    r = post(c)
    assert r.status_code == status
    body = r.json()
    assert body["trace_id"] == r.headers["X-Trace-Id"]
    assert "secret-host" not in r.text and "Traceback" not in r.text
    assert json.loads(make_client.log.read_text().splitlines()[-1])["outcome"].startswith("error:")


# ---- web UI goes through the same guarded path ----


def test_ui_chat_without_key_makes_no_model_call(make_client, monkeypatch):
    pytest.importorskip("gradio")
    make_client()
    calls = []
    monkeypatch.setattr(api, "answer", lambda *a, **k: calls.append(1) or FakeAnswer())
    assert "access key" in api.ui_chat(QUESTION, None, "")
    assert "access key" in api.ui_chat(QUESTION, None, "wrong")
    assert calls == []


def test_ui_chat_with_key_is_logged_and_counted(make_client):
    pytest.importorskip("gradio")
    make_client()
    out = api.ui_chat(QUESTION, None, api.settings.api_key)
    assert "42" in out
    raw = make_client.log.read_text()
    assert json.loads(raw.splitlines()[-1])["outcome"] == "answered"
    assert "zebra-unique-phrase" not in raw and api.settings.api_key not in raw


def test_ui_chat_obeys_limits(make_client):
    pytest.importorskip("gradio")
    make_client(RAG_MAX_QUESTION_CHARS=5)
    assert "Sorry" in api.ui_chat(QUESTION, None, api.settings.api_key)


class _NoDb:
    def collection_exists(self, name):
        return False


@pytest.mark.parametrize("ingest_on", [False, True])
def test_ui_upload_tab_only_when_ingest_is_on(ingest_on):
    gr = pytest.importorskip("gradio")
    from docs_rag.ui import build_ui

    ui = build_ui(_NoDb(), api.ui_chat, api.valid_ui_key, ingest_on)
    labels = [getattr(b, "label", None) for b in ui.blocks.values() if isinstance(b, gr.Tab)]
    assert ("Upload" in labels) is ingest_on
    assert "Chat" in labels


def test_daily_cap_is_exported(make_client):
    c = make_client(RAG_DAILY_USD_CAP=0.5)
    r = c.get("/metrics", headers={"X-API-Key": api.settings.api_key})
    assert "rag_daily_cap_usd 0.5" in r.text


def test_docs_pages_can_be_switched_off():
    """/docs, /redoc and /openapi.json need no key, so Lambda turns them off (RAG_ENABLE_DOCS=0)."""
    import subprocess
    import sys

    code = (
        "from fastapi.testclient import TestClient\n"
        "from docs_rag.api import app\n"
        "c = TestClient(app)\n"
        "print([c.get(p).status_code for p in ('/docs', '/redoc', '/openapi.json')])\n"
    )
    base = {**os.environ, "RAG_ALLOW_DEFAULT_KEY": "1", "RAG_ENABLE_UI": "0"}
    on = subprocess.run([sys.executable, "-c", code], env=base, capture_output=True, text=True)
    off = subprocess.run(
        [sys.executable, "-c", code],
        env={**base, "RAG_ENABLE_DOCS": "0"},
        capture_output=True,
        text=True,
    )
    assert on.stdout.strip() == "[200, 200, 200]", on.stderr[-500:]
    assert off.stdout.strip() == "[404, 404, 404]", off.stderr[-500:]
