"""The demo page at GET /: served only when enabled, and it never carries a key."""

import os

os.environ["RAG_ALLOW_DEFAULT_KEY"] = "1"
os.environ["RAG_ENABLE_UI"] = "0"  # no Gradio page: it would query the database while building

import importlib  # noqa: E402

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from docs_rag import api  # noqa: E402


@pytest.fixture
def make_client(monkeypatch):
    """The route is chosen at import time, so reload the module after setting the env."""

    def make(**env) -> TestClient:
        for k, v in env.items():
            monkeypatch.setenv(k, v)
        importlib.reload(api)
        return TestClient(api.app)

    yield make
    monkeypatch.undo()
    importlib.reload(api)


def test_page_served_with_form_and_examples(make_client):
    r = make_client().get("/")
    assert r.status_code == 200
    assert "text/html" in r.headers["content-type"]
    assert "Filing Q&amp;A — live demo" in r.text
    assert 'id="form"' in r.text and 'type="password"' in r.text
    for q in ["Verizon's total debt", "3M's total revenue", "Adobe's operating margin", "Zorblax"]:
        assert q in r.text


def test_page_holds_no_key(make_client):
    r = make_client(RAG_API_KEY="very-secret-test-key").get("/")
    assert "very-secret-test-key" not in r.text
    assert "sk-" not in r.text


def test_page_off_returns_404(make_client):
    assert make_client(RAG_ENABLE_DEMO_PAGE="0").get("/").status_code == 404


def test_chat_still_needs_a_key(make_client):
    assert make_client().post("/chat", json={"question": "hi"}).status_code == 401
