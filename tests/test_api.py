import pytest

pytest.importorskip("gradio")  # the full stack isn't installed in CI
from fastapi.testclient import TestClient  # noqa: E402

from docs_rag.api import app  # noqa: E402


def test_routes_need_the_api_key():
    c = TestClient(app)
    assert c.post("/chat", json={"question": "hi"}).status_code == 401
    assert c.get("/documents", headers={"X-API-Key": "wrong"}).status_code == 401
