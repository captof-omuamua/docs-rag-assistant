from docs_rag.config import Settings


def test_defaults_point_at_local_services():
    s = Settings()
    assert s.qdrant_url.startswith("http://localhost")
    assert s.llm_provider == "vllm"


def test_env_overrides(monkeypatch):
    monkeypatch.setenv("RAG_LLM_PROVIDER", "openai")
    assert Settings().llm_provider == "openai"


def test_qdrant_api_key_default_empty_and_env(monkeypatch):
    monkeypatch.delenv("RAG_QDRANT_API_KEY", raising=False)
    assert Settings(_env_file=None).qdrant_api_key == ""
    monkeypatch.setenv("RAG_QDRANT_API_KEY", "k-test")
    assert Settings(_env_file=None).qdrant_api_key == "k-test"


def test_qdrant_client_gets_the_key(monkeypatch):
    """api.py builds its client at import; check the key reaches QdrantClient (empty -> None)."""
    import subprocess
    import sys

    code = (
        "import qdrant_client as q\n"
        "seen = {}\n"
        "class Fake:\n"
        "    def __init__(self, url, **kw): seen.update(kw)\n"
        "q.QdrantClient = Fake\n"
        "import docs_rag.api\n"
        "print(seen.get('api_key'))\n"
    )
    base = {"RAG_ALLOW_DEFAULT_KEY": "1", "RAG_ENABLE_UI": "0", "PATH": ""}
    out = lambda extra: subprocess.run(  # noqa: E731
        [sys.executable, "-c", code], env={**base, **extra}, capture_output=True, text=True
    ).stdout.strip()
    assert out({}) == "None"
    assert out({"RAG_QDRANT_API_KEY": "k-test"}) == "k-test"
