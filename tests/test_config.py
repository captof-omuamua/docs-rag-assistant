from docs_rag.config import Settings


def test_defaults_point_at_local_services():
    s = Settings()
    assert s.qdrant_url.startswith("http://localhost")
    assert s.llm_provider == "vllm"


def test_env_overrides(monkeypatch):
    monkeypatch.setenv("RAG_LLM_PROVIDER", "openai")
    assert Settings().llm_provider == "openai"
