"""All settings in one place, read from environment variables (or a local .env file)."""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="RAG_", extra="ignore")

    # Where downloaded PDFs, parsed pages and eval outputs live (never committed).
    data_dir: Path = ROOT / "data"
    reports_dir: Path = ROOT / "reports"

    # Vector store
    qdrant_url: str = "http://localhost:6333"
    collection: str = "financebench"

    # Retrieval models (run in-process with sentence-transformers)
    embed_model: str = "Qwen/Qwen3-Embedding-0.6B"
    rerank_model: str = "Qwen/Qwen3-Reranker-0.6B"

    # Generator: "vllm" (local, OpenAI-compatible), "openai" or "anthropic"
    llm_provider: str = "vllm"
    llm_model: str = "cyankiwi/gemma-4-26B-A4B-it-AWQ-4bit"
    vllm_base_url: str = "http://localhost:8000/v1"

    # Gate-1 refusal threshold on the top reranker score (tuned on the dev split)
    threshold: float = 0.0

    # Retrieval strategy: "single" | "plan" | "plan+retry" (best on the dev split)
    strategy: str = "plan+retry"

    # API
    api_key: str = "change-me"


settings = Settings()
