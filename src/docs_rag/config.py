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
    qdrant_api_key: str = ""  # RAG_QDRANT_API_KEY; empty = no key (local Qdrant)
    collection: str = "financebench"

    # Retrieval models (run in-process with sentence-transformers)
    embed_model: str = "Qwen/Qwen3-Embedding-0.6B"
    # "" (RAG_RERANK_MODEL="") means no reranker: search order is kept, nothing is loaded.
    rerank_model: str = "Qwen/Qwen3-Reranker-0.6B"
    device: str = "cuda"  # RAG_DEVICE: "cuda" (float16) or "cpu" (float32)
    # CPU weight precision of the search model (RAG_EMBED_PRECISION): "float32" (default) or
    # "bfloat16" (half the memory: fits a 3,008 MB Lambda; same search quality on the dev split).
    embed_precision: str = "float32"
    top_k: int = 5  # passages handed on after search / rerank (RAG_TOP_K)
    context_tokens: int = 4000  # passage budget of the prompt, in tokens (RAG_CONTEXT_TOKENS)

    # Generator: "vllm" (local, OpenAI-compatible), "openai" or "anthropic"
    llm_provider: str = "vllm"
    llm_model: str = "cyankiwi/gemma-4-26B-A4B-it-AWQ-4bit"
    vllm_base_url: str = "http://localhost:8000/v1"
    llm_effort: str = "medium"  # Claude thinking depth (output_config.effort), pinned
    llm_timeout_s: float = 600.0  # per-request timeout; long thinking replies can pass 120 s
    llm_retries: int = 2  # extra tries after rate-limit, connection or 5xx errors (not timed runs)

    # Gate-1 refusal threshold on the top reranker score (tuned on the dev split)
    threshold: float = 0.0

    # Retrieval strategy: "single" | "plan" | "plan+retry" (best on the dev split)
    strategy: str = "plan+retry"

    # API
    api_key: str = "change-me"


settings = Settings()
