# CPU image of the API: search runs on CPU, no GPU needed.
FROM python:3.12-slim

# Non-root user: a bug in the service cannot touch the host or the image's files.
RUN useradd --create-home --uid 1000 app
WORKDIR /app

# 1) CPU-only torch first (about 200 MB; the default wheel carries CUDA and is over 2 GB).
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu

# 2) The package and its `ml` extra. The API imports gradio (UI), docling (ingest, lazily),
#    sentence-transformers and fastembed (query embedding). Editable, so ROOT is /app.
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir -e ".[ml]"

# Defaults for a CPU box. Secrets (RAG_API_KEY, ANTHROPIC_API_KEY) come from the run-time
# environment, never from the image.
# RAG_TOP_K and RAG_CONTEXT_TOKENS come from the measured rule in docs/evaluation.md (development questions).
ENV RAG_DEVICE=cpu \
    RAG_RERANK_MODEL="" \
    RAG_TOP_K=10 \
    RAG_CONTEXT_TOKENS=5000 \
    RAG_LLM_PROVIDER=anthropic \
    RAG_LLM_MODEL=claude-haiku-5-5 \
    RAG_REQUEST_LOG=/app/logs/requests.jsonl \
    HF_HOME=/home/app/.cache/huggingface

RUN mkdir -p /app/logs /home/app/.cache/huggingface && chown -R app:app /app /home/app
USER app

EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8080/health', timeout=4)"

# ONE worker only: the rate limiter and the daily spend total live in process memory, so more
# workers would each allow their own full limit and spend. Scale by a bigger box, not workers.
CMD ["uvicorn", "docs_rag.api:app", "--host", "0.0.0.0", "--port", "8080", "--workers", "1"]
