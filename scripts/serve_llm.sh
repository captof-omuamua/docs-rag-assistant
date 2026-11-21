#!/usr/bin/env bash
# Start the local LLM (Gemma 4 26B-A4B, 4-bit AWQ) on vLLM's OpenAI-compatible API at :8000.
# Uses ~80% of the 24 GB GPU (~19 GB); the rest is for the embedder and reranker in the app process.
# Prompts are ~3k tokens (5 chunks) + up to 1k of answer, so a 5.6k context is enough.
# disable_any_whitespace: without it, a model that wants to stop early inside a JSON schema can
# emit blank lines until max_tokens (seen with Gemma 4 when refusing).
# VLLM: path to a vllm binary (any install >= 0.12). Log: logs/vllm.log
# MAX_SEQS: how many requests the server works on at once (default 2; the grading step uses more).
set -euo pipefail
VLLM="${VLLM:-$HOME/catalog-vlm-cascade/.venv-serve/bin/vllm}"
MODEL="${MODEL:-cyankiwi/gemma-4-26B-A4B-it-AWQ-4bit}"
export VLLM_USE_FLASHINFER_SAMPLER=0  # no CUDA toolkit (nvcc) on this machine
mkdir -p logs
exec "$VLLM" serve "$MODEL" --host 127.0.0.1 --port 8000 \
  --max-model-len 5632 --gpu-memory-utilization "${GPU_UTIL:-0.80}" --max-num-seqs "${MAX_SEQS:-2}" \
  --limit-mm-per-prompt '{"image": 0, "audio": 0}' \
  --structured-outputs-config '{"backend": "xgrammar", "disable_any_whitespace": true}' \
  --default-chat-template-kwargs '{"enable_thinking": false}' > logs/vllm.log 2>&1
