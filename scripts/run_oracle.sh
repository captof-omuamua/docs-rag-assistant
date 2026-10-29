#!/usr/bin/env bash
# Gold-page diagnostic, unattended: answer dev + test with the gold pages given (Gemma 4),
# then swap vLLM to the judge, grade, and write reports/oracle.md.
# Splits our errors into "retrieval missed the page" vs "the model got it wrong".
# Run: bash scripts/run_oracle.sh > logs/oracle.log 2>&1
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python

wait_vllm() {  # up to 15 min
  for _ in $(seq 450); do curl -sf localhost:8000/v1/models >/dev/null && return 0; sleep 2; done
  echo "vLLM did not start"; exit 1
}

pkill -f "uvicorn docs_rag.api" || true  # free its ~3 GB of GPU memory
curl -sf localhost:8000/v1/models | grep -q gemma || {
  pkill -f "bin/vllm serve" || true; sleep 10
  scripts/serve_llm.sh & wait_vllm
}
for split in dev test; do $PY scripts/eval_answers.py --split "$split" --oracle; done

pkill -f "bin/vllm serve" || true; sleep 15
MODEL=Qwen/Qwen3-VL-8B-Instruct GPU_UTIL=0.90 scripts/serve_llm.sh & wait_vllm
$PY scripts/grade_answers.py outputs/answers/*_oracle.jsonl --judge Qwen/Qwen3-VL-8B-Instruct
$PY scripts/report_oracle.py
pkill -f "bin/vllm serve" || true
echo "oracle done"
