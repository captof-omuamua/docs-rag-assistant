#!/usr/bin/env bash
# Final TEST run for the strategy chosen on dev (plan+retry), unattended, then grade.
# Run: bash scripts/run_test_strategy.sh > logs/test_strategy.log 2>&1
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python

wait_vllm() {  # up to 15 min
  for _ in $(seq 450); do curl -sf localhost:8000/v1/models >/dev/null && return 0; sleep 2; done
  echo "vLLM did not start"; exit 1
}
serve() {  # $1 model, $2 GPU share (no-op if that model is already being served)
  curl -sf localhost:8000/v1/models | grep -q "$1" && return 0
  pkill -f "bin/vllm serve" || true; sleep 15
  MODEL="$1" GPU_UTIL="$2" scripts/serve_llm.sh & wait_vllm
}

serve cyankiwi/gemma-4-26B-A4B-it-AWQ-4bit 0.80
$PY scripts/eval_answers.py --split test --strategy plan+retry --name test_v6_plan-retry
$PY scripts/eval_answers.py --split test --strategy plan+retry --scope single \
  --name test_v6_plan-retry_single
$PY scripts/eval_answers.py --split test --strategy plan+retry --unanswerable \
  --name test_v6_plan-retry_unans

serve Qwen/Qwen3-VL-8B-Instruct 0.90
$PY scripts/grade_answers.py outputs/answers/test_v6_*.jsonl --judge Qwen/Qwen3-VL-8B-Instruct
$PY scripts/report_runs.py outputs/answers/test_v6_*.graded.jsonl
pkill -f "bin/vllm serve" || true
echo "test strategy done"
