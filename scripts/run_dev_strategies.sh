#!/usr/bin/env bash
# Retrieval-strategy A/B on the DEV split, unattended:
#   single      one search (baseline, with the current prompt)
#   plan        + search for each figure the question needs
#   plan+retry  + one more search for any figure still missing
# plus plan+retry with the company's filings hidden (refusals must not get worse).
# Then swap vLLM to the judge, grade everything still ungraded, and print the comparison.
# Run: bash scripts/run_dev_strategies.sh > logs/dev_strategies.log 2>&1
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
$PY scripts/eval_answers.py --split dev --strategy single --name dev_v6_single
$PY scripts/eval_answers.py --split dev --strategy plan --name dev_v6_plan
$PY scripts/eval_answers.py --split dev --strategy plan+retry --name dev_v6_plan-retry
$PY scripts/eval_answers.py --split dev --strategy plan+retry --unanswerable \
  --name dev_v6_plan-retry_unans

serve Qwen/Qwen3-VL-8B-Instruct 0.90
$PY scripts/grade_answers.py outputs/answers/dev_v6_*.jsonl \
  outputs/answers/test_*_oracle.jsonl --judge Qwen/Qwen3-VL-8B-Instruct
$PY scripts/report_runs.py outputs/answers/dev_v6_*.graded.jsonl
$PY scripts/report_oracle.py
pkill -f "bin/vllm serve" || true
echo "dev strategies done"
