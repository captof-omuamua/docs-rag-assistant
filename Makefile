.PHONY: setup up down data parse index eval-retrieval serve-llm answers grade report eval api figures test lint smoke-claude pilot stage1-dev stage1-test gate gate-ci gate-live safety load-test docker-build api-ops ops-up full-up ops-down

PY := .venv/bin/python

setup:  ## Create .venv with the full local stack (GPU laptop)
	~/.local/bin/uv venv --allow-existing --python 3.12 .venv
	~/.local/bin/uv pip install --python $(PY) -e ".[ml,dev]"

up:  ## Start Qdrant
	docker compose up -d

down:
	docker compose down

data:  ## Download FinanceBench questions + 84 filings (~160 MB) into data/
	mkdir -p logs && $(PY) scripts/download_data.py 2>&1 | tee logs/download.log

parse:  ## Parse all filings with Docling on the GPU (resumable); watch: tail -f logs/parse.*.log
	$(PY) scripts/parse_all.py 0/2 > logs/parse.0.log 2>&1 & \
	$(PY) scripts/parse_all.py 1/2 > logs/parse.1.log 2>&1; wait

test:  ## CPU-only tests
	$(PY) -m pytest -q

lint:
	$(PY) -m ruff check .

index:  ## Chunk parsed filings and load them into Qdrant (needs: make up)
	$(PY) scripts/build_index.py 2>&1 | tee logs/index.log

eval-retrieval:  ## Retrieval ablation -> reports/retrieval.md
	$(PY) scripts/eval_retrieval.py 2>&1 | tee logs/eval_retrieval.log

serve-llm:  ## Start Gemma 4 on vLLM at :8000 (log: logs/vllm.log)
	scripts/serve_llm.sh

answers:  ## Answer dev + test questions in 3 settings (needs: make up, serve-llm); log: logs/answers.log
	for split in dev test; do \
	  $(PY) scripts/eval_answers.py --split $$split --scope shared; \
	  $(PY) scripts/eval_answers.py --split $$split --scope single; \
	  $(PY) scripts/eval_answers.py --split $$split --scope shared --unanswerable; \
	done > logs/answers.log 2>&1

api:  ## API at http://localhost:8080 (docs: /docs, chat UI: /ui); needs: make up, serve-llm
	$(PY) -m uvicorn docs_rag.api:app --host 127.0.0.1 --port 8080

grade:  ## Grade saved answers (serve the judge first: MODEL=Qwen/Qwen3-VL-8B-Instruct GPU_UTIL=0.9 scripts/serve_llm.sh)
	$(PY) scripts/grade_answers.py outputs/answers/*.jsonl --judge Qwen/Qwen3-VL-8B-Instruct > logs/grade.log 2>&1

report:  ## Results table -> reports/answers.md
	$(PY) scripts/report_answers.py

eval: eval-retrieval answers grade report  ## Full evaluation (switch the vLLM model before `grade`)

figures:  ## README chart -> docs/images/results.png
	$(PY) scripts/make_figures.py

smoke-claude:  ## One tiny Claude API call to check the key and the code path (costs under a cent)
	$(PY) scripts/smoke_claude.py

pilot:  ## Stage 1 pilot: 10 dev questions per model
	$(PY) scripts/run_stage1.py --phase pilot

stage1-dev:  ## Stage 1 development runs
	$(PY) scripts/run_stage1.py --phase dev

stage1-test:  ## Stage 1 test runs (each scored once)
	$(PY) scripts/run_stage1.py --phase test

gate:  ## Quality gate, free: replay saved dev recordings
	$(PY) scripts/gate.py --replay recordings/dev

gate-ci:  ## Quality gate on the small made-up fixture (what CI runs)
	$(PY) scripts/gate.py --replay tests/fixtures/mini

gate-live:  ## Quality gate against the real API, 20 dev questions (about $0.50)
	$(PY) scripts/gate.py --live 20

safety:  ## Prompt-injection and service-rule safety tests
	$(PY) scripts/safety_eval.py

load-test:  ## Load test of the running API
	$(PY) scripts/load_test.py

docker-build:  ## Build the CPU image
	docker build -t docs-rag-assistant:dev .

ops-up:  ## Start Prometheus + Grafana (scrapes a service on this laptop or in the app container)
	docker compose --profile ops up -d

full-up:  ## Start the app container too (needs RAG_API_KEY and ANTHROPIC_API_KEY in your shell)
	docker compose --profile full up -d

ops-down:  ## Stop everything started by ops-up or full-up (qdrant is left running)
	docker compose --profile full --profile ops stop prometheus grafana app

api-ops:  ## API on the Docker bridge address with public /metrics, so Prometheus can scrape it (LAN cannot)
	RAG_METRICS_PUBLIC=1 $(PY) -m uvicorn docs_rag.api:app --workers 1 --port 8080 --host $$(docker network inspect bridge -f '{{(index .IPAM.Config 0).Gateway}}')
