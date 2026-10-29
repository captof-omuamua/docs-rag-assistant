.PHONY: setup up down data parse index eval-retrieval serve-llm answers grade report eval api figures test lint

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
