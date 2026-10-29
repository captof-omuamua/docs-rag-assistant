# docs-rag-assistant

**Chat with your company's documents. Every answer cites the page it came from, and it says so
when the answer isn't in the documents.** Runs fully on one laptop GPU, with no API costs.

Measured on [FinanceBench](https://github.com/patronus-ai/financebench) (questions about real
SEC 10-K/10-Q filings, with verified answers):

- **61.8% correct** on 102 held-out questions searching all 84 filings at once, and **66.7%**
  when the question's filing is selected, with a local 4-bit Gemma 4 26B. The FinanceBench
  paper reports 19% and 50% for GPT-4-Turbo in those two settings (caveats below).
- **82.4% on the "metrics" questions** (figures and ratios from the financial statements).
- **98% correct refusals** when the company's filings are removed from the index.
- **Every shown citation is checked in code** against the source text; a figure that isn't in
  the cited page is never shown as a citation.
- ~4 s per question (p50, 7 s p95) on an RTX 5090 laptop GPU (24 GB).

![Results next to published FinanceBench numbers](docs/images/results.png)

A ratio that needs two financial statements, each figure cited to its page and checked:

![Chat UI answering Adobe's FY2017 operating cash flow ratio with citations to pages 61 and 57](docs/images/chat.jpg)

## How it works

```mermaid
flowchart LR
  A[PDF / DOCX / MD] --> B[Docling parse<br/>tables + page numbers]
  B --> C[~512-token chunks<br/>tables as markdown]
  C --> D[(Qdrant<br/>dense + BM25)]
  Q[Question] --> E[Top 50 by<br/>Qwen3-Embedding]
  D --> E
  E --> F[Qwen3-Reranker<br/>top 5]
  Q --> P[LLM plans searches:<br/>one per needed figure]
  P --> S[Search each figure<br/>in the same filings]
  F --> G
  S --> G[Gemma 4 26B on vLLM<br/>JSON: facts, calculation,<br/>answer, answerable, missing]
  G --> H{Facts found<br/>in cited source?}
  H -- yes --> I[Answer + page citations]
  G -- figure still missing --> R[One more search<br/>for that figure] --> G
  H -- no / unanswerable --> J[Refuse]
```

1. **Search for each figure, not just the question.** A ratio like "operating cash flow /
   current liabilities" needs the cash-flow statement *and* the balance sheet. The model first
   lists the figures it needs ("total current liabilities 2017"); each is searched inside the
   filings the question points to. If it still reports a figure missing, it searches once more.
2. **Facts before answers.** The model lists each figure with its source number **before** it
   answers (`facts` → `calculation` → `answer` → `answerable`), and code checks every fact
   against the source it names.

Design and alternatives: [docs/adr/0001-local-rag-architecture.md](docs/adr/0001-local-rag-architecture.md).

| Part | Choice |
|---|---|
| Parsing | Docling (MIT), tables kept, RapidOCR for scanned pages |
| Chunking | Docling HybridChunker, ~512 tokens, headings + document name prefixed |
| Search | Qdrant: Qwen3-Embedding-0.6B (dense) + BM25; filter by document |
| Rerank | Qwen3-Reranker-0.6B, top 50 → top 5 |
| Answer | Gemma 4 26B-A4B (4-bit AWQ) on vLLM, JSON schema output; OpenAI or Anthropic via config |
| App | FastAPI (`/chat`, `/ingest`, `/documents`, `/health`, API key) + Gradio chat and upload UI |

## Results

All numbers from `make eval`; per-question outputs are in `outputs/` (not committed: data licence).
Dev split: 48 questions used for every design choice. Test split: 102 questions, run once.

### Answers (test, 102 questions)

| Setting | Correct | Wrong | Refused |
|---|---|---|---|
| All 84 filings in one index | **61.8%** | 28.4% | 9.8% |
| Only the question's own filing | **66.7%** | 24.5% | 8.8% |
| Company's filings hidden (right move: refuse) | – | 2.0% | **98.0%** |
| *First version (one search), all filings* | *54.9%* | *27.5%* | *17.6%* |
| *First version (one search), own filing* | *54.9%* | *28.4%* | *16.7%* |

By question type (all filings): metrics-generated **82.4%**, domain-relevant 47.1%,
novel-generated 55.9% (34 questions each, so ±1 question = ±3 points).

**Where the remaining errors are.** Handing Gemma the gold evidence pages (same 5-passage
budget) scores **71.6%** on test and 75.0% on dev. That is the ceiling for this model with
perfect retrieval; the per-figure search closed about 40% of the gap from the first version
(54.9% → 61.8%, ceiling 71.6%). Going past ~72% needs a stronger reader, not better search.
Tables: [reports/answers_v6.md](reports/answers_v6.md), [reports/oracle.md](reports/oracle.md).

Published reference points, same benchmark, GPT-4-Turbo, human-graded
([Islam et al. 2023](https://arxiv.org/abs/2311.11944)):

| Setup in the paper | Correct |
|---|---|
| Shared vector store | 19% |
| Single vector store (one filing) | 50% |
| Whole filing in the prompt | 79% |

**Read the comparison with care.** (1) We index the 84 filings the open set asks about; the
paper's shared store covers more filings, which is harder. (2) We grade with an LLM judge, the
paper graded by hand. (3) We report 102 test questions, not all 150. (4) The paper's results are
from 2023 retrieval tooling. The fair claim: a local pipeline on one laptop GPU beats the
paper's retrieval baselines and published single-pass RAG results from 2024–25 (47–57%); it does
not reach long-context GPT-4-Turbo (79%) or 2026 agentic systems built on frontier API models
(84–93%, partly vendor-reported).

### Retrieval (test, top 5, all filings)

| Setup | Page recall | Answer number in top-5 text* | Time / query |
|---|---|---|---|
| Dense | 0.657 | 0.844 | 0.05 s |
| Hybrid (dense + BM25, RRF) | 0.529 | 0.844 | 0.02 s |
| Dense + Qwen3 reranker (**used**) | **0.794** | 0.812 | 1.3 s |
| Hybrid + Qwen3 reranker | 0.775 | 0.812 | 1.3 s |
| Dense + bge-reranker-v2-m3 | 0.588 | 0.781 | 0.4 s |

\*For the 32 test questions whose gold answer number appears verbatim in the evidence. Gold
pages are strict: a 10-K repeats figures (capex appears in both the cash-flow statement and the
MD&A), so a correct chunk can sit on a non-gold page. Full table: [reports/retrieval.md](reports/retrieval.md).

Findings: hybrid search **hurt** without a reranker (as also reported in
[arXiv 2602.17981](https://arxiv.org/abs/2602.17981)); the Qwen3 reranker beat bge-reranker-v2-m3.

### How the answers were graded

1. Code first: a number in the answer matching the gold number within 1% counts as correct,
   allowing the dataset's known % vs ratio and millions vs billions mix-ups.
2. Otherwise an LLM judge decides correct / incorrect: Qwen3-VL-8B, a different model family
   from the generator. A second judge (Qwen3.5-4B) re-graded the 181 judged answers of the
   first-version runs: **91.2% agreement, Cohen's kappa 0.82**. The second judge was more
   lenient (109 vs 99 correct), so all headline numbers use the stricter first judge.

### What didn't work

- **A reranker-score threshold for refusals.** Chosen on dev (0.998), it cut the first version's
  test accuracy from 54.9% to 15.7% while only lowering wrong answers from 27.5% to 4.9%: scores bunch
  near 1, so the threshold doesn't transfer. It is off by default; the model's own
  `answerable` flag plus the citation check does the refusing.
- Prompt iterations on dev are logged in [docs/dev_log.md](docs/dev_log.md).

## Limitations

- 29 of 102 test questions (28.4%) get a wrong answer. "Domain-relevant" analyst questions
  ("Is 3M a capital-intensive business?") are the weakest type at 47.1%: the gold answer takes
  a view the model hedges on or reaches by a different metric.
- Answers can depend on wording. Asked for Adobe's operating cash flow ratio without the
  benchmark's exact phrasing, it once divided by the *change* in current liabilities from the
  cash-flow statement (6.48) instead of the balance-sheet total (0.83). Each figure was quoted
  correctly; the choice of figure was wrong. The citations make such mistakes easy to spot.
- Even with the gold pages, Gemma 4 gets 21.6% of test questions wrong, so a stronger reader
  (thinking mode, or sending hard questions to a frontier model) is the next lever; see
  [docs/improvement_plan.md](docs/improvement_plan.md).
- OCR for scanned PDFs is built in (RapidOCR) but not measured: FinanceBench filings have text.
- Docker Compose runs Qdrant only. The app needs the GPU, and this machine's Docker has no NVIDIA
  runtime, so the API runs from the Python environment.

## Quickstart

Needs an NVIDIA GPU with 24 GB, Docker, and [uv](https://docs.astral.sh/uv/).

```bash
make setup        # .venv with the full stack
make up           # Qdrant in Docker
make data         # FinanceBench questions + 84 filings (~160 MB)
make parse        # Docling, ~25 min on an RTX 5090 laptop
make index        # chunk + embed into Qdrant, ~10 min
make serve-llm    # Gemma 4 on vLLM at :8000 (in another terminal)
make api          # http://localhost:8080/docs and the chat UI at /ui
```

Ask a question over the API:

```bash
curl -s localhost:8080/chat -H "X-API-Key: change-me" -H "content-type: application/json" \
  -d '{"question": "What was 3M'\''s capital expenditure in FY2018?"}'
```

Use OpenAI or Anthropic instead of the local model: set `RAG_LLM_PROVIDER` and `RAG_LLM_MODEL`
(keys come from `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` in your shell). Every LLM call logs
tokens, latency and cost to `logs/llm_calls.jsonl`.

Embed the chat on a website with one tag (Gradio web component):

```html
<script type="module" src="https://gradio.s3-us-west-2.amazonaws.com/6.31.0/gradio.js"></script>
<gradio-app src="https://YOUR-HOST/ui"></gradio-app>
```

---

Author: Sisir Kausthubh. Code licence: MIT. FinanceBench is CC BY-NC 4.0 and is not included;
`make data` downloads it.
