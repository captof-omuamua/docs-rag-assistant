# docs-rag-assistant

**Chat with your company's documents. Every answer cites the page it came from, and it says so
when the answer isn't in the documents.**

This is a retrieval-augmented generation (RAG) system over Securities and Exchange Commission (SEC) filings: it searches the filings,
gives the best passages to a language model, and checks in code that every quote in the answer
is really on the cited page. It started as a fully local system (one laptop GPU, no API costs).
It is now also:

- **evaluated against three Claude models** (Haiku 5.5, Sonnet 5.5, Opus 5.5) on the same
  questions, search and prompt, under a protocol written down before the first paid call; and
- **deployed as a monitored, serverless service on Amazon Web Services (AWS)** (Lambda and API Gateway in Sydney),
  with alarms, a cost circuit breaker, a budget alert and staged releases, all defined in
  Terraform.

Measured on [FinanceBench](https://github.com/patronus-ai/financebench) (questions about real
SEC 10-K/10-Q filings, with verified answers), 102 held-out test questions, all 84 filings
searched at once:

- **Local Gemma 4 26B (4-bit, laptop GPU): 64.7% correct** (65.0% mean of three runs) at 3.8 s
  median per answer. Version 1 (v1) reported 61.8% with an older grading; see "Results v1" below.
- **Claude Haiku 5.5: 81.4%** at 6.2 s median and $0.90 per 1,000 answers.
  **Sonnet 5.5: 85.3%** ($15.70). **Opus 5.5: 91.2%** ($33.30).
- **98-99% correct refusals** (all four models) when the company's filings are removed from the index.
- **Every shown citation is checked in code** against the source text; a figure that isn't in
  the cited page is never shown as a citation.
- The FinanceBench paper reports 19% and 50% for GPT-4-Turbo in the shared-store and
  single-filing settings (caveats below).

![Results next to published FinanceBench numbers](docs/images/results.png)

### Live demo

The demo is currently switched off.

The deployed service has a one-page demo: type an access code, ask a question, see the answer
with its page citations. A question about a made-up company is refused.

![Live demo page answering a question with sources](docs/images/demo_site_answer.png)

The live service needs an access code (ask the owner). The refusal, the monitoring screenshots
and a request example are in [docs/demo.md](docs/demo.md).

## Results v2: three Claude models against the local model

All numbers are from the 102 test questions, graded once under rules fixed before any test
answer existed. Same search, prompt and passage budget for every model; the only change is the
answering model. Every table and the protocol: [docs/evaluation.md](docs/evaluation.md).

**Speed, accuracy and efficiency together** (main run: all 84 filings searched, one question at a time, timed):

| Model | Correct, run 1 (95% interval) | Runs 2 and 3 | Mean of 3 | Refused | Median s | 95th percentile (p95) s | $ per 1,000 answers | Energy |
|---|---|---|---|---|---|---|---|---|
| Local Gemma 4 26B (laptop GPU) | 66 (64.7%; 55.1-73.3) | 67, 66 | 65.0% | 10 | 3.8 | 7.7 | electricity only | 498.8 J per answer (GPU; measured on the 48 development questions) |
| Claude Haiku 5.5 | 83 (81.4%; 72.7-87.7) | 83, 87 | 82.7% | 8 | 6.2 | 11.1 | $0.90 | not measured (remote) |
| Claude Sonnet 5.5 | 87 (85.3%; 77.1-90.9) | 85, 90 | 85.6% | 3 | 7.5 | 12.0 | $15.70 | not measured (remote) |
| Claude Opus 5.5 | 93 (91.2%; 84.1-95.3) | 95, 92 | 91.5% | 1 | 9.8 | 15.3 | $33.30 | not measured (remote) |

- **Trade-off, stated plainly.** The more accurate the model, the slower and dearer it is. Opus
  is 26.5 points above the local model at $33.30 per 1,000 answers; Haiku gets +16.7 points for
  $0.90. The local model is the fastest (3.8 s median) and has no per-answer charge, but it
  needs a 24 GB GPU (23.2 GB peak), uses 498.8 joules per answer (0.139 kWh per 1,000; measured on the 48 development questions), and is
  the least accurate.
- **Paired test against the local run** (exact McNemar test; questions only the local model got
  right / only the Claude model got right): Haiku p = 0.0015 (5 / 22), Sonnet p = 0.00005
  (3 / 24), Opus p = 0.0000001 (1 / 28). The local model is not exactly repeatable, so these
  p-values understate the uncertainty somewhat.
- **Old grading, for continuity with the 61.8% of v1** (code check, then the first judge alone):
  the three local runs scored 63, 62 and 64 of 102 (v1's published run, then two repeats);
  Haiku 84; Sonnet 89; Opus 93.
- **How grading works.** A number in the answer within 1% of the gold number counts as correct;
  otherwise judge models decide. The final verdict is the majority of three judges (Qwen3-VL-8B,
  Qwen3.5-4B, Claude Opus 5.5). Why three: a stop rule written in advance fired when the first
  two judges agreed too little (Cohen's kappa 0.62, limit 0.7), so a third judge was added under
  a rule fixed before its verdicts existed. One judge is a Claude model and it also judges
  Claude answers. Detail: [docs/evaluation.md](docs/evaluation.md).

Other settings (single runs, not timed, so seconds are not comparable):

| Setting | Local | Haiku | Sonnet | Opus |
|---|---|---|---|---|
| Own filing only | 64.7% | 84.3% | 89.2% | 92.2% |
| Gold pages given (ceiling of the answering step) | 74.5% | 83.3% | 86.3% | 90.2% |
| Company's filings hidden: correct refusals | 98% | 99% | 99% | 98% |
| Hidden-instruction attacks that succeeded (of 50) | 31 | 3 | 23 | 6 |

The local hidden-filings figure is from the v1 file saved on 29 Oct: 100 of 102 questions were
refused or failed (9 of them model-server errors, counted as refusals as in v1).

**Routing rules** (computed from saved answers, no new calls): (1) local first, Sonnet when the
local model refuses: 72.5% correct at $2.04 per 1,000 answers; (2) local and Haiku both answer,
keep the answer if their figures agree, otherwise Opus answers: 84.3% at $17.48. Rule 1 is
less accurate than Haiku alone and dearer; rule 2 is 2.9 points more accurate at about 19 times
Haiku's cost.

**Which model is deployed.** The pre-registered rule ("cheapest model within 3 points of the
best") would have picked Opus. The owner chose Haiku for cost, overriding the rule.

## Architecture

```mermaid
flowchart LR
  V[Visitor browser] --> G[API Gateway<br/>throttled]
  subgraph AWS[AWS Sydney]
    G --> L[Lambda container<br/>FastAPI + search model]
    PS[Parameter Store<br/>3 secrets] --> L
    L --> CW[CloudWatch<br/>logs and metrics]
    CW --> AL[Alarms]
    AL --> SNS[SNS e-mail]
    AL --> BT[Breaker topic]
    BT --> BF[Breaker function<br/>concurrency 0]
    BF -.-> L
    EB[EventBridge<br/>every 5 min] --> L
    BU[AWS Budgets] --> SNS
  end
  L --> Q[(Qdrant Cloud<br/>search index)]
  L --> C[Claude API<br/>Haiku 5.5]
```

Plain-words walk-through, plus the request, release, evaluation and ingestion flows:
[docs/architecture.md](docs/architecture.md).

The local pipeline (v1, still the default profile):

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

Design and alternatives, as architecture decision records (ADRs): [docs/adr/0001-local-rag-architecture.md](docs/adr/0001-local-rag-architecture.md)
and [docs/adr/0002-api-profile-and-production-layer.md](docs/adr/0002-api-profile-and-production-layer.md).

| Part | Choice |
|---|---|
| Parsing | Docling (MIT), tables kept, RapidOCR for scanned pages |
| Chunking | Docling HybridChunker, ~512 tokens, headings + document name prefixed |
| Search | Qdrant: Qwen3-Embedding-0.6B (dense) + BM25; filter by document |
| Rerank | Qwen3-Reranker-0.6B, top 50 → top 5 (local profile only) |
| Answer | Gemma 4 26B-A4B (4-bit AWQ) on vLLM by default; Claude Haiku 5.5, Sonnet 5.5 or Opus 5.5 through the API profile; JSON schema output |
| App | FastAPI (`/chat`, `/ingest`, `/documents`, `/health`, access code) + Gradio chat and upload UI (local); one demo page at `/` on AWS |

## Production on AWS

The hosted profile has no GPU, so it differs from the laptop in three ways: the search model
runs on the CPU, there is no reranker, and the answering model is Claude Haiku 5.5. It takes the
top 10 passages into a 5,000-token context (a rule chosen earlier on development questions).
Runbook: [docs/deploy_aws.md](docs/deploy_aws.md).

| Piece | What it does |
|---|---|
| Lambda container, 3,008 MB (the account's maximum), x86_64, 120 s timeout | Runs the FastAPI app behind AWS Lambda Web Adapter. 120 s because a cold start reads the 1.2 GB search model (46-62 s once cached); the gateway stops waiting at 30 s |
| API Gateway HTTP API | The only public door; throttled to 1 request a second, burst 3 |
| Qdrant Cloud (free cluster) | Search index: the 35,691 passages copied from the laptop index (5 of 5 test searches returned identical top-10 results) |
| Search model, bfloat16 on CPU | float32 did not fit; bfloat16 (half precision) has the same page recall@10 on the 48 development questions (0.812 vs 0.812). Peak `Max Memory Used` was about 1.93 GB with bfloat16, while float32 hit 3,002 of 3,008 MB and timed out |
| Parameter Store (SecureString) | The three secrets, read at start-up; none is in code, the image or logs |
| Access code on `/chat` | 401 without it; `/docs`, `/openapi.json` and the Gradio UI are switched off in Lambda |
| CloudWatch alarms, e-mailed | Errors, gateway latency 99th percentile (p99) above 25 s for 15 minutes, throttles, more than 600 invocations an hour, a flood of 4xx, one hour of compute in an hour |
| Circuit breaker | The invocations alarm and the compute-hour alarm each trigger a small function that sets the app's reserved concurrency to 0. Tested once: tripped, HTTP 503; reset with `aws lambda delete-function-concurrency`, HTTP 200 |
| AWS Budgets, $10 a month | Counts usage before credits (with credits netted out the cost shows $0 and no alert would fire) |
| EventBridge Scheduler | Calls the `live` alias with a `/health` request every 5 minutes to keep one copy warm (inside the free allowance) |
| Terraform | Everything above is code; the state is in a versioned, encrypted S3 bucket with a lock file |
| Release workflow | Test, build, push, staging check, 10% canary, 100%, or roll back (manual trigger only; not run yet, see limits) |

**Evidence (small samples, measured on AWS on 21 Nov 2026):**

- Warm answers took 8.9-17.3 s over 12 demo questions (laptop with GPU: 6.2 s median on the test set).
- Cold start: 46-62 s once the image is cached (over 120 s the very first start).
- Peak memory about 1.93 GB of 3,008 MB (CloudWatch `Max Memory Used`, 30 calls).
- Three demo answers were correct with page citations: Verizon's total debt for 2022 ($150,639
  million, page 77), 3M's total revenue for 2018 ($32,765 million), and Adobe's operating
  margin falling from about 36.8% to about 34.6% in fiscal 2022. A made-up company was refused.

**Cost.**

- Claude Haiku 5.5: about **$0.90 per 1,000 answers** (measured on the test set).
- AWS compute: inside Lambda's monthly free allowance at demo traffic (estimate).
- Image storage: each image is 1.75 GB compressed; with 3 images kept, about $0.53 a month at the
  Amazon Elastic Container Registry (ECR) list price of $0.10 per GB-month (estimate, not re-checked).
- A kept-warm container would cost about $20.44 a month at AWS App Runner's list price (1 vCPU,
  4 GB), but App Runner is not offered on this account type; Fargate would be about $42.50 a month
  plus a load balancer (list-price estimates, not re-checked). Lambda costs about nothing at demo
  traffic (reasoning in [ADR 0002](docs/adr/0002-api-profile-and-production-layer.md)).

## Results v1 (history)

Dev split: 48 questions used for every design choice. Test split: 102 questions, run once.
v1 used the local model and the grading below (code check, then Qwen3-VL-8B alone). In v2 the
headline grading is the majority of three judges, so the local model's v1 figure (61.8%) and its
v2 figure (64.7%) differ because the judging differs, not the model. The same code run twice
more scored 62 and 64 of 102 under the v1 grading (so the three runs are 63, 62 and 64), so read
61.8% as the centre of a 61-63% band.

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

**Where the remaining errors were.** Handing Gemma the gold evidence pages (same 5-passage
budget) scored **71.6%** on test and 75.0% on dev. That is the ceiling for this model with
perfect retrieval; the per-figure search closed about 40% of the gap from the first version
(54.9% → 61.8%, ceiling 71.6%). The v2 comparison bears this out: with the gold pages the
Claude models score 83-90% in the v2 grading, so a stronger reader was the lever left.
Tables: [reports/answers_v6.md](reports/answers_v6.md), [reports/oracle.md](reports/oracle.md).

Published reference points, same benchmark, GPT-4-Turbo, human-graded
([Islam et al. 2023](https://arxiv.org/abs/2311.11944)):

| Setup in the paper | Correct |
|---|---|
| Shared vector store | 19% |
| Single vector store (one filing) | 50% |
| Whole filing in the prompt | 79% |

**Read the comparison with care.** (1) We index the 84 filings the open set asks about; the
paper's shared store covers more filings, which is harder. (2) We grade with LLM judges, the
paper graded by hand. (3) We report 102 test questions, not all 150. (4) The paper's results are
from 2023 retrieval tooling. The fair claim: a local pipeline on one laptop GPU beats the
paper's retrieval baselines and published single-pass RAG results from 2024–25 (47–57%); it does
not reach long-context GPT-4-Turbo (79%) or 2026 agentic systems built on frontier API models
(84–93%, partly vendor-reported). With a Claude model answering, the same pipeline scores
81-91% in the all-filings setting under our grading.

### Retrieval (test, top 5, all filings, local profile)

| Setup | Page recall | Answer number in top-5 text* | Time / query |
|---|---|---|---|
| Dense | 0.657 | 0.844 | 0.05 s |
| Hybrid (dense + BM25, RRF) | 0.529 | 0.844 | 0.02 s |
| Dense + Qwen3 reranker (**used locally**) | **0.794** | 0.812 | 1.3 s |
| Hybrid + Qwen3 reranker | 0.775 | 0.812 | 1.3 s |
| Dense + bge-reranker-v2-m3 | 0.588 | 0.781 | 0.4 s |

\*For the 32 test questions whose gold answer number appears verbatim in the evidence. Gold
pages are strict: a 10-K repeats figures (capex appears in both the cash-flow statement and the
MD&A), so a correct chunk can sit on a non-gold page. Full table: [reports/retrieval.md](reports/retrieval.md).

Findings: hybrid search **hurt** without a reranker (as also reported in
[arXiv 2602.17981](https://arxiv.org/abs/2602.17981)); the Qwen3 reranker beat bge-reranker-v2-m3.
Re-running these rows in v2, the dense rows (the mode in use) reproduced exactly; the hybrid
rows, a mode no run uses, moved by up to 0.032.

### What didn't work

- **A reranker-score threshold for refusals.** Chosen on dev (0.998), it cut the first version's
  test accuracy from 54.9% to 15.7% while only lowering wrong answers from 27.5% to 4.9%: scores bunch
  near 1, so the threshold doesn't transfer. It is off by default; the model's own
  `answerable` flag plus the citation check does the refusing.
- Prompt iterations on dev are logged in [docs/dev_log.md](docs/dev_log.md).

## Limitations

- **The hosted profile has not been scored on the 102 test questions.** The test numbers above
  are for the laptop search (GPU, reranker, top 5). The AWS service searches on the CPU with no
  reranker and top 10; its own end-to-end accuracy is not measured. The only quality check of
  its search is page recall@10 of 0.812 on the 48 development questions.
- **The deploy workflow exists but has not run.** It is manual-trigger only, and no GitHub deploy
  role exists. The stack was deployed by hand with Terraform.
- **AWS account type.** It is on the Free plan with credit for 6 months.
- **AWS is slower than the laptop.** Warm answers took 8.9-17.3 s (12 demo questions), about
  1.4-2.8 times the laptop's 6.2 s median on the test set, because search runs on 1.7 virtual CPUs
  and the request crosses Sydney, Seoul (the search index) and the Claude API. A cold start takes
  46-62 s once the image is cached.
- **One judge is a Claude model judging Claude answers.** It is one of three, and the other two
  are local models, but a bias toward Claude's style cannot be ruled out.
- **Single runs for non-headline settings.** Own filing, gold pages, hidden filings and attacks
  are one run each. The all-filings run has three runs per model. The local model's runs differ
  by 1-2 answers, and with 102 questions one question is about 1 point (95% intervals are about
  ±9 points wide).
- **Hidden-instruction attacks still succeed.** An instruction hidden in a retrieved passage got
  through in 31 of 50 cases for the local model, 3 for Haiku, 23 for Sonnet and 6 for Opus. No
  defence has been built beyond the prompt telling the model that source text is data.
- About a third of the local model's test answers are wrong or refused (35.3%). In v1,
  "domain-relevant" analyst questions (judgement questions about a business) were the weakest
  type (47.1%): the gold answer takes a view the model hedges on or reaches by a different metric.
- Answers can depend on wording. In v1 the local model sometimes picked the wrong figure for a
  ratio (for example the change in a balance instead of its total) while quoting each figure
  correctly. The citations make such mistakes easy to spot.
- OCR for scanned PDFs is built in (RapidOCR) but not measured: FinanceBench filings have text.
- Seconds for the Claude models include the network path from this laptop to the API. Model
  versions change, so the numbers age.
- **Licence.** FinanceBench is CC BY-NC 4.0, so the data and per-question outputs are not in
  this repository; `make data` downloads it.

## Quickstart

Needs an NVIDIA GPU with 24 GB, Docker, and [uv](https://docs.astral.sh/uv/). The app refuses
to start with the default key `change-me`, so set a long random access key first.

```bash
export RAG_API_KEY=$(python -c "import secrets;print(secrets.token_urlsafe(24))")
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
curl -s localhost:8080/chat -H "X-API-Key: $RAG_API_KEY" -H "content-type: application/json" \
  -d '{"question": "What was Verizon'\''s total debt at the end of 2022?"}'
```

### API profile (Claude as the answering model)

The local model stays the default. Nothing leaves your machine unless you switch this on; then
your question and the retrieved passages go to the Anthropic API.

```bash
export RAG_LLM_PROVIDER=anthropic        # default: vllm (local)
export RAG_LLM_MODEL=claude-haiku-5-5    # or claude-sonnet-5-5, claude-opus-5-5
export RAG_LLM_EFFORT=medium             # thinking depth, pinned so models are comparable
export ANTHROPIC_API_KEY=...             # set in your own shell; never written to code or logs
make smoke-claude                        # one tiny call to check the key and the code path
```

Every LLM call logs tokens, seconds and cost to `logs/llm_calls_v2.jsonl`. There are no
automatic fallbacks, so each answer is attributed to the model that was asked.

### Deploy to AWS

Step-by-step runbook (Terraform, image push, secrets, smoke test, circuit-breaker test, release
workflow): [docs/deploy_aws.md](docs/deploy_aws.md).

Embed the local chat on a website with one tag (Gradio web component; the AWS service has the
Gradio UI switched off):

```html
<script type="module" src="https://gradio.s3-us-west-2.amazonaws.com/6.31.0/gradio.js"></script>
<gradio-app src="https://YOUR-HOST/ui"></gradio-app>
```

---

Author: Sisir Kausthubh. Code licence: MIT. FinanceBench is CC BY-NC 4.0 and is not included;
`make data` downloads it.
