# ADR-0001: Local RAG architecture for docs-rag-assistant

**Status:** Proposed
**Date:** 2026-10-29
**Deciders:** Sisir Kausthubh

## Context

We need a "chat with your documents" service that answers with citations, refuses when the
answer is not in the documents, and runs end to end on one laptop (RTX 5090 24 GB, 64 GB RAM).
It must be measured on a public benchmark with verified labels, not hand-written questions.

Constraints: Python only, open licences, no system packages that need sudo, no API spend
for the main results, done by Monday 2026-11-02.

Benchmark: **FinanceBench** open set (150 questions, 84 SEC filings, CC BY-NC 4.0).
Each question has a gold answer and gold evidence page(s). Published GPT-4-Turbo results
(Islam et al. 2023, human-graded):

| Setup | Correct |
|---|---|
| Shared vector store (all filings in one index) | 19% |
| Single vector store (only the right filing) | 50% |
| Long context (whole filing in the prompt) | 79% |
| Oracle (gold page given) | 85% |

Other points of comparison: element-based chunking with GPT-4, 53% on 141 Qs (Jimeno Yepes et
al. 2024); dense BGE-M3 page recall@5 = 0.34 on all 150 Qs (arXiv 2602.17981).

Known data issues we must handle in code: evidence pages are 0-based; 35 Qs cite more than one
page; some percentage answers are stored as ratios (1.9% vs 0.019).

## Decision

One pipeline, each stage swappable so we can run ablations:

```
PDF ─► Docling (OCR off; RapidOCR only for pages with no text layer)
    ─► chunks: ~512 tokens, heading-aware, tables kept whole, page range in metadata
    ─► Qdrant: dense (Qwen3-Embedding-0.6B) + BM25 sparse, payload = company / year / doc / pages
    ─► retrieve top 50 (dense, or hybrid with RRF)  [optional filter: company + fiscal year]
    ─► rerank to top 5 (Qwen3-Reranker-0.6B; bge-reranker-v2-m3 as comparison)
    ─► refusal gate 1: top rerank score < threshold → "not in the documents"
    ─► LLM (Gemma 4 26B-A4B AWQ on vLLM) returns JSON {answer, answerable, citations:[{chunk_id, quote}]}
    ─► refusal gate 2: answerable=false, or no quote found verbatim in its chunk → refuse
    ─► answer with [n] citations → document + page
```

| Part | Choice | Why |
|---|---|---|
| Parser | Docling (MIT) | pip install, table structure, page numbers; MinerU/Marker have licence caps, PyMuPDF is AGPL |
| OCR | RapidOCR (onnxruntime) | pip only; tesseract needs sudo |
| Chunking | Docling HybridChunker, ~512 tokens | element-based beat fixed-size on FinanceBench (53% vs 35–48%) |
| Vector store | Qdrant in Docker | dense + BM25 + RRF fusion in one query; Apache 2.0 |
| Embedder | Qwen3-Embedding-0.6B | strong MTEB retrieval at ~1.5 GB VRAM; Apache 2.0 |
| Reranker | Qwen3-Reranker-0.6B vs bge-reranker-v2-m3 | sources disagree on which is better → we measure |
| LLM | Gemma 4 26B-A4B AWQ (already cached) | lowest hallucination of the cached models (Vectara 5.2%), only ~4B active params → fast |
| LLM switch | ~50-line wrapper: `openai` SDK (OpenAI + vLLM via `base_url`), `anthropic` SDK | easy to explain; logs tokens, latency, cost per call to JSONL |
| Serving | vLLM for the LLM only; embedder + reranker in-process (sentence-transformers) | one GPU process to tune instead of three |
| API | FastAPI: `/ingest`, `/chat` (streaming), `/documents`, `/health`, API-key header | what clients expect |
| UI | Gradio chat + admin upload page; embed with one `<gradio-app>` tag | Python only |

## Options Considered

### 1. Retrieval scope

**A. Shared store only** (search all 84 filings for every question). Honest "hard mode", matches
the paper's 19% row. Most questions name the company and year, yet pure semantic search often
pulls the wrong filing.

**B. Shared store + single-filing scope (chosen, report both).** The search can be filtered to
one filing, as when a user picks the document to chat with. In the eval the filing is the
question's own one, which is exactly the paper's "single vector store" setting (50%). We report A
and B side by side, so the gain is visible and nothing is hidden. Automatic routing (detecting
company and year from the question) is left as a follow-up.

### 2. Hybrid vs dense retrieval

| | Dense only | Hybrid (BM25 + dense, RRF) |
|---|---|---|
| Complexity | Low | Low (Qdrant does fusion server-side) |
| FinanceBench evidence | doc recall@5 0.88, page recall 0.34 | 0.61 / 0.23 without a reranker (worse) |
| Exact terms (tickers, line items) | Weaker | Stronger |

**Decision:** treat it as an ablation, not an assumption. Hybrid widens the top-50 pool; the
reranker picks the top 5. We report four setups: dense, hybrid, dense + rerank, hybrid + rerank.

### 3. Parser

| | Docling | Marker 2 | MinerU 4 | pymupdf4llm |
|---|---|---|---|---|
| Licence | MIT | weights: OpenRAIL-M with revenue cap | Apache + conditions | AGPL |
| Install | pip | vLLM in Docker on NVIDIA | uv, GPU | pip |
| Speed (published) | 0.49 s/page on L4 | faster | 0.21 s/page | fastest |
| Quality (olmOCR-bench) | 50.3 | 76.0 | 72.7 | — |

**Decision:** Docling for clean licensing and simple install. pymupdf4llm stays an optional
local baseline only (not a dependency).

### 4. Refusal

Reranker-score threshold alone misses cases where the passage looks related but lacks the
number; the LLM's flag alone over-answers when given context (Google "Sufficient Context", ICLR
2025). **Decision:** use both gates; tune the threshold on a dev split.

## Trade-off Analysis

- **Accuracy vs demo-ability:** long context (79%) beats RAG, but a 10-K is ~100k+ tokens, which
  is slow and costly per question. RAG with routing is the product clients buy; long context is
  reported as a reference only if time allows.
- **Local vs API LLM:** local means zero cost and a free demo, but likely below GPT-4-class
  accuracy on numeric questions. We run a small API comparison at the end, with spend logged.
- **Benchmark honesty:** routing uses company and year names that FinanceBench questions
  conveniently include. We say so, and keep the shared-store result as the headline "hard" number.

## Evaluation plan (`make eval`)

- **Split:** 48 dev questions (tune threshold, prompts) and 102 test questions (report once).
  Stratified by `question_type` (16 per type in dev); ids in `eval/splits.json`.
- **Extra retrieval metric:** gold pages are strict, because a 10-K repeats figures (capex sits in
  both the cash-flow statement and the MD&A). "Answer in text" checks whether the gold answer
  number appears in the top-5 text, for the 44 questions where it appears verbatim in the evidence.
- **Retrieval:** page recall@5 in two forms, "any gold page" and "all gold pages" (35 Qs cite
  several pages), with 0-based pages fixed; doc recall@5; MRR; for the four setups × two scopes.
- **Corpus caveat:** we index only the 84 filings the open set uses (the full corpus is 368), which
  is easier than the paper's setting. The README says so. The data is CC BY-NC, so `data/` stays
  out of git; a script downloads it.
- **Answers:** deterministic numeric check first (normalise units, %, tolerance 1%); LLM judge
  (Qwen3.5-27B, different from the generator) only when that fails, labels = correct / incorrect /
  refused, as in the paper. Judge reliability: agreement between two judges + the published
  88% judge–human agreement (Databricks); no hand-labelling.
- **Refusals:** re-ask every test question with *all* filings of that company filtered out
  (a later 10-K repeats earlier years' numbers). Correct behaviour = refuse. Report refusal
  recall, and wrong-refusal rate on the normal run.
- **Cost and speed:** p50 / p95 latency, tokens, cost per 1,000 questions (₹0 local; API priced).
- Note: with 100 test questions, ±1 question = 1 point; differences under ~5 points are noise.

## Consequences

- Easier: every stage has a baseline and a number, so the README table writes itself.
- Easier: Projects 2 and 3 reuse the LLM wrapper, FastAPI, Docker and eval harness.
- Harder: scanned-PDF OCR is built but not measured (FinanceBench PDFs have a text layer).
- Revisit: a bigger embedder (Qwen3-Embedding-4B) or agentic search if routed accuracy stalls.

## Build steps

| # | Step | Done when | Est. |
|---|---|---|---|
| 0 | Repo skeleton: uv, `src/`, ruff, pytest, Makefile, CI, compose with Qdrant | `make test` and CI green | 0.5 h |
| 1 | Data: download 84 PDFs + questions, fix 0-based pages, normalise % answers, dev/test split | `data/` + split files; tests on the fixes | 0.5 h |
| 2 | Parse all PDFs with Docling, cache JSON per filing (background, logged) | 84 cached files, s/page logged | 0.5 h work + ~2 h GPU |
| 3 | Chunk + index into Qdrant (dense + BM25, metadata) | chunk count, index built | 1 h |
| 4 | Retrieval eval: 4 setups × 2 scopes | first results table | 1 h |
| 5 | Generation: LLM wrapper, vLLM Gemma 4, JSON citations, quote check, refusal gates | one question answered with valid citations | 1.5 h |
| 6 | Answer + refusal eval on dev, tune threshold, then test once | full results table | 1 h + GPU |
| 7 | FastAPI + Gradio chat/admin + embed tag; `docker compose up` from clean clone | demo works locally | 1.5 h |
| 8 | README (results, diagram, GIF), optional small API comparison | README done | 1 h |

Total ≈ 9 h of build plus ~3–4 h of unattended GPU runs.

## Outcome (2026-10-29)

Built as decided, with these changes found during the build (details in `docs/dev_log.md`):

- **LLM output schema:** `{facts: [{source, quote}], calculation, answer, answerable}`, facts
  first. Deciding `answerable` first made the model refuse ratio questions.
- **Gate 1 (reranker threshold) is off.** Tuned on dev it did not transfer to test (reranker
  scores bunch near 1). Gate 2 alone refuses 98% of questions whose company was hidden.
- **Judge:** Qwen3.5-27B GPTQ does not load on 24 GB; Qwen3-VL-8B judges, Qwen3.5-4B is the
  second judge (91.2% agreement, kappa 0.82).
- **vLLM:** 80% of the GPU, 5,632-token context, `disable_any_whitespace` for JSON output.
- **Docker:** Compose runs Qdrant only; this machine's Docker has no NVIDIA runtime.
- **Retrieval loop added after a gold-page diagnostic:** the LLM plans one search per needed
  figure, plus one retry for a figure still missing (dev 45.8% → 58.3%).
- **Result:** 61.8% correct on 102 test questions with all 84 filings in one index, 66.7% with
  the question's filing selected (first version: 54.9%). README has the tables and caveats.
