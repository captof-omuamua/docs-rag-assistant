# FinanceBench: evaluation methods and published baselines (as of 29 Oct 2026)

Scope: the open 150-question set (PatronusAI/financebench on Hugging Face, 84 unique filings referenced). The full benchmark (10,231 Qs) is not public.

## Original paper (Islam et al., 2023, arXiv 2311.11944): accuracy and grading

### Takeaway
GPT-4-Turbo got 19% correct with one shared vector store over all filings, 50% with a per-filing store, 79% with the whole filing in context, and 85% with the gold evidence page given (oracle). Grading was done by hand into three labels: correct, incorrect, failed to answer. These are 2023 numbers.

### Cited Findings
- Table 2, n=150 per configuration, given as correct / incorrect / failed to answer — [arXiv 2311.11944](https://arxiv.org/html/2311.11944):
  - GPT-4-Turbo, Closed Book: 14 (9%) / 5 (3%) / 126 (88%). Note that 14+5+126 = 145, not 150, as printed.
  - Llama2, Shared Vector Store: 29 (19%) / 104 (70%) / 17 (11%)
  - GPT-4-Turbo, Shared Vector Store: 29 (19%) / 20 (13%) / 101 (68%)
  - Llama2, Single Vector Store: 62 (41%) / 81 (54%) / 7 (5%)
  - GPT-4-Turbo, Single Vector Store: 75 (50%) / 17 (11%) / 58 (39%)
  - Claude2, Long Context: 114 (76%) / 32 (21%) / 4 (3%)
  - GPT-4-Turbo, Long Context: 118 (79%) / 26 (17%) / 6 (4%)
  - GPT-4-Turbo, Oracle: 128 (85%) / 22 (15%) / 0 (0%)
- Oracle "reversed" (context placed after the question): 89% vs 85% correct. Long Context, context-first vs context-last: GPT-4-Turbo 78% vs 25%; Claude2 76% vs 37% — [arXiv 2311.11944](https://arxiv.org/html/2311.11944)
- Shared store setup: Chroma + LangChain + OpenAI text-embedding-ada-002, indexing all FinanceBench documents. Chunk size and k are not reported — [arXiv 2311.11944](https://arxiv.org/html/2311.11944)
- Grading: one member of the research team labelled each response as correct, incorrect, or failure to answer. Complex cases were discussed and every model's responses were spot-checked. Small deviations in units or rounding were allowed. A right number reached with reasoning that contradicts the evidence was marked incorrect — [arXiv 2311.11944](https://arxiv.org/html/2311.11944)
- The paper contradicts itself in places. Abstract and intro say 2,400 responses were reviewed, but Table 2 totals 1,200 (569 correct / 307 incorrect / 324 failed). The text says 16 configurations, but Table 2 has 8. Appendix C mentions a 298-case sample — [arXiv 2311.11944](https://arxiv.org/html/2311.11944)
- Full dataset: 10,231 questions (925 domain-relevant, 1,323 novel-generated, 7,983 metrics-generated) — [arXiv 2311.11944](https://arxiv.org/html/2311.11944)

### Inferences
- The fair comparisons for a local RAG system are "Shared Vector Store" (one index over all filings, 19%) and "Single Vector Store" (only the right filing indexed, 50%). Long Context (79%) and Oracle (85%) are rough upper bounds. Always say which scope you used.
- Calling "failed to answer" an error is harsh. Report all three rates, like the paper does.

### Gaps
- No chunk size or k for the original vector-store runs, so they cannot be reproduced exactly.
- Results for the other configurations the paper mentions (16 claimed) are not in Table 2.

## Later published results on the 150-question set

### Takeaway
Plain shared-store RAG still scores about 19–27%. Better retrieval with GPT-4o-class models gives 47–57%. Long-context and agentic systems in 2026 report 79–93%. Most post-2024 numbers come from vendors, are graded by an LLM, and have not been checked independently.

### Cited Findings
Retrieval scope matters most, so the results are grouped by it.

**Shared store (one index over every filing in the repo, 368 filings)**
- Jimeno Yepes et al. 2024 (Unstructured), arXiv 2402.05131. Only 80 filings could be recovered, so the set is **141 Qs**. Setup: GPT-4, multi-qa-mpnet-base-dot-v1, Weaviate, top-10 chunks.
  - Accuracy as no-answer % / GPT-4 judge % / manual %:
    - Base 128: 35.46 / 29.08 / 35.46
    - Base 256: 25.53 / 32.62 / 36.88
    - Base 512: 24.82 / 41.84 / 48.23
    - Keywords Chipper: 22.70 / 43.97 / 53.19
    - Summary Chipper: 17.73 / 43.97 / 51.77
    - Prefix & Table Description Chipper: 20.57 / 41.13 / 53.19
  - Retrieval "page accuracy": Base 128 72.34, Base 512 68.09, Base Aggregation 83.69, Chipper Aggregation 84.40.
  - The GPT-4 True/False judge scored far below manual grading. The authors note it "failed when a more elaborate answer is provided".
  - Source: [arXiv 2402.05131](https://arxiv.org/html/2402.05131)
- Anderson et al. 2024 (Balyasny), arXiv 2411.07142. Shared store over 368 10-K/10-Q filings, 150 Qs, human-graded. GPT-4o with question rewriting, the filename prepended to each chunk, and a concise-answer prompt scored **47%** with ada-002 embeddings and **55%** with their in-house finance-tuned BAM embeddings. Remaining errors were mostly table extraction and arithmetic — [arXiv 2411.07142](https://arxiv.org/html/2411.07142)
- Mistral Agentic Search (Mistral AI, 20 Aug 2026). 368 filings (about 53,900 pages), 150 Qs. Answers were scored by an LLM judge "calibrated against human labels", with no agreement number given.
  - GLM-5.2: one-shot RAG 26.7%, search + navigation 86%. The search-only figure is about 79.3%, derived from the stated +52.6 pp delta.
  - Mistral Medium 3.5: absolute numbers are only in a chart.
  - Mean latency went from 108 s to 71 s with navigation.
  - Source: [Mistral blog](https://www.mistral.ai/news/agentic-search)
  - A Japanese secondary article cites 93.7% (GLM-5.2) and 74% (Medium 3.5), which conflicts with the official page — [digital-gorilla](https://digital-gorilla.co.jp/ai-lab/mistral-agentic-search-financebench-86-percent/)
- A vendor-compiled table (AskThisGuy, Oct 2026) lists the following. All are secondary and unverified by me unless noted.
  - ATG, own system, shared corpus of 368 filings: 92% and 93%, graded by LLM judge plus human review. In each run, 4 verdicts were overturned by humans and 11 questions were given a fixed disambiguation sentence.
  - Dewey agentic retrieval (GitHub, 8 Apr 2026): 84% with Claude Opus 4.6, 63% with GPT-5.4.
  - FinSage, GPT-4o (Wang et al., CIKM 2025, arXiv 2504.14493): 57% on 149 Qs / 83 filings.
  - Ragie (blog, 22 Oct 2024): 27% shared store (top-k 8), 51% per-document store (top-k 32).
  - Pathway (Jul 2025): simple RAG 24%, multi-agent 42%, 56% with a human answering clarifications. Conditions are not stated.
  - Source: [AskThisGuy FinanceBench page](https://www.askthisguy.com/en/benchmarks/financebench/)

**Long context / context-length sweeps**
- Databricks Mosaic, "Long Context RAG Performance of LLMs" (arXiv 2411.03538, Nov 2024).
  - FinanceBench part: 150 Qs, 512-token chunks with 256 stride, text-embedding-3-large, FAISS.
  - Retrieval recall@k by context length (Table S5): k=1 (2k tokens) 0.097, k=5 (4k) 0.287, k=13 (8k) 0.493, k=29 (16k) 0.603, k=61 (32k) 0.764, k=125 (64k) 0.856, k=189 (96k) 0.916, k=253 (128k) 0.916.
  - Per-model FinanceBench accuracy is only in figures. The top 3-dataset average was o1-preview at 0.763.
  - Judge: GPT-4o, calibrated against humans on FinanceBench + DocsQA, with 88.1 ± 5.5% agreement and Cohen's kappa 0.64 ± 0.13.
  - Source: [arXiv 2411.03538](https://arxiv.org/html/2411.03538v1)
- Databricks follow-up blog: o1-preview/o1-mini beat GPT-4o and Gemini 1.5 at all context lengths on FinanceBench — [Databricks blog](https://www.databricks.com/blog/long-context-rag-capabilities-openai-o1-and-google-gemini)

**Per-document scope / filtered to the right filing**
- FinanceBench_RAG (GitHub, aquib8112, Feb 2026): about 76% end-to-end. It uses hybrid page-level retrieval after filtering by company and year. Of 36 failures, 24 were retrieval misses and 12 happened despite correct evidence. Grading method not stated — [GitHub](https://github.com/aquib8112/FinanceBench_RAG), [AskThisGuy](https://www.askthisguy.com/en/benchmarks/financebench/)

**Metric-only papers (no accuracy reported)**
- Metadata-driven RAG (arXiv 2510.24402). 150 Qs, o4-mini generator, Docling parsing, 1000-token chunks, hybrid search + Cohere rerank. Reports only RAGChecker metrics, judged by Gemini 2.5 Flash-Lite. Examples:
  - Naive dense: precision 35.0 / recall 52.7 / F1 32.9
  - Hybrid + Cohere rerank (contextual chunks): 43.0 / 70.3 / 44.1
  - Source: [arXiv 2510.24402](https://arxiv.org/html/2510.24402)
- AccurateRAG (arXiv 2510.02243): 42.0 accuracy vs the 19.0 baseline, as summarised by a search snippet — [arXiv 2510.02243](https://arxiv.org/pdf/2510.02243). Not opened, so the setup is not verified.
- Kobeissi & Langlais (arXiv 2602.17981, Feb 2026). On the 150 Qs, they decompose retrieval failures at document, page, and chunk level and fine-tune a page-level bi-encoder. The abstract reports significant gains in page recall. Exact numbers were not visible in what I fetched — [arXiv 2602.17981](https://arxiv.org/abs/2602.17981)

### Inferences
- For a local RAG project, the honest headline compares against the paper's 19% (shared) and 50% (per-document), and Balyasny's 47–55% (shared, GPT-4o).
- The 79–93% agentic numbers use frontier API models and many tool calls. Cite them as context, not as like-for-like competitors.
- "Full" in vendor tables means all 150 Qs over the 368-filing corpus. The HF set only references 84 filings, so indexing just those 84 makes the shared setting easier. Say so if you do it.

### Gaps
- I did not open the Dewey, Ragie, FinSage, or Pathway primary sources. Their numbers come from the AskThisGuy aggregator.
- I found no official Patronus leaderboard or 2025–26 Patronus update with new numbers on the open set.

## Retrieval metrics and pitfalls

### Takeaway
Use page-level recall@k against `evidence[].evidence_page_num`, and doc-level recall too. The field in the data is **0-indexed**, even though the paper says 1-indexed. 35/150 questions cite more than one page.

### Cited Findings
- The paper's README text says "all page numbers are 1-indexed" — [arXiv 2311.11944](https://arxiv.org/html/2311.11944)
- An independent audit (Tesseract Semantics, Jul 2026) found the opposite:
  - The page field is 0-indexed relative to the PDF. All 187 locatable pages sit at exactly +1 offset, so treating it as 1-based retrieves the wrong page.
  - All 189 cited snippets do appear on their cited page.
  - Source: [Tesseract Semantics](https://tesseractsemantics.com/research/financial-answer-verification)
- My own check of the 150 HF rows (datasets-server API, 29 Oct 2026) supports 0-indexing and shows the evidence structure — [HF dataset](https://huggingface.co/datasets/PatronusAI/financebench):
  - Minimum `evidence_page_num` is 0, and 6 evidence items have page 0.
  - 115 questions have 1 evidence item, 31 have 2, and 4 have 3.
  - 35 questions cite more than one distinct page.
  - 84 unique doc_names; doc_type: 112 10k, 15 10q, 14 Earnings, 9 8k.
- Same audit, on gold labels — [Tesseract Semantics](https://tesseractsemantics.com/research/financial-answer-verification):
  - For 15 of 51 numerically comparable cases, the dataset file's gold answer (e.g. "1.9%") differs by exactly 100x from the results files (0.019). All 15 are percentage questions.
  - 4 of 16 percentage questions have a ratio below 1 as gold.
  - 32 of 51 numeric golds don't appear verbatim in the evidence because they are derived values.
  - This is a single, non-peer-reviewed source.
- Published retrieval numbers to compare against:
  - Unstructured "page accuracy" 46–84% (141 Qs, top-10) — [arXiv 2402.05131](https://arxiv.org/html/2402.05131)
  - Databricks chunk recall@k 0.097 to 0.916 — [arXiv 2411.03538](https://arxiv.org/html/2411.03538v1)
  - A GitHub project: Document Recall@5 80.67%, Evidence Page Recall@5 40.00% (dense) — search snippet, unverified — [search result: financial_rag / FinanceBench_RAG repos](https://github.com/Jeyhunaa/financial_rag)

### Inferences
- Define page hit as: any retrieved chunk whose page set intersects the gold pages. Report both "any gold page" and "all gold pages" recall@k for the 35 multi-page questions.
- Add a ±1 page tolerance only as a separate, clearly labelled metric.
- Grade percentages so that 1.9% and 0.019 both count as a match.

### Gaps
- No standard retrieval metric is agreed across papers; each defines its own.

## Automatic answer grading (LLM-as-judge)

### Takeaway
A simple custom judge works: the question, the gold answer, the justification, and the model answer go in, and a correct / incorrect / refusal label comes out, with a stated numeric tolerance. Calibrate it on about 30–50 human-checked cases. The best published agreement figure on FinanceBench is 88.1% (kappa 0.64), from Databricks' GPT-4o judge. Naive True/False judges under-score verbose answers.

### Cited Findings
- Databricks GPT-4o judge vs humans on FinanceBench + DocsQA: 88.1 ± 5.5% agreement, Cohen's kappa 0.64 ± 0.13 — [arXiv 2411.03538](https://arxiv.org/html/2411.03538v1)
- Unstructured's GPT-4 True/False judge was 4–12 points below manual grading per configuration. Example: Keywords Chipper 43.97 judge vs 53.19 manual. It fails on elaborate answers — [arXiv 2402.05131](https://arxiv.org/html/2402.05131)
- The original human rubric allowed small unit and rounding deviations and penalised correct numbers reached with contradicting logic — [arXiv 2311.11944](https://arxiv.org/html/2311.11944)
- Dewey's harness combines a numeric match with an LLM judge. ATG uses an LLM judge plus human review, and 4 verdicts per run were overturned — [AskThisGuy](https://www.askthisguy.com/en/benchmarks/financebench/)
- Mistral says its judge was "calibrated against human labels" but gives no metric — [Mistral blog](https://www.mistral.ai/news/agentic-search)
- An agentic plan caching paper's judge prompt follows the FinanceBench authors' numeric-deviation rules. The thresholds were not visible to me — [arXiv 2506.14852](https://arxiv.org/pdf/2506.14852)
- Some papers report RAGChecker claim-level metrics instead of accuracy (precision / recall / faithfulness / hallucination). These cannot be compared with the accuracy numbers above — [arXiv 2510.24402](https://arxiv.org/html/2510.24402)

### Inferences
- A cheap, sound method:
  1. Normalise numbers in code (strip $ , %; handle millions/billions; accept 1.9% == 0.019). Apply a relative tolerance such as ±1% for derived values.
  2. Call an LLM judge only when the deterministic check fails, or for text answers.
  3. Use 3 labels, matching the paper.
  4. Hand-check a sample and report agreement and kappa.
  5. A local judge model keeps API spend at zero. A frontier judge on 150 Qs costs very little.
- RAGAS / DeepEval faithfulness and context metrics are optional diagnostics. Headline accuracy should come from the correctness judge, since every comparable baseline reports accuracy.

### Gaps
- I found no published study of RAGAS or DeepEval agreement with humans on FinanceBench specifically.
- Exact numeric tolerances used by the vendors are not published.

## Evaluating refusals (unanswerable questions)

### Takeaway
No published FinanceBench result uses a standard unanswerable split. The paper only reports a "failed to answer" rate. Build your own by removing the gold filing(s) from the index.

### Cited Findings
- The paper reports refusal ("failed to answer") rates per configuration, e.g. GPT-4-Turbo shared store 68%, Oracle 0%. GPT-4-Turbo refused much more often than Llama2, which answered wrongly more often (shared store: 13% vs 70% incorrect) — [arXiv 2311.11944](https://arxiv.org/html/2311.11944)

### Inferences
- How to build the unanswerable set, with no hand-labelling:
  - For each question, rebuild the index without its doc_name(s), or filter them out at query time. The correct behaviour then becomes refusal.
  - Alternatively, swap the company or year in the question to one not in the corpus.
- Metrics:
  - Refusal precision = correct refusals / all refusals.
  - Refusal recall = refusals on unanswerable / number unanswerable.
  - Report the answerable-set accuracy alongside these, so the system cannot game the score by refusing everything.
- A caveat: other filings from the same company (e.g. the prior-year 10-K in the 368-filing corpus) may still contain the answer. Hold out all filings for that company and period, or check the judge's "found elsewhere" cases.

### Gaps
- I found no paper reporting refusal precision/recall on FinanceBench with a held-out-document protocol.

## Per-question metadata and breakdowns

### Takeaway
The 150 Qs are split exactly 50/50/50 across question_type. question_reasoning is filled only for metrics-generated and domain-relevant questions. Few papers publish per-type breakdowns on the open set.

### Cited Findings
- My count of the HF rows (29 Oct 2026) — [HF dataset](https://huggingface.co/datasets/PatronusAI/financebench):
  - question_type: metrics-generated 50, domain-relevant 50, novel-generated 50.
  - question_reasoning is None for all 50 novel-generated questions. The other 100 have these values:
    - Numerical reasoning: 43
    - Information extraction: 31
    - Numerical reasoning OR Logical reasoning: 6
    - Logical reasoning (based on numerical reasoning): 5
    - Logical reasoning (based on numerical reasoning) OR Logical reasoning: 5
    - Logical reasoning (based on numerical reasoning) OR Numerical reasoning OR Logical reasoning: 4
    - Numerical reasoning OR information extraction: 4
    - Information extraction OR Logical reasoning: 1
    - "Information extraction OR Logical reasoning OR" (trailing "OR" in the data): 1
- Fields: financebench_id, company, doc_name, question_type, question_reasoning, domain_question_num, question, answer, justification, dataset_subset_label, evidence (list of evidence_text, doc_name, evidence_page_num, evidence_text_full_page), gics_sector, doc_type, doc_period, doc_link. Licence on the HF card: cc-by-nc-4.0 — [HF dataset](https://huggingface.co/datasets/PatronusAI/financebench)
- Licence conflict: the Tesseract audit says the upstream GitHub release has no licence file — [Tesseract Semantics](https://tesseractsemantics.com/research/financial-answer-verification)
- Balyasny note that most questions are table-based and that errors cluster on table extraction and derived-metric arithmetic — [arXiv 2411.07142](https://arxiv.org/html/2411.07142)

### Inferences
- Break results down in three ways:
  - by question_type (n=50 each);
  - by a collapsed reasoning label: extraction / numerical / logical, mapping "A OR B" values to their first label or to "mixed";
  - by single- vs multi-page evidence.
- With n=50 per bucket, one question is 2 points, and a 95% CI on about 50% accuracy is roughly ±14 points. Avoid claiming small differences.

### Gaps
- I found no published per-question_type accuracy table on the open 150 set from the original paper or later work.
