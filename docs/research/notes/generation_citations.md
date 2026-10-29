# Local LLM generation, citations and refusal for FinanceBench RAG (as of Oct 2026)

Hardware context: RTX 5090 **laptop** GPU = 24 GB (the desktop 5090 is 32 GB; many web sources assume 32 GB — see [willitrunai](https://willitrunai.com/de/can-run/qwen-3.5-27b-on-rtx-5090-32gb)). Budget ~16–18 GB for the generator leaves ~6 GB for embedder + reranker.

## 1. Which model is best for grounded financial QA with numeric reasoning?

### Takeaway
Gemma 4 26B-A4B-it (AWQ 4-bit, already cached) is the best default: lowest hallucination rate of the cached candidates on Vectara's leaderboard (5.2% vs 12.1% for Qwen3.5-27B), Apache-2.0, 256K context, and only 3.8B active params so it is fast. Qwen3.5-27B is stronger on reasoning/instruction-following benchmarks (IFEval 95.0, MMLU-Pro 86.1) but hallucinates more in summarisation and is a dense 27B model (slower, tighter VRAM fit). Recommend running both on a FinanceBench validation split and choosing by measured accuracy; Qwen3.5-4B is the cheap baseline.

### Cited Findings
- Vectara Hallucination Leaderboard (HHEM, new 7,700-article dataset), last updated 22 Oct 2026: gemma-4-26b-a4b-it 5.2% hallucination / 99.8% answer rate; gemma-4-31b-it 7.4%; qwen3.5-27b 12.1%; qwen3.5-35b-a3b 10.5%; qwen3-8b 4.8%; qwen3-4b 5.7%; qwen3-32b 5.9%; gpt-oss-120b 14.2%; Llama-3.3-70B 4.1%; Phi-4 3.7% (answer rate only 80.7%). Top overall: antgroup/finix_s1_32b 1.8%. Qwen3.5-4B is not listed. — [Vectara leaderboard GitHub](https://github.com/vectara/hallucination-leaderboard/)
- New dataset is harder; scores are not comparable to the archived original leaderboard. — [Vectara blog](https://vectara.com/blog/introducing-the-next-generation-of-vectaras-hallucination-leaderboard)
- Note: newer Qwen3.5 generation hallucinates more than Qwen3 on this board (Qwen3-8B 4.8% vs Qwen3.5-27B 12.1%). — [Vectara leaderboard GitHub](https://github.com/vectara/hallucination-leaderboard/)
- Gemma 4 26B-A4B-it: MoE, 25.2B total / 3.8B active (8 of 128 experts + 1 shared), 30 layers, 1024-token sliding window, 256K context, Apache 2.0; "almost as fast as a 4B-parameter model". Benchmarks: MMLU-Pro 82.6, GPQA Diamond 82.3, LiveCodeBench v6 77.1, MRCR v2 8-needle 128k 44.1 (31B dense: 66.4). No IFEval or FACTS numbers on the card. Thinking toggled by `<|think|>` token in system prompt / `enable_thinking`. Recommended sampling temp 1.0, top_p 0.95, top_k 64. — [Gemma 4 26B-A4B-it model card](https://huggingface.co/google/gemma-4-26B-A4B-it)
- Qwen3.5-27B: dense 27B hybrid (Gated DeltaNet + Gated Attention, only 4 KV heads in attention layers → small KV cache), MTP head, 262K native context (1M with YaRN), Apache-2.0. Thinking on by default; disable with `extra_body={"chat_template_kwargs": {"enable_thinking": False}}`; `/think` `/nothink` soft switches not supported. Benchmarks: IFEval 95.0, IFBench 76.5, LongBench v2 60.6, AA-LCR 66.1, MMLU-Pro 86.1, GPQA Diamond 85.5. vLLM serve uses `--reasoning-parser qwen3`. — [Qwen3.5-27B model card](https://huggingface.co/Qwen/Qwen3.5-27B)
- FACTS Grounding (Google DeepMind/Kaggle) v2 leaderboard exists; a secondary digest (Mar 2026) reports GPT-5.2 leading at 76.17%. No open-model scores found. — [FACTS paper arXiv 2512.10791](https://arxiv.org/html/2512.10791v1); [benchmark digest (secondary)](https://buttondown.com/theaggregate/archive/ai-benchmark-digest-2026-03-25/)
- FinanceBench original (2023): GPT-4-Turbo ~19% with shared vector store, ~50% with single-doc store, ~85% with gold passages — retrieval matters a lot but even gold context is not enough. (Older info, 2023.) — [Patronus FinanceBench docs](https://docs.patronus.ai/docs/financebench-1); [Beancount summary (secondary)](https://beancount.io/bean-labs/research-logs/2026/05/12/financebench-open-book-financial-qa-benchmark)
- Fin-RATE (SEC-filings benchmark, KDD '26): gold-context accuracy on detail-and-reasoning QA — GPT-OSS-20B 43.52, Qwen3-235B 39.92, Llama-3.3-70B 34.92, Qwen3-30B-A3B-2507 31.68, Qwen3-14B 26.40, Qwen3-8B 12.80; under retrieval, end-to-end accuracy stays below 27% across tasks. Not FinanceBench, no Gemma. — [Fin-RATE arXiv 2602.07294](https://arxiv.org/html/2602.07294)
- Vendor claim: Mafin2.5 (vectorless, reasoning-based retrieval) reports 98.7% on FinanceBench; self-reported. — [VectifyAI repo listing](https://awesome.ecosyste.ms/projects/github.com%2Fvectifyai%2Fmafin2.5-financebench)
- Throughput: Reddit reports of Qwen3.5-27B on desktop 5090 (32 GB, NVFP4, MTP) ~80–100 tok/s; unverified and not GPTQ/24 GB. vLLM has an official Qwen3.5-27B recipe (FP8, MTP speculative decoding). — [vLLM recipe](https://recipes.vllm.ai/Qwen/Qwen3.5-27B); [Reddit snapshot (anecdotal)](https://reddit.sentinel-team.org/posts/1rq8l0x/snapshots/2026-03-11T01%3A24%3A08.768643Z)

### Inferences
- Gemma 4 26B-A4B AWQ weights should be roughly 14–16 GB; with ~3.8B active params decode should be several times faster than a dense 27B at the same quant. Qwen3.5-27B GPTQ-Int4 is likely ~16–18 GB of weights, which leaves little room for embedder + reranker + KV cache on 24 GB; its hybrid linear-attention design helps keep KV cache small. Both need measuring (`--gpu-memory-utilization` ~0.70, `--max-model-len` 32K is plenty for top-k chunks).
- For FinanceBench the bottleneck is usually retrieval and table arithmetic, not model knowledge, so a well-grounded fast model plus a good reranker likely beats a slower "smarter" model.
- A simple, defensible plan: Gemma 4 26B-A4B (main), Qwen3.5-27B (comparison), Qwen3.5-4B (small baseline); report accuracy, refusal rate and latency for each.

### Gaps
- No published FinanceBench scores found for Gemma 4, Qwen3.5 or any 2026 open model.
- No FACTS Grounding scores found for open-weight models.
- No measured vLLM throughput for Gemma 4 26B-A4B AWQ or Qwen3.5-27B GPTQ-Int4 on a 24 GB laptop 5090 — must benchmark locally.
- Qwen3.5-4B is not on the Vectara board; Qwen3-4B (5.7%) is the closest proxy.

## 2. Citation method: inline [n], structured JSON with quotes, post-hoc verification

### Takeaway
Most reliable *and* simple: ask for structured JSON via vLLM structured outputs — `{answer, citations: [{chunk_id, quote}], answerable}` — then verify in Python that each quote appears (normalised/fuzzy) in the cited chunk and that numbers in the answer appear in the quoted text. Drop or flag unverified citations. Inline [n] markers are fine for display but should be produced from the verified JSON, not trusted directly.

### Cited Findings
- ALCE benchmark (Gao et al., 2023): evaluates fluency, correctness and citation quality with automatic metrics that correlate with human judgement; "even the best models lack complete citation support 50% of the time" on ELI5. (Older, 2023.) — [ALCE arXiv 2305.14627](https://arxiv.org/abs/2305.14627)
- vLLM structured outputs (current docs): `guided_json` was **removed in v0.12.0**; use `extra_body={"structured_outputs": {"json": Model.model_json_schema()}}` or OpenAI-style `response_format={"type": "json_schema", ...}`. Backends `auto` (default), `xgrammar`, `guidance`; `lm-format-enforcer` deprecated from v0.33. With a reasoning parser, reasoning goes to `message.reasoning` and constrained JSON to `message.content`; some models need `--structured-outputs-config.enable_in_reasoning=True`. — [vLLM structured outputs docs](https://docs.vllm.ai/en/latest/features/structured_outputs.html)
- Older vLLM docs/blogs show `guided_json` (v0.6–0.8) — do not copy those examples. — [vLLM v0.8.5 docs (old)](https://docs.vllm.ai/en/v0.8.5/features/structured_outputs.html)
- GRACE (2026) targets two failure modes: correct answers without grounding evidence, and hallucinated answers when evidence is missing — i.e. answer correctness and citation correctness must be checked separately. — [GRACE arXiv 2601.04525](https://www.alphaxiv.org/abs/2601.04525.md)

### Inferences
- Quote-span verification is a cheap, deterministic check (string match, no NLI model) and is easy to explain in interviews; ALCE-style NLI citation recall/precision could be added later as an eval metric only.
- For FinanceBench, also require the cited quote to contain the numbers used; for computed answers (ratios, growth) check inputs, not the result.
- Keep the schema small (few fields) — constrained decoding with large schemas can hurt quality; let the model think (if enabled) before the JSON.

### Gaps
- Could not extract ALCE's per-method numbers (vanilla vs post-hoc citation) — PDF not parsed; check paper tables directly.
- No head-to-head study found comparing inline-[n] vs JSON-with-quotes citation accuracy for open models.

## 3. Refusal / abstention

### Takeaway
Use both signals: (a) a reranker-score threshold as a cheap first gate (if the top reranker score is below t, refuse without calling the LLM), and (b) the LLM's own `answerable: false` / "insufficient context" judgement in the JSON. Calibrate t on a validation split that includes unanswerable questions (made by removing gold evidence pages from retrieval), choosing t to maximise a target such as accuracy-on-answered at a fixed coverage. Report coverage and selective accuracy.

### Cited Findings
- "Sufficient Context" (Joren et al., Google, ICLR 2025): an LLM autorater classifies whether context is sufficient with ≥93% accuracy (best: prompted Gemini 1.5 Pro, no fine-tuning). RAG improves overall accuracy but *reduces* the model's ability to abstain. Combining the sufficiency signal with self-rated confidence for selective generation improves the coverage/selective-accuracy trade-off. — [Google Research blog](https://research.google/blog/deeper-insights-into-retrieval-augmented-generation-the-role-of-sufficient-context/); [arXiv 2411.06037](https://arxiv.org/pdf/2411.06037.pdf)
- "Do RALMs know when they don't know?" (AAAI): models over-refuse — when all retrieved docs are irrelevant they refuse questions they could answer; in-context fine-tuning reduces over-refusal; better refusal does not automatically mean better calibration. — [arXiv 2509.01476](https://arxiv.org/html/2509.01476v3)
- UAEval4RAG (Salesforce): builds unanswerable queries tailored to a knowledge base; vector retrieval without a reranker scores well on answerable TriviaQA but struggles on unanswerable queries. — [arXiv 2412.12300](https://arxiv.org/html/2412.12300v3)
- RefusalBench (CMU/Amazon): creates unanswerable items by perturbing answerable ones (176 strategies, 6 categories incl. ambiguity, contradiction). — [arXiv 2510.10390](https://www.arxiv.org/pdf/2510.10390)
- Agentic logical retrieval paper removes gold passages to create answer-unavailable cases: refusal 0.767→0.828, hallucination 0.128→0.083 vs hybrid baseline. — [arXiv 2605.27123](https://arxiv.org/pdf/2605.27123)
- Vectara "answer rate" shows models differ in how often they decline (e.g. Phi-4 80.7% vs most ~99%). — [Vectara leaderboard](https://github.com/vectara/hallucination-leaderboard/)

### Inferences
- FinanceBench questions are all answerable; to test refusal, create an unanswerable split by (a) removing the gold evidence page from the index, or (b) asking about a company/year not in the corpus. This avoids hand-labelling (fits user's rule).
- Reranker gate alone misses "relevant-looking but missing the number" cases; LLM self-judgement alone tends to under-abstain in RAG (Sufficient Context finding). Both together, calibrated, is the defensible choice.

### Gaps
- No published reranker-threshold calibration results specifically for FinanceBench or SEC filings.

## 4. Thinking mode on vs off for numeric questions

### Takeaway
Evidence is thin and mixed; treat it as an experiment. Default to thinking **off** for speed, and run an ablation with thinking on for the numeric subset (FinanceBench has question types needing calculation). Report accuracy, output tokens and latency for both.

### Cited Findings
- Vals.ai Finance Agent Benchmark, Gemini 2.5 Flash: thinking 74.7% acc / 25.71 s vs non-thinking 74.5% / ~10.21 s — ~2.5× latency for negligible gain (agent benchmark, closed model). — [Vals.ai thinking](https://www.vals.ai/models/google_gemini-2.5-flash-preview-04-17-thinking); [Vals.ai non-thinking](https://www.vals.ai/models/google_gemini-2.5-flash-preview-04-17)
- "Reasoning models can be effective without thinking" (2025 preprint): with token budgets controlled, NoThinking gives better accuracy–cost trade-offs than default Thinking (not finance-specific). — [arXiv 2504.09858](https://arxiv.org/pdf/2504.09858.pdf)
- Fino1 evaluates reasoning-enhanced LLMs on FinQA and other financial reasoning sets (transfer of reasoning to finance). — [Fino1 arXiv 2502.08127](https://arxiv.org/html/2502.08127v2)
- Qwen3.5-27B thinking is on by default; recommended sampling differs by mode (thinking: temp 1.0/top_p 0.95; non-thinking: temp 0.7/top_p 0.8, presence_penalty 1.5). — [Qwen3.5-27B card](https://huggingface.co/Qwen/Qwen3.5-27B)
- Practitioner note: thinking tokens are billed as output tokens, often 3–10× cost per call (anecdotal). — [tianpan.co blog](https://tianpan.co/blog/2026/04/27/reasoning-effort-budgeting-thinking-token-line-item)

### Inferences
- Locally the "cost" is latency and VRAM/KV cache, not money; thinking traces of 1–3K tokens per question will dominate latency on 150 FinanceBench questions.
- A middle option: non-thinking + prompt "show the calculation in a `calculation` field" inside the JSON schema; or compute arithmetic in Python from extracted numbers.

### Gaps
- No FinQA/FinanceBench thinking-vs-non-thinking numbers found for Gemma 4 or Qwen3.5.

## 5. Provider-switching wrapper (OpenAI / Anthropic / local vLLM)

### Takeaway
Simplest clean pattern: a ~50-line own wrapper. Use the `openai` SDK with `base_url` for both OpenAI and local vLLM (same API), plus the `anthropic` SDK for Claude; one `generate(provider, model, messages, schema)` function that returns text + input/output tokens + latency and appends a JSONL log line with cost from a small price dict (vLLM cost = 0). LiteLLM is the alternative if many providers are needed, but adds a large dependency and abstraction to explain.

### Cited Findings
- vLLM serves an OpenAI-compatible endpoint; structured outputs work via the openai SDK with `extra_body` or `response_format`. — [vLLM structured outputs docs](https://docs.vllm.ai/en/latest/features/structured_outputs.html)
- LiteLLM: one OpenAI-format API over 100+ providers including vLLM; has `completion_cost` and proxy-side logging/cost tracking; self-hosted model cost needs a user-configured price. — [LiteLLM PyPI](https://pypi.org/project/litellm); [Opcito blog (secondary)](https://www.opcito.com/blogs/litellm-unified-llm-gateway)
- Raw OpenAI SDK alone gives no cross-provider cost tracking or fallback; that is the main reason to add LiteLLM. — [Neurl Creators substack (secondary)](https://neurlcreators.substack.com/p/litellm-llm-api-gateway)

### Inferences
- Own wrapper is more interview-explainable and avoids dependency churn; token counts come from `response.usage` (OpenAI/vLLM: `prompt_tokens`/`completion_tokens`; Anthropic: `input_tokens`/`output_tokens`).
- API keys read from env vars only (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`); never logged.

### Gaps
- Did not verify current LiteLLM version behaviour for vLLM reasoning fields / structured outputs passthrough.
- Anthropic has a native Citations feature for documents; not researched here (check Anthropic docs if Claude is used as a comparison generator).

## 6. Prompt injection from documents and minimal mitigation

### Takeaway
Risk is low for SEC 10-Ks (trusted public filings) but the minimal sensible mitigation is cheap: wrap each chunk in clear delimiters with its id (e.g. `<doc id="c12">…</doc>`), state in the system prompt that document text is data and never instructions, give the model no tools/actions, and enforce JSON output + citation verification. Spotlighting "datamarking" is the stronger next step if needed.

### Cited Findings
- Spotlighting (Hines et al., Microsoft, 2024): prompt techniques to mark input provenance; reduced indirect-injection attack success from >50% to <2% on GPT-family models with minimal task impact. Variants: delimiting (simplest; bypassable if delimiters known), datamarking (interleave a marker token in the document text — better than delimiting), encoding (e.g. base64). — [arXiv 2403.14720](https://arxiv.org/pdf/2403.14720); [Azure Prompt Shields blog](https://gxcuf89792.i.lithium.com/t5/ai-azure-ai-services-blog/azure-ai-announces-prompt-shields-for-jailbreak-and-indirect/ba-p/4099140)
- Independent evaluation (LLMail-Inject, SaTML 2025, as cited by a third-party library): spotlighting raises the bar against static attacks but not against determined adaptive adversaries. — [spotlighting-datamarking repo (secondary)](https://github.com/realArcherL/spotlighting-datamarking)

### Inferences
- Since the RAG system takes no actions (read-only answers), the worst case is a wrong/misleading answer; schema-constrained output plus quote verification already limits damage. Good to mention in README as a known limitation, not over-engineer.

### Gaps
- No results found on spotlighting effectiveness with Gemma 4 or Qwen3.5 specifically (paper used GPT-family models, 2024).
