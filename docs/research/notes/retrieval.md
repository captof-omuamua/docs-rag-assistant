# Retrieval stack for a local hybrid-search RAG over ~84 SEC 10-Ks (one RTX 5090 24 GB, shared with a ~26B 4-bit vLLM LLM), as of late Oct 2026

Note on sources: many 2026 comparison pages are third-party blogs; primary sources (model cards, official docs, arXiv) are preferred and flagged. Model-card scores are self-reported by vendors.

## Vector store: which one gives native hybrid (sparse+dense, server-side fusion), simple Docker, good Python client, open licence?

### Takeaway
Qdrant (Apache 2.0) is the best fit: its Query API runs dense + sparse prefetches and fuses them server-side with RRF or DBSF in one request, and BM25 sparse vectors come from FastEmbed via `qdrant-client[fastembed]`. LanceDB (Apache 2.0, embedded, no server) is the simplest alternative with built-in full-text + RRF. ParadeDB is AGPL-3.0, which is open but more restrictive.

### Cited Findings
- Qdrant hybrid = one prefetch for dense + one for sparse, fused by a `FusionQuery` (RRF) in a single request — [Qdrant docs: Hybrid Search](https://qdrant.tech/documentation/search-tuning/hybrid-search/); [Qdrant course Day 3](https://qdrant.tech/course/essentials/day-3/hybrid-search-demo/)
- Qdrant supports two fusion modes: RRF (rank-based; ignores score magnitude) and DBSF (normalises each list's score distribution; sensitive to outlier scores). RRF `k` parameter since v1.16.0, RRF weights in v1.17+; DBSF has no parameters — [Qdrant: Hybrid Queries](https://qdrant.tech/documentation/search/hybrid-queries/index.md); [Qdrant: How to Tune Hybrid Search](https://qdrant.tech/documentation/search-tuning/how-to-tune-hybrid-search/)
- Qdrant docs recommend testing both RRF and DBSF on a labelled query set rather than assuming one wins — [Qdrant: How to Tune Hybrid Search](https://qdrant.tech/documentation/search-tuning/how-to-tune-hybrid-search/)
- BM25 sparse vectors are produced client-side by FastEmbed (installed via `qdrant-client[fastembed]`); example uses sparse prefetch `using="bm25"`, limit 100, then RRF — [Qdrant course Day 3](https://qdrant.tech/course/essentials/day-3/hybrid-search-demo/)
- Qdrant supports dense+sparse hybrid with BM25 and SPLADE++, multivector storage (ColBERT-style), quantization — [aquila-network comparison (3rd party)](https://aquila-network.pages.dev/compare/best-self-hosted-vector-databases)
- Licences: Qdrant Apache 2.0, Milvus Apache 2.0, LanceDB Apache 2.0, Weaviate BSD-3-Clause (Community Edition, no feature gating) — [callsphere benchmarks 2026 (3rd party)](https://callsphere.ai/blog/vector-database-benchmarks-2026-pgvector-qdrant-weaviate-milvus-lancedb); [aquila-network Weaviate vs Milvus](https://aquila-network.pages.dev/compare/weaviate-vs-milvus)
- Weaviate: BM25 + vector in one query with fusion, described as the cleanest/best-documented hybrid — [elest.io comparison (3rd party)](https://blog.elest.io/qdrant-vs-weaviate-vs-milvus-which-vector-database-for-your-rag-pipeline/)
- Milvus added sparse vectors (BM25-style hybrid); one source says Qdrant's sparse/hybrid is more widely adopted and documented as of early 2026; Milvus's advantage is at large scale — [kunalganglani: Milvus vs Qdrant 2026 (3rd party)](https://www.kunalganglani.com/blog/milvus-vs-qdrant.md)
- LanceDB hybrid search combines vector + full-text (FTS index) results; default fusion is `RRFReranker()` (K=60, Cormack et al.); RRF cannot rerank a single list — [LanceDB docs: Hybrid search](https://docs.lancedb.com/search/hybrid-search/); [LanceDB docs: RRF](https://docs.lancedb.com/reranking/rrf)
- One third-party feature matrix marks LanceDB's BM25+dense hybrid as only "partial" — [callsphere (3rd party)](https://callsphere.ai/blog/vector-database-benchmarks-2026-pgvector-qdrant-weaviate-milvus-lancedb); this conflicts with LanceDB's own docs showing built-in hybrid + RRF.
- ParadeDB `pg_search`: Postgres extension giving BM25 full-text and hybrid search, built on Tantivy; licence AGPL-3.0 (Community); Enterprise is paid (HA, read replicas) — [PGXN pg_search](https://pgxn.org/dist/pg_search); [Pigsty pg_search](https://pigsty.io/docs/pgext/fts/pg_search); [Railway ParadeDB template](https://railway.com/deploy/paradedb-railway)
- BM25 operators in ParadeDB: `|||` any-term, `&&&` all-terms, `pdb.score(id)` for BM25 score — [ramnode ParadeDB guide](https://ramnode.com/guides/paradedb)

### Inferences
- At 20k–60k chunks, every option is fast; scale is not a differentiator. Choose on hybrid ergonomics and licence.
- Qdrant: one Docker container, Python client, native server-side RRF/DBSF, sparse + dense + optional multivector in one collection. Best "explainable in interview" story.
- LanceDB: zero-server (embedded, file-based), good for a laptop; fusion is done in the client library rather than a server.
- pgvector + ParadeDB: good if you want SQL, but AGPL and two extensions add complexity; fusion is usually hand-written SQL.
- OpenSearch/Elasticsearch: heavy JVM services using RAM; not needed at this scale.

### Gaps
- No primary-source detail retrieved for OpenSearch (Apache 2.0) / Elasticsearch (licence changes) hybrid pipelines, Weaviate's fusion types, or Milvus 2.6 built-in BM25 function — not verified in this session.
- Exact config of FastEmbed's `Qdrant/bm25` model (tokeniser, stemmer, IDF computed server-side via Qdrant's `modifier: idf`) not confirmed from an official page this session.
- No hard memory/latency benchmarks at 20k–60k scale found.

## Embedding models: scores, size, VRAM, licence; any finance-specific benchmark?

### Takeaway
Qwen3-Embedding (Apache 2.0, 32K context) is the best-documented open family: 0.6B gets MTEB Eng v2 retrieval 61.83 and MMTEB retrieval 64.64 (vs bge-m3 54.60); 4B gets 68.46 / 69.60. For a GPU shared with a 26B LLM, Qwen3-Embedding-0.6B (~1.2 GB bf16 weights) is the sweet spot; 4B (~8 GB) is likely too big. On FinMTEB, general benchmark ranking poorly predicts finance performance, so evaluate on FinanceBench itself.

### Cited Findings
- MTEB Multilingual (MMTEB) Retrieval column: Qwen3-Embedding-8B 70.88, -4B 69.60, -0.6B 64.64; BGE-M3 (0.6B) 54.60; multilingual-e5-large-instruct 57.12; gte-Qwen2-7B 60.08; NV-Embed-v2 56.72; Gemini Embedding 67.71. Mean(task): 70.58 / 69.45 / 64.33; BGE-M3 59.56 — [Qwen3-Embedding-0.6B model card](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B)
- MTEB Eng v2 Retrieval column: Qwen3-Embedding-8B 69.44, -4B 68.46, -0.6B 61.83; NV-Embed-v2 62.84; gte-Qwen2-7B 58.09; stella_en_1.5B_v5 52.42; multilingual-e5-large-instruct 53.47; gemini-embedding-exp 64.35. Mean(task): 75.22 / 74.60 / 70.70 — [Qwen3-Embedding-0.6B model card](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B)
- Qwen3-Embedding dims: 0.6B 1024, 4B 2560, 8B 4096; 32K context; Apache 2.0 — [Qwen3-Embedding-0.6B model card](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B); [Qwen blog](https://qwenlm.github.io/blog/qwen3-embedding)
- Paper: Qwen3 Embedding technical report — [arXiv 2506.05176](https://arxiv.org/html/2506.05176v3)
- Late-2026 leaders (third-party, as of 27 Oct 2026, from MTEB leaderboard): harrier-oss-v1-27b (Microsoft, MIT, March 2026) #1 MMTEB v2, mean 0.7427, retrieval 0.7827; harrier-oss-v1-0.6b (MIT, 1024 dims, 32K) MMTEB v2 #10 at 0.6901; Nemotron-3-Embed-8B (NVIDIA, OpenMDW-1.1, July 2026) RTEB #2; Nemotron-3.5-Embed-8B and 1B (20 Oct 2026, no scores yet); Octen-Embedding-8B (Apache 2.0, Qwen3-8B derivative) RTEB #3; Qwen3-Embedding-8B Eng v2 #5, MMTEB #4, RTEB #15 — [maximem.ai, Best Embedding Models 2026 (3rd party)](https://www.maximem.ai/blog/best-embedding-models-2026)
- Same source: EmbeddingGemma-300M (Gemma terms) Eng v2 0.6967, English retrieval 0.5569, MMTEB 0.6114; EmbeddingGemma 2 (6 Oct 2026, 270M text, Apache 2.0 + Gemma prohibited-use policy) Eng v2 0.6753; bge-m3 568M, MIT, 8192 tokens; jina-embeddings-v5-text-small is CC BY-NC 4.0 (non-commercial); NV-Embed-v2 CC BY-NC 4.0; llama-embed-nemotron-8b non-commercial; granite-embedding-311m-multilingual-r2 (IBM, Apache 2.0, April 2026) — [maximem.ai (3rd party)](https://www.maximem.ai/blog/best-embedding-models-2026)
- EmbeddingGemma 300M: SOTA under 500M params on MMTEB v2 / Eng v2 / Code at launch; 61.15 MMTEB mean at 768 dims; requires agreeing to Gemma licence — [HF blog: EmbeddingGemma](https://huggingface.co/blog/embeddinggemma); [arXiv 2509.20354](https://arxiv.org/html/2509.20354v2)
- FinMTEB (EMNLP 2025): 64 datasets, 7 task types, EN+ZH; Fin-E5 (fine-tuned from e5-Mistral-7B-Instruct) ranks first; domain models significantly outperform general ones; general MTEB performance is a poor predictor of finance-task success; bag-of-words beats dense on financial STS; warns of contamination — [FinMTEB arXiv 2502.10990](https://arxiv.org/pdf/2502.10990)
- FinMTEB leaderboard exists on HF Spaces but cached page showed no scores — [FinMTEB leaderboard](https://financemteb-finmteb.hf.space)
- FinModernBERT-embed-large (395M) self-reports beating Fin-E5 on some FinMTEB tasks (unverified) — [HF model card](https://huggingface.co/BatuhanECB/FinModernBERT-embed-large-v1)

### Inferences
- VRAM (weights only, bf16 ≈ 2 bytes/param, my estimate, not measured): Qwen3-Embedding-0.6B ≈ 1.2 GB; harrier-0.6b ≈ 1.2 GB; bge-m3 ≈ 1.1 GB; EmbeddingGemma ≈ 0.6 GB; Qwen3-Embedding-4B ≈ 8 GB; 8B ≈ 16 GB. Add activation/KV headroom of ~1–2 GB for a pooling server.
- Recommended: Qwen3-Embedding-0.6B (Apache 2.0, strong retrieval, 32K context, vLLM-supported, well documented). Alternatives: harrier-oss-v1-0.6b (MIT, newer, higher MMTEB mean, but less documented), bge-m3 (MIT; gives dense + sparse + ColBERT outputs in one model, but lower dense retrieval). Avoid jina v4/v5 and NV-Embed (non-commercial).
- Ingest cost: 60k chunks × ~500 tokens = ~30M tokens; a 0.6B embedder on a 5090 should do this in minutes (estimate, unmeasured).

### Gaps
- No verified FinMTEB retrieval scores for Qwen3-Embedding, bge-m3, harrier etc. (leaderboard page not readable).
- No official numbers found for nomic-embed-text-v2, snowflake-arctic-embed-l-v2, gte-modernbert, jina-embeddings-v4 licence (believed non-commercial, unverified).
- harrier-oss-v1 and Nemotron-3 figures come only from one third-party blog; verify on HF model cards/leaderboard.
- Measured VRAM/throughput on RTX 5090 not found.

## Sparse: BM25 vs SPLADE vs BM42 vs bge-m3 sparse — which is better and simplest?

### Takeaway
Plain BM25 is the simplest and the safest. SPLADE beat BM25 on FinanceBench (DocRec@5 0.50 vs 0.32) but both are far below dense (0.88). BM42 did not hold up under independent re-evaluation. bge-m3 sparse is attractive only if bge-m3 is also the dense model.

### Cited Findings
- On 150 FinanceBench questions (k=5): BM25 DocRec 0.32 / PageRec 0.07; SPLADE (naver/splade-cocondenser-ensembledistil) 0.50 / 0.16; dense BGE-M3 0.88 / 0.34 — [Decomposing Retrieval Failures in RAG for Long-Document Financial QA, arXiv 2602.17981](https://arxiv.org/html/2602.17981)
- Authors attribute dense > sparse to lexical mismatch between questions and formal filing language — [arXiv 2602.17981](https://arxiv.org/html/2602.17981)
- BM42 (Qdrant, 2024 — older info): Nils Reimers reran it on finance, biomedical and Wikipedia data and it came up short; the original Quora-based eval was flawed and the BM25 baseline was weak; Qdrant published corrections — [AINews summary](https://buttondown.com/ainews/archive/ainews-qdrants-bm42/); [xagi-labs blog](https://xagi-labs.github.io/blog/qdrants-bm42-please-dont-trust-us)
- Qdrant's own bm42_eval repo: BM25 (tantivy) precision 0.12065 vs BM42 0.11488 vs sparse-vector BM25 0.11151 — [qdrant/bm42_eval](https://github.com/qdrant/bm42_eval)
- FinMTEB: bag-of-words models beat dense on financial STS — [FinMTEB](https://arxiv.org/pdf/2502.10990)

### Inferences
- Use BM25 via FastEmbed `Qdrant/bm25` (or LanceDB FTS). It is free in VRAM (CPU), and helps exact-match queries (tickers, line items like "EBITDA", years, company names) that dense models can miss.
- SPLADE costs GPU memory and adds a model; gain on FinanceBench is modest relative to dense. Skip unless evaluation shows a gap.

### Gaps
- No head-to-head of bge-m3 sparse vs BM25 on financial data found.

## Rerankers: scores, latency for ~50 candidates, licence

### Takeaway
Qwen3-Reranker-0.6B (Apache 2.0) beats bge-reranker-v2-m3 on Qwen's own MTEB-R (65.80 vs 57.03) and long-doc MLDR (67.28 vs 59.51); Qwen3-Reranker-4B is best (69.76) but ~8 GB. mxbai-rerank-large-v2 (Apache 2.0, BEIR 57.49) is a credible alternative. Avoid jina-reranker-v2 (CC-BY-NC). Independent evidence is mixed, so test on FinanceBench.

### Cited Findings
- Qwen-run table (rerank top-100 from Qwen3-Embedding-0.6B): MTEB-R / CMTEB-R / MMTEB-R / MLDR / MTEB-Code / FollowIR — Qwen3-Embedding-0.6B (no rerank) 61.82 / 71.02 / 64.64 / 50.26 / 75.41 / 5.09; jina-multilingual-reranker-v2-base (0.3B) 58.22 / 63.37 / 63.73 / 39.66 / 58.98 / -0.68; gte-multilingual-reranker-base (0.3B) 59.51 / 74.08 / 59.44 / 66.33 / 54.18 / -1.64; BGE-reranker-v2-m3 (0.6B) 57.03 / 72.16 / 58.36 / 59.51 / 41.38 / -0.01; Qwen3-Reranker-0.6B 65.80 / 71.31 / 66.36 / 67.28 / 73.42 / 5.41; Qwen3-Reranker-4B 69.76 / 75.94 / 72.74 / 69.97 / 81.20 / 14.84; Qwen3-Reranker-8B 69.02 / 77.45 / 72.94 / 70.19 / 81.22 / 8.05. Apache 2.0 — [Qwen blog](https://qwenlm.github.io/blog/qwen3-embedding)
- Note: in that table bge-reranker-v2-m3 (57.03) scores *below* the un-reranked Qwen3-Embedding-0.6B (61.82) on MTEB-R, i.e. a weak reranker can hurt a strong embedder — [Qwen blog](https://qwenlm.github.io/blog/qwen3-embedding)
- Independent 2026 paper (Querit-Reranker) on its own benchmark set: bge-reranker-v2-m3 avg 56.42 vs Qwen3-Reranker-0.6B 48.09 — ranking depends on eval setup — [arXiv 2606.19037](https://arxiv.org/pdf/2606.19037)
- mxbai-rerank-large-v2: BEIR 57.49 (rerank top-100 lexical), above cohere-rerank-3.5 55.39 and voyage-rerank-2 54.54; jina-reranker-v2-base-multilingual 54.35 in same table; latency 0.89 s/query on NFC with A100 80GB, 8x faster than bge-reranker-v2-gemma (7.20 s); Apache 2.0 — [Mixedbread blog: mxbai-rerank-v2](https://mixedbread.com/blog/mxbai-rerank-v2)
- jina-reranker-v2-base-multilingual weights are CC-BY-NC-4.0 — [futureagi best rerankers 2026 (3rd party)](https://futureagi.com/blog/best-rerankers-for-rag-2026/)
- On FinanceBench, bge-reranker-v2-m3 over top-20 BGE-M3 candidates: PageRec@5 0.34 → 0.41, DocRec 0.88 → 0.87; with Multi-HyDE + reranker PageRec 0.46 — [arXiv 2602.17981](https://arxiv.org/html/2602.17981)

### Inferences
- Recommended: Qwen3-Reranker-0.6B (~1.2 GB bf16 weights, estimate). Reranking 50 chunks × ~500 tokens = ~25k tokens per query; on a 5090 a 0.6B cross-encoder should take well under a second (estimate, not measured).
- ColBERT-style late interaction (bge-m3 multivector, pplx-embed-v2) can be stored in Qdrant multivectors but adds index size and complexity; a cross-encoder reranker is simpler.

### Gaps
- No measured latency for reranking 50 candidates on an RTX 5090 for any model.
- jina-reranker-m0, mxbai-rerank-base-v2 detailed scores not retrieved.

## Evidence that hybrid + reranking beats dense-only (financial QA)

### Takeaway
On FinanceBench the evidence is against naive hybrid: BM25+BGE-M3 fusion *lowered* recall vs dense-only (DocRec@5 0.61 vs 0.88). Reranking helps page-level precision (0.34 → 0.41). Hybrid is best used to widen recall before a reranker, not as the final ranking. Must be measured on our own setup.

### Cited Findings
- FinanceBench (150 Qs, 10-K 74.7%, 10-Q 10%, earnings 9.3%, 8-K 6%), k=5: Dense BGE-M3 0.88/0.34; Hybrid (BM25+BGE-M3) 0.61/0.23; BGE-M3+reranker 0.87/0.41; BGE-M3+Multi-HyDE+reranker 0.93/0.46; authors' learned page scorer 0.95/0.55; paper did not test hybrid+reranker — [arXiv 2602.17981](https://arxiv.org/html/2602.17981); [MLR Press version](https://proceedings.mlr.press/v318/kobeissi26a.html)
- NanoFinanceBench (3rd-party mini-benchmark): nDCG@10 BM25 0.4267, dense 0.7694, reranked hybrid 0.6613; hybrid has best recall@100 (1.0) but lower nDCG@10 than dense — [Hakari NanoFinanceBench](https://hakari-bench-leaderboard.hf.space/docs/benchmark-tasks/NanoRTEB/NanoFinanceBench)
- UW-Madison project on a FinanceBench 10-K subset (112 Qs, 64 filings): dense was the strongest retriever vs BM25, hybrid and table-aware — [course report (non-peer-reviewed)](https://pages.cs.wisc.edu/~zhaot/final_project_report.pdf)
- A study on S&P 500 10-Ks (FinDER benchmark, not FinanceBench) reports reranking significantly improves answer quality — [arXiv 2510.24402](https://arxiv.org/html/2510.24402v1)
- Qdrant's docs: evaluate RRF vs DBSF on labelled queries; don't assume — [Qdrant tuning guide](https://qdrant.tech/documentation/search-tuning/how-to-tune-hybrid-search/)

### Inferences
- Plausible reason hybrid hurt: equal-weight RRF lets a weak BM25 list push out good dense hits. Weighted RRF (Qdrant v1.17+) with dense weight > sparse, or hybrid → top-50 → reranker, may fix this. Ablation (dense / hybrid / dense+rerank / hybrid+rerank) on FinanceBench would be a strong portfolio result.
- Metadata filters (company, fiscal year from the 10-K) likely give bigger gains than sparse retrieval, since document-recall errors dominate (see arXiv 2510.24402 title: metadata-driven RAG).

### Gaps
- No published FinanceBench result for hybrid + reranker or for Qwen3 models.

## Serving embedder + reranker alongside vLLM on one 24 GB GPU

### Takeaway
vLLM can serve both with `--runner pooling` (embedding via `/v1/embeddings`, reranking via `/v1/rerank`/score API; Qwen3-Reranker needs an `hf_overrides` architecture change). Run them as separate small vLLM processes with low `--gpu-memory-utilization`, or run them in-process with sentence-transformers. Budget ~3–4 GB for embedder + reranker, leaving ~19–20 GB for the LLM.

### Cited Findings
- Qwen3-Reranker in vLLM needs `hf_overrides` switching to sequence classification: `architectures: ["Qwen3ForSequenceClassification"]`, `classifier_from_token: ["no","yes"]`, `is_original_qwen3_reranker: true`; otherwise "model does not support Score API" — [vLLM Ascend Qwen3 reranker tutorial](https://docs.vllm.ai/projects/ascend/zh-cn/latest/tutorials/models/Qwen3_reranker/); [CSDN blog](https://blog.youkuaiyun.com/weixin_52263647/article/details/155536219)
- Serve with `vllm serve <model> --runner pooling`; without override `/v1/rerank` returns 404 (vLLM 0.17.1 test) — [deepseek.csdn post](https://deepseek.csdn.net/6a31f69f662f9a54cb802128.html)
- vLLM grabs ~90% of GPU memory by default; one guide used `--gpu-memory-utilization 0.1` for a 0.6B reranker on a shared card — [deepseek.csdn post](https://deepseek.csdn.net/6a31f69f662f9a54cb802128.html)
- vLLM score/pooling examples — [vLLM docs v0.13 pooling/score](https://docs.vllm.ai/en/v0.13.0/examples/pooling/score/)
- Load-time memory peak exceeds steady state (full LM head allocated before tying); budget ~0.75 GiB transient headroom — [Qwen3-VL-Reranker-2B-NVFP4 card](https://huggingface.co/jeffpeng3/Qwen3-VL-Reranker-2B-NVFP4)

### Inferences
- VRAM plan (estimates): LLM 26B AWQ 4-bit ≈ 14–15 GB weights + KV cache → `--gpu-memory-utilization ~0.78` (~18.7 GB); embedder Qwen3-Embedding-0.6B at ~0.07 (~1.7 GB); reranker Qwen3-Reranker-0.6B at ~0.07 (~1.7 GB); ~1.9 GB left for CUDA contexts (~0.3–0.5 GB per process) and load spikes. Start embedder/reranker first, LLM last; sum of utilisation fractions must stay < 1.0.
- vLLM's `--gpu-memory-utilization` is a fraction of total GPU memory per process, so three processes each need their own fraction; untested whether all three co-exist cleanly — verify with `nvidia-smi`.
- Simpler option: load embedder + reranker with sentence-transformers inside the FastAPI app (one process, ~3 GB, no extra servers); use vLLM only for the LLM. Machine note: set `VLLM_USE_FLASHINFER_SAMPLER=0` (no nvcc).
- Ingest the 60k chunks before starting the LLM (or with a larger embedder fraction), then restart with the small fraction for query-time embedding.

### Gaps
- No primary source confirming multiple vLLM processes sharing one GPU safely; no measured numbers for TEI/Infinity on Blackwell (sm_120).
- FastEmbed GPU support and TEI/Infinity status in late 2026 not checked.
