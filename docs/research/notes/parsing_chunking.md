# PDF Parsing and Chunking for a Local RAG over FinanceBench 10-Ks (as of Oct 2026)

Research date: 2026-10-29. Hardware target: RTX 5090 laptop 24 GB, 64 GB RAM, Ubuntu, Python 3.12, uv, no sudo.
Note: several leaderboard numbers come from aggregator sites (Codesota, BenchLM, benchmarklist) and vendor READMEs; flagged where so.

## Q1. Parser comparison (Docling, PyMuPDF/pymupdf4llm, Marker, MinerU, Unstructured, VLM parsers)

### Takeaway
For born-digital 10-K PDFs, Docling (MIT code, TableFormer tables, `--pipeline vlm` option for Granite-Docling, pip/uv install, page provenance, built-in chunkers) is the safest licence-clean default for a public MIT/Apache repo. Marker 2 and MinerU score higher on accuracy benchmarks but have licence strings attached (Marker weights: modified OpenRAIL-M with a $5M revenue cap; MinerU: custom "Apache 2.0 + conditions" licence). PyMuPDF/pymupdf4llm is fastest but AGPL-3.0.

### Cited Findings
**Docling (IBM / LF AI)**
- Code licence MIT; models fall under "the model licenses found in the original packages". Python >=3.10; Python 3.9 dropped in 2.70.0; runs on Linux x86_64/arm64. Supports a VLM pipeline: `docling --pipeline vlm --vlm-model granite_docling` — [Docling GitHub](https://github.com/docling-project/docling)
- Output formats include lossless JSON (DoclingDocument), Markdown, HTML, DocTags, and "chunked JSONL for RAG pipelines"; also now ingests XBRL financial reports directly — [Docling supported formats](https://docling-project.github.io/docling/usage/supported_formats/)
- Docling technical report (Jan 2025, older version — flag as dated): ~481 ms/page on an Nvidia L4 GPU, 3.1 s/page on x86 CPU, 1.26 s/page on M3 Max. On L4 with CUDA: MinerU 0.21 s/page, Docling 0.49 s/page, Marker 0.86 s/page (≈4.8 / 2.0 / 1.2 pages/s). On CPU, Docling 3.1 s/page vs MinerU 3.3 s/page — [Docling tech report arXiv 2501.17887](https://arxiv.org/pdf/2501.17887)

**Marker / Marker 2 (Datalab)**
- Code Apache 2.0; model weights under "a modified AI Pubs Open Rail-M license", free for research, personal use and startups under $5M funding/revenue; other commercial use needs a paid arrangement — [Marker GitHub](https://github.com/datalab-to/marker)
- Vendor benchmark (olmOCR-bench overall / born-digital): Marker balanced 76.0 / 83.5; MinerU pipeline 72.7 / 83.3; Marker fast 66.6 / 71.6; Docling 50.3 / 64.0; liteparse 22.4 / 27.3. Marker tables category: 73.4 (balanced) — no competitor table scores given — [Marker GitHub](https://github.com/datalab-to/marker)
- Vendor throughput (sustained concurrent, single B200 — not a laptop figure): Marker balanced 2.9 pg/s, Marker fast 7.4 pg/s, Marker fast no-OCR on CPU 23.7 pg/s, Docling GPU 2.1 pg/s, MinerU pipeline GPU 0.54 pg/s — [Marker GitHub](https://github.com/datalab-to/marker); secondary coverage notes these are from Datalab's own harness on one doc mix — [MarkTechPost, Jul 2026 (search snippet; page 403'd)](https://www.marktechpost.com/2026/07/24/datalab-marker-v2-vs-mineru-docling-and-liteparse-benchmark-breakdown/)
- Page numbers: `--paginate_output` inserts page markers; JSON block IDs are page-scoped (`/page/10/...`); `--page_range` supported — [Marker GitHub](https://github.com/datalab-to/marker)
- Install pain: Marker 2's inference backend auto-spawns vLLM via Docker + NVIDIA Container Toolkit on NVIDIA GPUs (or llama.cpp `llama-server` on CPU) — [Marker GitHub](https://github.com/datalab-to/marker)

**MinerU (OpenDataLab)**
- Now MinerU 4.0 (`uv pip install "mineru>=4.0,<5"`, Python >=3.10,<3.15). Tiers flash/basic/standard/advanced; engines ONNX, PyTorch, llama.cpp, vLLM/lmdeploy. standard/advanced on PyTorch need GPU with 8 GB+ VRAM, ~2–3 GB model download; basic ONNX runs on CPU with 2 GB RAM. Page locators are 1-based `page:{page_no}` + `block:{block_no}` — [MinerU GitHub](https://github.com/opendatalab/MinerU)
- Licence: "MinerU Open Source License, based on Apache 2.0 with additional conditions": separate licence needed above 100M MAU or USD 20M monthly revenue; services offered to third parties must state MinerU is used; non-compliance auto-terminates the licence. Not stated to be OSI-approved — [MinerU LICENSE.md](https://raw.githubusercontent.com/opendatalab/MinerU/master/LICENSE.md). (Earlier MinerU versions were AGPL-3.0 per my prior knowledge — not confirmed on the current page.)
- MinerU2.5 (VLM, 1.2B) reported table TEDS 88.22 on OmniDocBench v1.5 — [MinerU2.5 paper arXiv 2509.22186](https://arxiv.org/pdf/2509.22186)

**PyMuPDF / pymupdf4llm (Artifex)**
- pymupdf4llm repo licence AGPL-3.0; the repo states "The pymupdf-2.x package now contains the 4llm code that used to be in pymupdf4llm-1.x" — [pymupdf4llm GitHub](https://github.com/pymupdf/pymupdf4llm)
- Docs advertise Markdown/JSON/TXT output and "layout analysis without any GPU requirement"; licensing directed to Artifex (commercial licence alternative) — [PyMuPDF4LLM docs](https://pymupdf.readthedocs.io/en/latest/pymupdf4llm/)

**VLM-based parsers (OmniDocBench / olmOCR-Bench)**
- OmniDocBench v1.6 overall: PaddleOCR-VL-1.6 96.33, MinerU2.5-Pro 95.75, dots.ocr (3B) 90.77; table TEDS (column read by search summary, treat as approximate) 94.76 / 93.42 / 87.18 — [PaddleOCR-VL-1.6 paper arXiv 2606.03264](https://arxiv.org/pdf/2606.03264)
- PaddleOCR-VL (0.9B) table TEDS 0.9195 on 512 cropped tables, OmniDocBench v1.5 — [PaddleOCR-VL paper arXiv 2510.14528](https://arxiv.org/pdf/2510.14528); dots.ocr 86.78 table TEDS on v1.5 — cited in [LingDT-VL-OCR arXiv 2603.11044](https://arxiv.org/pdf/2603.11044)
- olmOCR-Bench (aggregator snapshots, mixed versions — indicative only): olmOCR-2-7B-FP8 82.4, PaddleOCR-VL 80.0 — [benchmarklist](https://benchmarklist.com/benchmarks/olmocr_bench/); Chandra v0.1.0 83.1, dots-ocr-3b 79.1 — [Codesota olmOCR-Bench](https://www.codesota.com/ocr/benchmark/olmocr-bench); top public score 85.7 (Interfaze Beta, Jul 2026) — [BenchLM](https://www.benchlm.ai/benchmarks/olmOcr)

### Inferences
- For 10-Ks (born-digital, text layer present), the expensive VLM parsers' OCR advantage mostly doesn't apply; table structure is what matters. Docling's TableFormer pipeline or MinerU are good enough; VLM parsers are worth it only for scanned pages or table-heavy failures.
- Rough laptop throughput estimate: Docling ~2 pg/s on GPU → a 200-page 10-K in ~2 min; FinanceBench's ~11.8k pages (see Q4) ≈ 1.5–2 h. This is extrapolated from L4/B200 figures, not measured on a 5090.
- Licence ranking for a public MIT repo: Docling (MIT) best; Marker code ok but weights restricted (fine for a non-commercial portfolio, but must be disclosed); MinerU custom licence usable but not "pure Apache"; PyMuPDF AGPL means any distributed code linking it should be AGPL-compatible — avoid as a core dependency in an MIT repo (fine as an optional baseline).
- Marker 2's Docker requirement conflicts with "no sudo"; MinerU and Docling are pure uv installs.

### Gaps
- No independent benchmark found comparing these parsers specifically on 10-K / financial-report tables (FinTabNet-style) in 2026.
- Unstructured: not researched in depth (out of tool budget); its role in this project is mainly via the Jimeno Yepes paper (Chipper model). Open-source `unstructured` is Apache-2.0 per prior knowledge — unverified here.
- Granite-Docling: no olmOCR-Bench or OmniDocBench score found; licence of the model weights not verified (believed Apache-2.0, unconfirmed).
- No laptop RTX 5090 pages/s figures found for any parser; must be measured.
- PyMuPDF 2.x "Layout" component licence and table quality not confirmed.

## Q2. Published benchmarks on financial reports / tables

### Takeaway
No major 2026 leaderboard isolates SEC filings. OmniDocBench (includes financial/research-report categories) and olmOCR-Bench are the standard references; table TEDS leaders are PaddleOCR-VL-1.6 and MinerU2.5-Pro.

### Cited Findings
- OmniDocBench v1.6 leaders and TEDS numbers — see Q1 — [arXiv 2606.03264](https://arxiv.org/pdf/2606.03264)
- Aggregators disagree on leaderboard version; v1.7 (2026-04-30) reportedly added a Qianfan-OCR entry — [Codesota OmniDocBench](https://codesota.com/benchmark/omnidocbench)
- Docling tech report gives speed comparisons vs Marker/MinerU (2025) — [arXiv 2501.17887](https://arxiv.org/pdf/2501.17887)

### Inferences
- Compare models only within one benchmark version; vendor-run numbers (Marker) favour the vendor.

### Gaps
- No financial-only subset scores found for OmniDocBench in this pass.

## Q3. OCR fallback without system tesseract

### Takeaway
Use Docling with RapidOCR (onnxruntime backend, PP-OCR models) — pip-only, no system packages. EasyOCR also pip-only (PyTorch, GPU). Tesseract via tesserocr needs a system install — avoid.

### Cited Findings
- Docling OCR engines: EasyOCR, RapidOCR, Nemotron OCR, OcrMac, Tesseract (tesserocr / CLI), OnnxTR as plugin; Docling "does not benchmark or recommend one over another" for RapidOCR model sizes — [Docling OCR docs](https://docling-project.github.io/docling/concepts/OCR/)
- RapidOCR in Docling: onnxruntime backend default (openvino, paddle, torch alternatives); PP-OCR v4/v5/v6 models; tesserocr path needs system-wide Tesseract; Nemotron OCR Linux x86_64 + Python 3.12 + CUDA 13.x only — [Docling installation docs](https://docling-project.github.io/docling/getting_started/installation/) (via search summary)
- Default engine is disputed between sources (EasyOCR-first auto order vs RapidOCR default) — [Docling OCR options (Mintlify)](https://mintlify.com/docling-project/docling/api/options/ocr-options); not resolved on the official page.

### Inferences
- FinanceBench 10-Ks are almost all born-digital; set `do_ocr=False` by default (big speed-up) and enable RapidOCR only for pages with no text layer.
- Nemotron OCR matches this machine (CUDA 13, Py 3.12) but is a newer, less-tested option.

### Gaps
- No accuracy comparison between RapidOCR and EasyOCR on financial docs found. Exact current Docling default engine unconfirmed.

## Q4. Chunking for 10-Ks (element vs fixed vs page vs table-as-chunk)

### Takeaway
The only FinanceBench-specific study (Jimeno Yepes et al., 2024, Unstructured) found element-based chunking (merge elements to ~2,048 chars, tables kept as elements) gave the best QA accuracy (53.19% manual vs 48.23% for best fixed 512-token chunks) with fewer chunks. Fixed 512 tokens beat 128/256 for QA; aggregating multiple chunkings maximised retrieval.

### Cited Findings (all from [Jimeno Yepes et al., arXiv 2402.05131v3](https://arxiv.org/html/2402.05131v3))
- Setup: 141 of 150 FinanceBench questions over 80 recoverable documents (11,787 pages; mean ~102k tokens/doc). Parser: Unstructured Chipper (Donut-style VLM). Embeddings `multi-qa-mpnet-base-dot-v1`, Weaviate, top-k 10, GPT-4 generator. Overlap not reported.
- Element chunks: elements shorter than 2,048 characters merged with following elements (per summary) — [Emergent Mind summary](https://www.emergentmind.com/papers/2402.05131); metadata variants: keywords, summary, prefix & table description.
- Chunk counts: Base 128 = 64,058; Base 256 = 32,051; Base 512 = 16,046; Chipper element = 20,843 (≈96 tables/doc).
- Retrieval page accuracy / ROUGE / BLEU: Base128 72.34/0.383/0.181; Base256 73.05/0.433/0.231; Base512 68.09/0.455/0.250; Base Aggregation 83.69/0.536/0.277; Keywords Chipper 46.10/0.444/0.315; Summary Chipper 62.41/0.473/0.350; Prefix&TableDesc Chipper 67.38/0.514/0.400; Chipper Aggregation 84.40/0.568/0.452.
- QA accuracy (GPT-4 eval / manual): Base128 29.08/35.46; Base256 32.62/36.88; Base512 41.84/48.23; Keywords Chipper 43.97/53.19; Summary Chipper 43.97/51.77; Prefix&TableDesc Chipper 41.13/53.19. Aggregation strategies had no QA results (context exceeded GPT-4 limit).
- Internal inconsistency: the text claims "Base 128 has the second highest page-level accuracy" but the table shows Base256 higher; ROUGE/BLEU written as "%" in text but are raw scores.

**Docling chunkers (practical implementation of element/structure-aware chunking)**
- HierarchicalChunker: one chunk per document element (merges list items); chunks carry headings and captions. HybridChunker: tokenizer-aware (use your embedding model's HF tokenizer), splits oversized chunks, merges undersized neighbours sharing the same headings (`merge_peers=True`); `repeat_table_header=True` repeats the table header in each split table chunk — [Docling chunking docs](https://docling-project.github.io/docling/concepts/chunking/)

### Inferences
- Practical recipe: Docling HybridChunker with ~512 tokens max (matches the paper's best fixed size), headings prefixed into each chunk text (analogous to the paper's "prefix" variant), tables kept as their own chunks with repeated headers when split, overlap 0 for structure chunks (paper reported none) or ~10–15% for a fixed-size baseline.
- Run fixed-512 as a baseline for an ablation; the paper's numbers give a published comparison point (but note the paper used GPT-4 and a 2024 embedder, so absolute numbers won't transfer).
- Page-level accuracy is a cheap, label-free retrieval metric because FinanceBench gives evidence page numbers — reuse it.

### Gaps
- No 2025–2026 follow-up studies on FinanceBench chunking found in this pass; no published evidence for overlap size on 10-Ks.

## Q5. Keeping page numbers per chunk for citations

### Takeaway
All main parsers expose page provenance: Docling items carry `prov` (page_no + bbox), Marker has page-scoped block IDs / paginated output, MinerU has 1-based page locators. Store a `pages` list (start/end) on each chunk.

### Cited Findings
- Marker: page-scoped JSON block IDs, `--paginate_output` page separators — [Marker GitHub](https://github.com/datalab-to/marker)
- MinerU: `page:{page_no}` and `block:{block_no}` locators — [MinerU GitHub](https://github.com/opendatalab/MinerU)
- Docling chunk docs confirm headings/captions metadata; page numbers not described on that page — [Docling chunking docs](https://docling-project.github.io/docling/concepts/chunking/)

### Inferences
- In Docling, chunk `meta.doc_items[*].prov[*].page_no` (from prior knowledge of the DoclingDocument schema; not re-verified this pass) gives the pages; take min/max for a citation range. A chunk spanning a page break should list both pages.
- Fallback for any parser: parse page by page and never let a chunk cross a page boundary (simplest, matches FinanceBench page-level evaluation).

### Gaps
- Docling page provenance path on chunks not confirmed from official docs in this pass; pymupdf4llm `page_chunks=True` metadata not re-verified for PyMuPDF 2.x.
