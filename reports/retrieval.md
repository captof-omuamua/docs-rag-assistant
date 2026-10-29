Top-5 retrieval on FinanceBench

| scope | mode | reranker | split | n | doc_recall | page_recall_any | page_recall_all | mrr | answer_in_text | n_findable | s_per_query |
|---|---|---|---|---|---|---|---|---|---|---|---|
| shared | dense | - | dev | 48 | 0.938 | 0.604 | 0.5 | 0.33 | 0.75 | 12 | 0.05 |
| shared | dense | - | test | 102 | 0.951 | 0.657 | 0.569 | 0.398 | 0.844 | 32 | 0.05 |
| shared | hybrid | - | dev | 48 | 0.938 | 0.375 | 0.292 | 0.187 | 0.5 | 12 | 0.02 |
| shared | hybrid | - | test | 102 | 0.951 | 0.529 | 0.48 | 0.301 | 0.844 | 32 | 0.02 |
| shared | dense | Qwen/Qwen3-Reranker-0.6B | dev | 48 | 0.938 | 0.688 | 0.542 | 0.354 | 0.667 | 12 | 1.31 |
| shared | dense | Qwen/Qwen3-Reranker-0.6B | test | 102 | 0.99 | 0.794 | 0.676 | 0.537 | 0.812 | 32 | 1.31 |
| shared | hybrid | Qwen/Qwen3-Reranker-0.6B | dev | 48 | 0.958 | 0.708 | 0.562 | 0.384 | 0.833 | 12 | 1.3 |
| shared | hybrid | Qwen/Qwen3-Reranker-0.6B | test | 102 | 0.99 | 0.775 | 0.647 | 0.512 | 0.812 | 32 | 1.3 |
| shared | dense | BAAI/bge-reranker-v2-m3 | dev | 48 | 0.958 | 0.562 | 0.5 | 0.319 | 0.667 | 12 | 0.4 |
| shared | dense | BAAI/bge-reranker-v2-m3 | test | 102 | 0.971 | 0.588 | 0.52 | 0.417 | 0.781 | 32 | 0.4 |
| shared | hybrid | BAAI/bge-reranker-v2-m3 | dev | 48 | 0.958 | 0.542 | 0.458 | 0.287 | 0.75 | 12 | 0.42 |
| shared | hybrid | BAAI/bge-reranker-v2-m3 | test | 102 | 0.961 | 0.598 | 0.51 | 0.43 | 0.75 | 32 | 0.42 |
| single | dense | - | dev | 48 | 1.0 | 0.708 | 0.604 | 0.424 | 0.833 | 12 | 0.02 |
| single | dense | - | test | 102 | 1.0 | 0.725 | 0.647 | 0.453 | 0.844 | 32 | 0.02 |
| single | hybrid | - | dev | 48 | 1.0 | 0.583 | 0.458 | 0.359 | 0.833 | 12 | 0.02 |
| single | hybrid | - | test | 102 | 1.0 | 0.686 | 0.608 | 0.406 | 0.844 | 32 | 0.02 |
| single | dense | Qwen/Qwen3-Reranker-0.6B | dev | 48 | 1.0 | 0.75 | 0.625 | 0.425 | 0.75 | 12 | 1.27 |
| single | dense | Qwen/Qwen3-Reranker-0.6B | test | 102 | 1.0 | 0.853 | 0.725 | 0.603 | 0.875 | 32 | 1.27 |
| single | hybrid | Qwen/Qwen3-Reranker-0.6B | dev | 48 | 1.0 | 0.75 | 0.583 | 0.435 | 0.75 | 12 | 1.27 |
| single | hybrid | Qwen/Qwen3-Reranker-0.6B | test | 102 | 1.0 | 0.804 | 0.686 | 0.57 | 0.844 | 32 | 1.27 |
| single | dense | BAAI/bge-reranker-v2-m3 | dev | 48 | 1.0 | 0.667 | 0.562 | 0.371 | 0.75 | 12 | 0.37 |
| single | dense | BAAI/bge-reranker-v2-m3 | test | 102 | 1.0 | 0.618 | 0.549 | 0.458 | 0.844 | 32 | 0.37 |
| single | hybrid | BAAI/bge-reranker-v2-m3 | dev | 48 | 1.0 | 0.562 | 0.5 | 0.308 | 0.75 | 12 | 0.41 |
| single | hybrid | BAAI/bge-reranker-v2-m3 | test | 102 | 1.0 | 0.608 | 0.51 | 0.457 | 0.812 | 32 | 0.41 |
