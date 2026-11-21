"""Choose the passage count (k) and prompt budget for the CPU profile (no reranker).

Development split only. For k in 5, 10, 15: dense search over all filings, no reranker, page
recall as in eval_retrieval.py. Rule (fixed in the spec): the smallest k whose recall is at
least reference - 0.02 (reference = reranked top 5 on development, 0.688); none -> 15.
Also: 95th percentile of the tokens in the k passages, and the context_tokens that follows
(rounded up to the next 1000, at most 16000).

  python scripts/eval_cpu_profile.py --split dev
Needs the search database and the embedding model. Output: reports/v2/cpu_profile.{md,json}
"""

import argparse
import json
import math
import statistics

from qdrant_client import QdrantClient

from docs_rag.answer import _count_tokens
from docs_rag.config import ROOT, settings
from docs_rag.financebench import load_questions
from docs_rag.metrics import retrieval_scores
from docs_rag.retrieve import rerank, search

KS = (5, 10, 15)
TOLERANCE = 0.02
MAX_CONTEXT = 16000


def choose_k(recalls: dict[int, float], reference: float, tol: float = TOLERANCE) -> int:
    """Smallest k with recall >= reference - tol; the largest k if none reaches it."""
    for k in sorted(recalls):
        if recalls[k] + 1e-9 >= reference - tol:  # 1e-9: float noise on exact ties
            return k
    return max(recalls)


def percentile_95(values: list[int]) -> int:
    """Nearest-rank 95th percentile: the value 95% of the questions fit under."""
    ordered = sorted(values)
    return ordered[math.ceil(0.95 * len(ordered)) - 1]


def propose_context_tokens(p95: int) -> int:
    """Round up to the next 1000 (an exact multiple stays), capped."""
    return min(MAX_CONTEXT, math.ceil(p95 / 1000) * 1000)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev")
    ap.add_argument("--reference", type=float, default=0.688)
    a = ap.parse_args()
    if a.split != "dev":
        raise SystemExit("development split only: the test split is not used to choose settings")

    ids = set(json.load(open(ROOT / "eval" / "splits.json"))[a.split])
    qs = [
        q
        for q in load_questions(settings.data_dir / "financebench" / "questions.jsonl")
        if q.id in ids
    ]
    client = QdrantClient(settings.qdrant_url, api_key=settings.qdrant_api_key or None)
    recall = {k: [] for k in KS}
    tokens = {k: [] for k in KS}
    for q in qs:
        hits = search(client, settings.collection, q.question, settings.embed_model, "dense", 50)
        for k in KS:
            top = rerank(q.question, hits, "", k)  # no reranker: search order
            scores = retrieval_scores(
                [(h.doc_name, h.pages) for h in top], q.doc_name, q.gold_pages
            )
            recall[k].append(scores["page_recall_any"])
            tokens[k].append(sum(_count_tokens(h.context) for h in top))
    mean = {k: round(statistics.mean(recall[k]), 3) for k in KS}
    k = choose_k(mean, a.reference)
    p95 = {k_: percentile_95(tokens[k_]) for k_ in KS}
    result = {
        "split": a.split,
        "n": len(qs),
        "reference": a.reference,
        "page_recall_any": mean,
        "p95_tokens": p95,
        "chosen_k": k,
        "proposed_context_tokens": propose_context_tokens(p95[k]),
    }
    out = ROOT / "reports" / "v2"
    out.mkdir(parents=True, exist_ok=True)
    (out / "cpu_profile.json").write_text(json.dumps(result, indent=1))
    rows = [f"| {x} | {mean[x]} | {p95[x]} |" for x in KS]
    (out / "cpu_profile.md").write_text(
        f"CPU profile (no reranker, dense search, {a.split} split, n={len(qs)})\n\n"
        f"Rule: smallest k with page_recall_any >= {a.reference} - {TOLERANCE}; none -> 15.\n\n"
        "| k | page_recall_any | p95 tokens |\n|---|---|---|\n" + "\n".join(rows) + "\n\n"
        f"Chosen k = {k}; proposed RAG_CONTEXT_TOKENS = {result['proposed_context_tokens']}.\n"
    )
    print(json.dumps(result))


if __name__ == "__main__":
    main()
