"""Retrieval ablation: {dense, hybrid} x {no rerank, rerank} x {shared index, single filing}.

Writes reports/retrieval.json and reports/retrieval.md. Run: make eval-retrieval
"""

import json
import statistics
import time

from qdrant_client import QdrantClient

from docs_rag.config import settings
from docs_rag.financebench import load_questions
from docs_rag.metrics import answer_numbers, numbers, retrieval_scores
from docs_rag.retrieve import rerank, search

K = 5
SETUPS = [
    ("dense", None),
    ("hybrid", None),
    ("dense", "Qwen/Qwen3-Reranker-0.6B"),
    ("hybrid", "Qwen/Qwen3-Reranker-0.6B"),
    ("dense", "BAAI/bge-reranker-v2-m3"),
    ("hybrid", "BAAI/bge-reranker-v2-m3"),
]


def main() -> None:
    qs = load_questions(settings.data_dir / "financebench" / "questions.jsonl")
    splits = json.load(open("eval/splits.json"))
    client = QdrantClient(settings.qdrant_url, api_key=settings.qdrant_api_key or None)
    rows = []
    for scope in ["shared", "single"]:
        for mode, rr in SETUPS:
            per_q, t = {}, time.time()
            for q in qs:
                docs = [q.doc_name] if scope == "single" else None
                hits = search(
                    client, settings.collection, q.question, settings.embed_model, mode, 50, docs
                )
                hits = rerank(q.question, hits, rr, K) if rr else hits[:K]
                per_q[q.id] = retrieval_scores(
                    [(h.doc_name, h.pages) for h in hits], q.doc_name, q.gold_pages
                )
                # Answer number visible in the top-k text (only for "findable" answers).
                want = answer_numbers(q.answer, q.evidence)
                if want:
                    got = set().union(*(numbers(h.text) for h in hits if h.doc_name == q.doc_name))
                    per_q[q.id]["answer_in_text"] = float(bool(want & got))
            secs = (time.time() - t) / len(qs)
            for split, ids in splits.items():
                row = {
                    "scope": scope,
                    "mode": mode,
                    "reranker": rr or "-",
                    "split": split,
                    "n": len(ids),
                }
                for m in ["doc_recall", "page_recall_any", "page_recall_all", "mrr"]:
                    row[m] = round(statistics.mean(per_q[i][m] for i in ids), 3)
                found = [per_q[i]["answer_in_text"] for i in ids if "answer_in_text" in per_q[i]]
                row["answer_in_text"] = round(statistics.mean(found), 3)
                row["n_findable"] = len(found)
                row["s_per_query"] = round(secs, 2)
                rows.append(row)
                print(row, flush=True)

    settings.reports_dir.mkdir(exist_ok=True)
    (settings.reports_dir / "retrieval.json").write_text(json.dumps(rows, indent=1))
    cols = [
        "scope",
        "mode",
        "reranker",
        "split",
        "n",
        "doc_recall",
        "page_recall_any",
        "page_recall_all",
        "mrr",
        "answer_in_text",
        "n_findable",
        "s_per_query",
    ]
    md = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    md += ["| " + " | ".join(str(r[c]) for c in cols) + " |" for r in rows]
    (settings.reports_dir / "retrieval.md").write_text(
        f"Top-{K} retrieval on FinanceBench\n\n" + "\n".join(md) + "\n"
    )


if __name__ == "__main__":
    main()
