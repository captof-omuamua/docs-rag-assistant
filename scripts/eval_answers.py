"""Answer every question in a split and save the predictions (grading is a separate step).

Runs with threshold 0 so gate 1 never fires; each row keeps the top reranker score, so any
threshold can be applied afterwards without re-running the LLM.

  --scope shared        search all 84 filings
  --scope single        search only the question's filing (the paper's "single vector store")
  --unanswerable        hide every filing of the question's company: the right move is to refuse

Example: python scripts/eval_answers.py --split dev --scope shared
Output:  outputs/answers/<run>.jsonl
"""

import argparse
import json
import time
from dataclasses import asdict

from qdrant_client import QdrantClient

from docs_rag.answer import answer, generate
from docs_rag.config import ROOT, settings
from docs_rag.financebench import load_questions
from docs_rag.retrieve import gold_hits, rerank


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--scope", default="shared", choices=["shared", "single"])
    ap.add_argument("--mode", default="dense", choices=["dense", "hybrid"])
    ap.add_argument("--reranker", default=settings.rerank_model)
    ap.add_argument("--unanswerable", action="store_true")
    ap.add_argument("--provider", default=settings.llm_provider)
    ap.add_argument("--model", default=settings.llm_model)
    ap.add_argument("--oracle", action="store_true", help="give the LLM the gold pages")
    ap.add_argument("--strategy", default="single", choices=["single", "plan", "plan+retry"])
    ap.add_argument("--name", default=None, help="run name (default: built from the options)")
    a = ap.parse_args()

    ids = set(json.load(open(ROOT / "eval" / "splits.json"))[a.split])
    qs = [
        q
        for q in load_questions(settings.data_dir / "financebench" / "questions.jsonl")
        if q.id in ids
    ]
    name = a.name or (
        f"{a.split}_{a.scope}_{a.mode}_{a.reranker.split('/')[-1]}_"
        f"{a.model.split('/')[-1]}{'_unans' if a.unanswerable else ''}"
        f"{'_oracle' if a.oracle else ''}"
        f"{'' if a.strategy == 'single' else '_' + a.strategy.replace('+', '-')}"
    )
    out = ROOT / "outputs" / "answers" / f"{name}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(line)["id"] for line in out.open()} if out.exists() else set()

    client = QdrantClient(settings.qdrant_url)
    with out.open("a") as f:
        for i, q in enumerate(qs, 1):
            if q.id in done:
                continue
            t0 = time.time()
            if a.oracle:  # diagnostic: perfect retrieval, same 5-passage budget
                hits = gold_hits(client, settings.collection, q.doc_name, q.gold_pages)
                ans = generate(
                    q.question, rerank(q.question, hits, a.reranker, 5), a.provider, a.model
                )
            else:
                ans = answer(
                    q.question,
                    client,
                    include_docs=[q.doc_name]
                    if a.scope == "single" and not a.unanswerable
                    else None,
                    exclude_companies=[q.company] if a.unanswerable else None,
                    mode=a.mode,
                    rerank_model=a.reranker,
                    provider=a.provider,
                    model=a.model,
                    strategy=a.strategy,
                )
            wall = time.time() - t0
            row = {
                "id": q.id,
                "question": q.question,
                "gold": q.answer,
                "question_type": q.question_type,
                "unanswerable": a.unanswerable,
                "pred": ans.text,
                "refused": ans.refused,
                "reason": ans.reason,
                "top_score": round(ans.top_score, 4),
                "citations": [asdict(c) for c in ans.citations],
                "raw": ans.raw,
                "retrieved": [[h.doc_name, h.pages] for h in ans.sources],
                "plan": ans.plan,
                "cost_usd": ans.cost_usd,
                "seconds": round(ans.seconds, 2),
                "wall_s": round(wall, 2),  # end to end: retrieval + every LLM call
            }
            f.write(json.dumps(row) + "\n")
            f.flush()
            print(f"[{i}/{len(qs)}] {q.id} {ans.reason}: {ans.text[:80]!r}", flush=True)
    print(f"done -> {out}")


if __name__ == "__main__":
    main()
