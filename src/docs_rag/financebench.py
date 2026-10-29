"""Load FinanceBench questions, with the known data issues fixed in one place.

Fixes:
- `evidence_page_num` is 0-based in the released data. We store `gold_pages` 1-based,
  to match PDF page numbers and Docling's `page_no`.
- Some questions cite several pages; we keep all of them.
"""

import json
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Question:
    id: str
    company: str
    doc_name: str
    question_type: str
    question: str
    answer: str
    gold_pages: list[int]  # 1-based PDF page numbers
    evidence: list[str]  # gold evidence snippets


def load_questions(path: Path) -> list[Question]:
    questions = []
    for line in open(path):
        r = json.loads(line)
        pages = sorted({e["evidence_page_num"] + 1 for e in r["evidence"]})
        questions.append(
            Question(
                id=r["financebench_id"],
                company=r["company"],
                doc_name=r["doc_name"],
                question_type=r["question_type"],
                question=r["question"],
                answer=r["answer"],
                gold_pages=pages,
                evidence=[e["evidence_text"] for e in r["evidence"]],
            )
        )
    return questions


def split(questions: list[Question], n_dev: int = 50, seed: int = 0) -> dict[str, list[str]]:
    """Stratified dev/test split by question_type. Dev tunes thresholds; test is reported once."""
    by_type = defaultdict(list)
    for q in sorted(questions, key=lambda q: q.id):
        by_type[q.question_type].append(q.id)
    rng = random.Random(seed)
    dev, test = [], []
    per_type = n_dev // len(by_type)
    for ids in by_type.values():
        rng.shuffle(ids)
        dev += ids[:per_type]
        test += ids[per_type:]
    return {"dev": sorted(dev), "test": sorted(test)}
