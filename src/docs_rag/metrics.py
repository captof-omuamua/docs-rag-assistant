"""Retrieval metrics against FinanceBench gold pages.

Gold pages are strict: a 10-K often repeats the same figure (e.g. capex in both the cash-flow
statement and the MD&A), so a chunk can contain the answer on a non-gold page. `answer_in_text`
catches that for questions whose answer number appears verbatim in the gold evidence.
"""

import re

_NUM = re.compile(r"\d[\d,]*\.?\d*")


def numbers(text: str) -> set[float]:
    """All numbers in a text, commas removed: "$ (1,577)" -> {1577.0}."""
    out = set()
    for m in _NUM.findall(text):
        try:
            out.add(float(m.replace(",", "").rstrip(".")))
        except ValueError:
            pass
    return out


def answer_numbers(answer: str, evidence: list[str]) -> set[float]:
    """Numbers in the gold answer that also appear in the gold evidence (the 'findable' ones)."""
    ev = set().union(*(numbers(e) for e in evidence)) if evidence else set()
    return {n for n in numbers(answer) if n in ev and n not in range(1990, 2031)}


def page_hit(hit_pages: list[int], gold_doc: str, hit_doc: str, gold_pages: list[int]) -> set[int]:
    """Gold pages covered by one retrieved chunk (empty if it's from another filing)."""
    return set(hit_pages) & set(gold_pages) if hit_doc == gold_doc else set()


def retrieval_scores(
    hits: list[tuple[str, list[int]]], gold_doc: str, gold_pages: list[int]
) -> dict:
    """hits: ranked (doc_name, pages) of the top-k chunks. Returns per-question metrics."""
    covered, first_rank = set(), None
    for rank, (doc, pages) in enumerate(hits, 1):
        found = page_hit(pages, gold_doc, doc, gold_pages)
        if found and first_rank is None:
            first_rank = rank
        covered |= found
    return {
        "doc_recall": float(any(doc == gold_doc for doc, _ in hits)),
        "page_recall_any": float(bool(covered)),
        "page_recall_all": float(covered == set(gold_pages)),
        "mrr": 1 / first_rank if first_rank else 0.0,
    }
