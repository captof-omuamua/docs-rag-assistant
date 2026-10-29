from docs_rag.metrics import answer_numbers, numbers, retrieval_scores


def test_numbers_strip_commas_and_signs():
    assert numbers("$ (1,577) and 8.70") == {1577.0, 8.70}


def test_answer_numbers_only_when_in_evidence_and_not_years():
    assert answer_numbers("$1577.00", ["PP&E purchases (1,577) in 2018"]) == {1577.0}
    assert answer_numbers("$8.70", ["Net PP&E 8,738"]) == set()  # derived answer: not findable


def test_first_gold_page_at_rank_two():
    hits = [("A", [3]), ("B", [10]), ("B", [11])]
    s = retrieval_scores(hits, gold_doc="B", gold_pages=[10, 12])
    assert s["doc_recall"] == 1.0
    assert s["page_recall_any"] == 1.0
    assert s["page_recall_all"] == 0.0  # page 12 never retrieved
    assert s["mrr"] == 0.5


def test_right_page_wrong_filing_does_not_count():
    s = retrieval_scores([("A", [10])], gold_doc="B", gold_pages=[10])
    assert s == {"doc_recall": 0.0, "page_recall_any": 0.0, "page_recall_all": 0.0, "mrr": 0.0}
