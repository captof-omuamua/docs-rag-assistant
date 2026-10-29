import json

from docs_rag.financebench import load_questions, split


def _row(i, qtype, pages):
    return {
        "financebench_id": f"q{i}",
        "company": "3M",
        "doc_name": "3M_2018_10K",
        "question_type": qtype,
        "question": "What was capex?",
        "answer": "$1577.00",
        "evidence": [{"evidence_page_num": p, "evidence_text": "..."} for p in pages],
    }


def test_pages_become_one_based_and_deduped(tmp_path):
    f = tmp_path / "q.jsonl"
    f.write_text(json.dumps(_row(0, "a", [0, 4, 4])) + "\n")
    (q,) = load_questions(f)
    assert q.gold_pages == [1, 5]


def test_split_is_stratified_and_disjoint(tmp_path):
    f = tmp_path / "q.jsonl"
    rows = [_row(i, t, [1]) for i, t in enumerate(["a", "b", "c"] * 50)]
    f.write_text("\n".join(json.dumps(r) for r in rows))
    s = split(load_questions(f), n_dev=30)
    assert len(s["dev"]) == 30 and len(s["test"]) == 120
    assert not set(s["dev"]) & set(s["test"])
