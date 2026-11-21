import pytest

from docs_rag.stats import mcnemar_exact, paired_counts, percentile, wilson_interval


def test_mcnemar_known_values():
    assert mcnemar_exact(1, 9) == pytest.approx(0.021484375)
    assert mcnemar_exact(5, 5) == 1.0
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(0, 10) == pytest.approx(2 / 1024)


def test_wilson_63_of_102():
    lo, hi = wilson_interval(63, 102)
    assert lo == pytest.approx(0.5203, abs=1e-3)
    assert hi == pytest.approx(0.7058, abs=1e-3)
    assert wilson_interval(0, 0) == (0.0, 1.0)
    assert wilson_interval(10, 10)[1] == 1.0


def test_percentile():
    assert percentile([1, 2, 3, 4], 50) == 2.5
    assert percentile([5], 95) == 5
    assert percentile([0, 10], 95) == pytest.approx(9.5)
    with pytest.raises(ValueError):
        percentile([], 50)


def test_paired_counts_matches_by_id():
    a = [
        {"id": "1", "grade": "correct"},
        {"id": "2", "grade": "correct"},
        {"id": "3", "grade": "incorrect"},
        {"id": "4", "grade": "refused"},
        {"id": "9", "grade": "correct"},
    ]
    b = [
        {"id": "4", "grade": "incorrect"},
        {"id": "3", "grade": "correct"},
        {"id": "2", "grade": "incorrect"},
        {"id": "1", "grade": "correct"},
    ]
    assert paired_counts(a, b) == (1, 1, 1, 1)
