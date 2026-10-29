from docs_rag.grade import numeric_match


def test_exact_and_rounded():
    assert numeric_match("Capex was $1,577 million.", "$1577.00")
    assert numeric_match("about 8.74 billion", "$8.70")  # within 1%


def test_percent_vs_ratio_and_millions_vs_billions():
    assert numeric_match("1.9%", "0.019")
    assert numeric_match("$1.577 billion", "$1577.00")


def test_wrong_number():
    assert not numeric_match("$1,373 million", "$1577.00")


def test_long_text_answers_and_years_go_to_the_judge():
    gold = "No. The quick ratio fell in FY2022 because inventories rose sharply."
    assert not numeric_match("Yes, it improved in FY2022.", gold)
    assert not numeric_match("In 2022", "2022")
