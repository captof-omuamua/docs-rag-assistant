from docs_rag.answer import build_prompt, quote_found
from docs_rag.retrieve import Hit


def test_quote_survives_table_padding_and_case():
    table = "| Purchases of property, plant and equipment (PP&E)   | $ (1,577) | $ (1,373) |"
    assert quote_found("Purchases of property, plant and equipment (PP&E) | $ (1,577)", table)


def test_made_up_quote_is_rejected():
    assert not quote_found("Capital expenditure was $2,000 million", "PP&E purchases (1,577)")


def test_prompt_numbers_sources_and_marks_them_as_data():
    h = Hit("d:0", "3M_2018_10K", [60], "text", "3M 10-K 2018\ntext", 0.9)
    p = build_prompt("What was capex?", [h])
    assert '<source id="1" document="3M_2018_10K" pages="60">' in p
    assert p.endswith("Question: What was capex?")


def test_stitched_table_quote_is_accepted_but_wrong_figure_is_not():
    row = "| Net revenue                     | 4,625     | 4,110 |"
    assert quote_found("Net revenue: 4,625", row)
    assert not quote_found("Net revenue: 4,900", row)


def test_fit_budget_keeps_order_skips_duplicates_and_overflow():
    from docs_rag.answer import fit_budget

    def hit(i, size):
        return Hit(f"d:{i}", "d", [1], "x" * size, "x" * size, 1.0)

    hits = [hit(0, 30), hit(1, 50), hit(0, 30), hit(2, 10), hit(3, 15)]
    kept = fit_budget(hits, count_tokens=len, budget=100)
    assert [h.chunk_id for h in kept] == ["d:0", "d:1", "d:2"]  # d:3 would overflow (105)
