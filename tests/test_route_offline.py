import importlib.util
import sys
from pathlib import Path

ro_spec = importlib.util.spec_from_file_location(
    "route_offline", Path(__file__).resolve().parents[1] / "scripts" / "route_offline.py"
)
ro = importlib.util.module_from_spec(ro_spec)
sys.modules["route_offline"] = ro
ro_spec.loader.exec_module(ro)


def row(i, grade, pred="", usd=0.0):
    return {"id": i, "grade": grade, "pred": pred, "usd": usd}


def test_routing_rules_by_hand():
    local = {
        "1": row("1", "correct", "$5"),
        "2": row("2", "refused"),
        "3": row("3", "incorrect", "$9"),
        "4": row("4", "correct", "$7"),
    }
    haiku = {
        "1": row("1", "correct", "$5", 0.01),
        "2": row("2", "correct", "$3", 0.01),
        "3": row("3", "correct", "$4", 0.01),
        "4": row("4", "refused", usd=0.01),
    }
    sonnet = {i: row(i, "correct", usd=0.1) for i in "1234"}
    opus = {i: row(i, "correct", usd=1.0) for i in "1234"}
    res = ro.route(local, haiku, sonnet, opus)
    r1, r2 = res["rule1"], res["rule2"]
    # rule 1: only question 2 (local refused) goes to Sonnet
    assert (r1["n"], r1["passed_on_%"], r1["correct_%"], r1["wrong_%"]) == (4, 25.0, 75.0, 25.0)
    assert r1["api_usd_per_1000"] == 25.0  # 0.1 / 4 * 1000
    # rule 2: q1 agrees -> local; q2, q3, q4 -> Opus
    assert (r2["passed_on_%"], r2["correct_%"]) == (75.0, 100.0)
    assert r2["api_usd_per_1000"] == 1000 * (0.04 + 3.0) / 4


def test_figures_agree():
    assert ro.figures_agree("Net margin was 12.5% in FY2022.", "The ratio is 0.125")
    assert ro.figures_agree("Capex: $1,577 million", "That is $1.577 billion (FY2021)")
    # the answer with fewer figures must be contained in the other
    assert ro.figures_agree("Revenue $500 million", "Revenue $500 million, up from $450 million")
    assert not ro.figures_agree("It is $1,577 million", "It is $900 million")
    assert not ro.figures_agree("Cannot say", "It is $900 million")
    assert not ro.figures_agree("In 2022 it was unclear", "In 2021 it was unclear")
