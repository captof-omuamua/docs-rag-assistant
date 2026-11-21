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


# ---- generate / prepare / finish with a fake chat() (no network, no GPU) ----
import pytest  # noqa: E402

from docs_rag import answer as ans_mod  # noqa: E402
from docs_rag.llm import LLMError, Reply  # noqa: E402

SRC = Hit("d:1", "3M_2018_10K", [60], "t", "| Net revenue | 4,625 | 4,110 |", 0.9)


def fake_chat_factory(data=None, error=None, calls=None):
    def fake(system, user, schema, provider=None, model=None, max_tokens=1024, **kw):
        if calls is not None:
            calls.append({"provider": provider, "max_tokens": max_tokens, "kw": kw, "user": user})
        if error:
            raise error
        return Reply(data, 100, 20, 0.5, 0.01)

    return fake


GOOD = {
    "facts": [{"source": 1, "quote": "Net revenue | 4,625"}],
    "calculation": "",
    "answer": "4,625",
    "answerable": True,
    "missing": [],
}


def test_prepare_returns_system_and_prompt():
    system, user = ans_mod.prepare("Q?", [SRC])
    assert system == ans_mod.SYSTEM
    assert user == build_prompt("Q?", [SRC])


def test_finish_accepts_verified_quote():
    a = ans_mod.finish(GOOD, [SRC], cost_usd=0.02, seconds=1.5)
    assert not a.refused and a.reason == "answered" and a.text == "4,625"
    assert a.citations[0].doc_name == "3M_2018_10K" and a.cost_usd == 0.02


def test_finish_rejects_fabricated_figure():
    bad = {**GOOD, "facts": [{"source": 1, "quote": "Net revenue | 9,999"}]}
    a = ans_mod.finish(bad, [SRC])
    assert a.refused and a.reason == "no_verified_quote"


def test_finish_refuses_when_not_answerable():
    a = ans_mod.finish({**GOOD, "answerable": False}, [SRC])
    assert a.refused and a.reason == "model_unanswerable"


def test_generate_turns_llm_error_into_refusal(monkeypatch):
    monkeypatch.setattr(ans_mod, "chat", fake_chat_factory(error=LLMError("cut_off")))
    a = ans_mod.generate("Q?", [SRC], "anthropic", "claude-haiku-5-5")
    assert a.refused and a.reason == "llm_error" and a.errors == ["cut_off"] and a.n_calls == 1


def test_plan_queries_returns_empty_on_llm_error_and_records_kind(monkeypatch):
    monkeypatch.setattr(ans_mod, "chat", fake_chat_factory(error=LLMError("invalid_json")))
    tally = ans_mod._Tally()
    assert ans_mod.plan_queries("Q?", "vllm", "m", tally=tally) == []
    assert tally.errors == ["invalid_json"]


def test_generate_fills_counts_and_timings(monkeypatch):
    monkeypatch.setattr(ans_mod, "chat", fake_chat_factory(GOOD))
    a = ans_mod.generate("Q?", [SRC], "vllm", "m")
    assert (a.n_calls, a.in_tokens, a.out_tokens, a.cost_usd) == (1, 100, 20, 0.01)
    assert set(a.timings) == {"read", "check"}


def test_vllm_path_keeps_v1_limits_and_sends_no_effort(monkeypatch):
    calls = []
    monkeypatch.setattr(ans_mod, "chat", fake_chat_factory(GOOD | {"queries": ["x"]}, calls=calls))
    ans_mod.plan_queries("Q?", "vllm", "m")
    ans_mod.generate("Q?", [SRC], "vllm", "m", effort="high", timed=True)
    assert [c["max_tokens"] for c in calls] == [200, 1024]
    assert all(c["kw"] == {} for c in calls)  # effort/timed are Claude-only


def test_anthropic_path_uses_large_limits_and_passes_effort(monkeypatch):
    calls = []
    monkeypatch.setattr(ans_mod, "chat", fake_chat_factory(GOOD | {"queries": ["x"]}, calls=calls))
    ans_mod.plan_queries("Q?", "anthropic", "m", effort="low", timed=True)
    ans_mod.generate("Q?", [SRC], "anthropic", "m", effort="low", timed=True)
    assert [c["max_tokens"] for c in calls] == [2000, 8000]
    assert all(c["kw"] == {"effort": "low", "timed": True} for c in calls)


def test_answer_sums_cost_over_plan_and_answer(monkeypatch):
    monkeypatch.setattr(ans_mod, "search", lambda *a, **k: [SRC])
    monkeypatch.setattr(ans_mod, "rerank", lambda q, hits, m, k: hits[:k])
    monkeypatch.setattr(ans_mod, "_count_tokens", len)
    monkeypatch.setattr(ans_mod, "chat", fake_chat_factory(GOOD | {"queries": ["net revenue"]}))
    a = ans_mod.answer("Q?", client=object(), provider="vllm", model="m", strategy="plan")
    assert a.n_calls == 2 and a.in_tokens == 200 and a.cost_usd == pytest.approx(0.02)
    assert a.timings["search"] >= 0 and set(a.timings) >= {"search", "rerank", "plan", "read"}
    assert not a.refused


def test_failed_call_is_still_paid_for(monkeypatch):
    err = LLMError("cut_off")
    err.usd, err.info = 0.05, {"in": 500, "out": 8000}
    monkeypatch.setattr(ans_mod, "chat", fake_chat_factory(error=err))
    a = ans_mod.generate("Q?", [SRC], "anthropic", "m")
    assert (a.cost_usd, a.in_tokens, a.out_tokens, a.n_calls) == (0.05, 500, 8000, 1)
    t = ans_mod._Tally()
    ans_mod.plan_queries("Q?", "anthropic", "m", tally=t)
    assert (t.cost_usd, t.in_tokens, t.out_tokens, t.n_calls) == (0.05, 500, 8000, 1)
