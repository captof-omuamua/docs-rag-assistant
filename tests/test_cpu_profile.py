"""CPU profile: settings defaults, reranker bypass, device dtype, k-selection rule."""

import importlib.util
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")  # heavy `ml` extra, not installed in CI

from docs_rag import answer as ans_mod  # noqa: E402
from docs_rag.config import Settings  # noqa: E402
from docs_rag.models import dtype_for  # noqa: E402
from docs_rag.retrieve import Hit, rerank  # noqa: E402

spec = importlib.util.spec_from_file_location(
    "eval_cpu_profile", Path(__file__).parents[1] / "scripts" / "eval_cpu_profile.py"
)
prof = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prof)


def hit(i, score=0.5):
    return Hit(f"d:{i}", "d", [1], "t", "t" * 10, score)


def test_new_settings_default_to_todays_values():
    s = Settings(_env_file=None)
    assert (s.device, s.top_k, s.context_tokens) == ("cuda", 5, 4000)
    assert s.rerank_model == "Qwen/Qwen3-Reranker-0.6B"


def test_dtype_follows_device():
    assert dtype_for("cuda") == torch.float16
    assert dtype_for("cpu") == torch.float32


@pytest.mark.parametrize("model", ["", None])
def test_no_reranker_keeps_search_order_and_k(model):
    hits = [hit(i, score=1 - i / 10) for i in range(8)]
    out = rerank("q", hits, model, 3)  # would fail if it tried to load a model
    assert [h.chunk_id for h in out] == ["d:0", "d:1", "d:2"] and out[0].score == 1.0


def patch_search(monkeypatch, seen):
    monkeypatch.setattr(ans_mod, "search", lambda *a, **k: [hit(i) for i in range(20)])

    def fake_rerank(q, hits, model, k):
        seen["rerank_model"], seen["k"] = model, k
        return hits[:k]

    monkeypatch.setattr(ans_mod, "rerank", fake_rerank)
    monkeypatch.setattr(ans_mod, "_count_tokens", lambda t: 10)


def test_answer_uses_settings_top_k_and_context_tokens(monkeypatch):
    seen, budgets = {}, []
    patch_search(monkeypatch, seen)
    monkeypatch.setattr(ans_mod.settings, "top_k", 7)
    monkeypatch.setattr(ans_mod.settings, "context_tokens", 35)
    monkeypatch.setattr(
        ans_mod,
        "generate",
        lambda q, hits, *a, **k: budgets.append(hits) or ans_mod.Answer("x", True, "r"),
    )
    monkeypatch.setattr(ans_mod, "plan_queries", lambda *a, **k: [])
    ans_mod.answer("Q?", client=object(), strategy="plan")
    assert seen["k"] == 7
    assert len(budgets[0]) == 3  # 35-token budget / 10 tokens per passage


def test_empty_reranker_name_is_not_replaced_by_a_default(monkeypatch):
    seen = {}
    patch_search(monkeypatch, seen)
    monkeypatch.setattr(ans_mod, "generate", lambda *a, **k: ans_mod.Answer("x", True, "r"))
    ans_mod.answer("Q?", client=object(), rerank_model="")
    assert seen["rerank_model"] == ""
    ans_mod.answer("Q?", client=object())
    assert seen["rerank_model"] == ans_mod.settings.rerank_model


def test_search_more_without_reranker_takes_top_hits_by_search_score(monkeypatch):
    monkeypatch.setattr(ans_mod, "search", lambda *a, **k: [hit(i) for i in range(20)])
    out = ans_mod.search_more(object(), [hit(0)], ["q1"], "", per_query=2)
    assert [h.chunk_id for h in out] == ["d:0", "d:1"]


def test_k_rule_smallest_k_within_tolerance_else_largest():
    ref = 0.688
    assert prof.choose_k({5: 0.60, 10: 0.668, 15: 0.70}, ref) == 10  # exact tie counts
    assert prof.choose_k({5: 0.67, 10: 0.69, 15: 0.70}, ref) == 5
    assert prof.choose_k({5: 0.50, 10: 0.60, 15: 0.64}, ref) == 15  # none reaches: 15


def test_context_tokens_rounds_up_to_1000_and_caps():
    assert prof.propose_context_tokens(4001) == 5000
    assert prof.propose_context_tokens(4000) == 4000
    assert prof.propose_context_tokens(30000) == 16000
    assert prof.percentile_95(list(range(1, 101))) == 95
