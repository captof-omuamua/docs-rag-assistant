"""The quality gate: passes on the mini recording, fails when it should. CPU only."""

import importlib.util
import json
import shutil
import sys
from pathlib import Path

import pytest

from docs_rag import answer as answer_mod
from docs_rag.retrieve import Hit

ROOT = Path(__file__).resolve().parents[1]
MINI = ROOT / "tests" / "fixtures" / "mini"


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


gate = load_script("gate")


def copy_mini(tmp_path) -> Path:
    dst = tmp_path / "rec"
    shutil.copytree(MINI, dst)
    return dst


def edit_calls(rec: Path, fn) -> None:
    rows = gate.read_jsonl(rec / "calls.jsonl")
    for r in rows:
        fn(r)
    gate.write_jsonl(rec / "calls.jsonl", rows)


def test_mini_recording_passes(tmp_path):
    assert gate.main(["--replay", str(MINI)]) == 0


def test_replay_exercises_plan_and_retry(tmp_path):
    q = gate.read_jsonl(MINI / "questions.jsonl")
    calls = {c["id"]: c for c in gate.read_jsonl(MINI / "calls.jsonl")}
    ans, rp = gate.run_one_replay(q[5]["question"], calls[q[5]["id"]], "plan+retry")
    assert ans.refused and "retry" in rp.replies and ans.plan[-1].startswith("(retry)")


def test_fails_when_two_answers_become_wrong(tmp_path, capsys):
    rec = copy_mini(tmp_path)

    def wrong(r):
        if r["id"] in ("mini_01", "mini_03"):
            r["replies"]["answer"]["data"]["answer"] = "The figure was 99 million USD."

    edit_calls(rec, wrong)
    assert gate.main(["--replay", str(rec)]) == 1
    assert "2 correct answers lost" in capsys.readouterr().out


def test_one_wrong_answer_alone_is_tolerated(tmp_path):
    rec = copy_mini(tmp_path)

    def wrong(r):
        if r["id"] == "mini_01":
            r["replies"]["answer"]["data"]["answer"] = "99"

    edit_calls(rec, wrong)
    result = gate.run_replay(rec)
    assert result["metrics"]["lost"] == 1
    assert not any("lost (limit" in v for v in result["violations"])


def test_gate_catches_fake_quote_even_if_quote_found_is_broken(tmp_path, monkeypatch):
    rec = copy_mini(tmp_path)

    def fake_quote(r):
        if r["id"] == "mini_01":
            r["replies"]["answer"]["data"]["facts"][0]["quote"] = "Net sales | 9,999"

    edit_calls(rec, fake_quote)
    # Without the patch the pipeline itself drops the quote, so the answer turns into a refusal.
    assert gate.run_replay(rec)["violations"]
    # With the checker broken, the pipeline shows the bad citation; the gate must still object.
    monkeypatch.setattr(answer_mod, "quote_found", lambda q, s: True)
    violations = gate.run_replay(rec)["violations"]
    assert any("citation quote not found" in v for v in violations)


def test_cost_and_speed_limits(tmp_path):
    rec = copy_mini(tmp_path)
    base = json.loads((rec / "baseline.json").read_text())
    base["mean_usd"] /= 1.25  # current cost is 25% above this baseline
    (rec / "baseline.json").write_text(json.dumps(base))
    assert any("mean cost" in v for v in gate.run_replay(rec)["violations"])
    base = json.loads((MINI / "baseline.json").read_text())
    base["p95_seconds"] /= 1.4
    (rec / "baseline.json").write_text(json.dumps(base))
    assert any("p95 seconds" in v for v in gate.run_replay(rec)["violations"])


def test_missing_recorded_call_is_a_violation(tmp_path):
    rec = copy_mini(tmp_path)
    edit_calls(rec, lambda r: r["replies"].pop("plan") if r["id"] == "mini_02" else None)
    assert any("mini_02" in v and "not in the recording" in v
               for v in gate.run_replay(rec)["violations"])


def test_record_then_replay_roundtrip(tmp_path, monkeypatch):
    """Capture wrappers record real pipeline calls made through fakes; replay then passes."""
    mini_calls = {c["id"]: c for c in gate.read_jsonl(MINI / "calls.jsonl")}
    mini_q = gate.read_jsonl(MINI / "questions.jsonl")
    by_question = {q["question"]: mini_calls[q["id"]] for q in mini_q}
    state = {}

    def fake_search(client, coll, query, *a, **k):
        state["call"], state["answers"], state["more"] = by_question[query], 0, 1
        return [gate.hit_from_dict(h) for h in state["call"]["searches"][0]]

    def fake_rerank(query, hits, model, k):
        return hits[:k]

    def fake_more(client, anchor, queries, rerank_model, per_query=2, **kw):
        i = state["more"]
        state["more"] += 1
        return [gate.hit_from_dict(h) for h in state["call"]["searches"][i]]

    def fake_chat(system, user, schema, *a, **k):
        if schema == answer_mod.PLAN_SCHEMA:
            r = state["call"]["replies"]["plan"]
        else:
            r = state["call"]["replies"]["answer" if state["answers"] == 0 else "retry"]
            state["answers"] += 1
        return gate.fake_reply(r["data"], r["usd"], r["seconds"])

    for name, fn in [("search", fake_search), ("rerank", fake_rerank),
                     ("search_more", fake_more), ("chat", fake_chat),
                     ("_count_tokens", lambda t: len(t.split()))]:
        monkeypatch.setattr(answer_mod, name, fn)
    qs = [{"id": q["id"], "question": q["question"], "gold": q["gold"]} for q in mini_q]
    out = tmp_path / "recorded"
    run = lambda text: answer_mod.answer(text, object(), strategy="plan+retry")  # noqa: E731
    base = gate.record_questions(qs, run, out, "plan+retry")
    assert base["mean_usd"] > 0
    monkeypatch.undo()  # replay installs its own replacements
    assert gate.run_replay(out)["violations"] == []


def test_live_comparison_rules():
    def row(pred, usd=0.01, secs=2.0, correct=True):
        return {"pred": pred, "gold": "100", "usd": usd, "seconds": secs, "correct": correct}

    base = {"answers": {f"q{i}": {"pred": "100", "gold": "100", "usd": 0.01, "seconds": 2.0,
                                  "correct": True} for i in range(4)}}
    same = {f"q{i}": row("It is 100") for i in range(4)}
    assert gate.compare_live(same, base)["violations"] == []
    one_lost = {**same, "q0": row("It is 7")}
    assert gate.compare_live(one_lost, base)["violations"] == []
    two_lost = {**one_lost, "q1": row("It is 7")}
    assert "2 baseline-correct" in gate.compare_live(two_lost, base)["violations"][0]
    pricey = {k: row("100", usd=0.0125) for k in same}
    assert any("cost" in v for v in gate.compare_live(pricey, base)["violations"])
    slow = {k: row("100", secs=2.7) for k in same}
    assert any("p95" in v for v in gate.compare_live(slow, base)["violations"])


def test_live_ids_are_first_20_sorted_dev_ids():
    ids = json.loads((ROOT / "eval" / "gate_live_ids.json").read_text())
    dev = json.loads((ROOT / "eval" / "splits.json").read_text())["dev"]
    assert ids == sorted(dev)[:20]


def test_p95_nearest_rank():
    assert gate.p95([1, 2, 3, 4, 100]) == 100
    assert gate.p95(list(range(1, 101))) == 95
    assert gate.p95([]) == 0.0


@pytest.mark.parametrize("h", [Hit("c", "d", [1], "t", "ctx", 0.5)])
def test_hit_roundtrip(h):
    assert gate.hit_from_dict(gate.hit_to_dict(h)) == h


def _fake_pipeline(monkeypatch, hits, extra, replies, count):
    """Fake search/rerank/search_more/chat/_count_tokens around a tiny scripted run.

    replies: {"plan": data, "answer": data, "retry": data or Exception}.
    """
    state = {"answers": 0}

    def chat(system, user, schema, *a, **k):
        if schema == answer_mod.PLAN_SCHEMA:
            r = replies["plan"]
        else:
            r = replies["answer" if state["answers"] == 0 else "retry"]
            state["answers"] += 1
        if isinstance(r, Exception):
            raise r
        return gate.fake_reply(r, 0.001, 1.0)

    for name, fn in [("search", lambda *a, **k: list(hits)),
                     ("rerank", lambda q, h, m, k: list(h)[:k]),
                     ("search_more", lambda *a, **k: list(extra)),
                     ("chat", chat), ("_count_tokens", count)]:
        monkeypatch.setattr(answer_mod, name, fn)


def _hit(cid, text):
    return Hit(cid, "Doc", [1], text, text, 0.9)


def test_token_counts_decide_the_context_and_replay_matches(tmp_path, monkeypatch):
    """The bug: guessed token counts changed which passages fit, shifting source numbers."""
    a, b, c = _hit("a", "Revenue | 10"), _hit("b", "Costs | 4"), _hit("c", "Profit | 6")
    # Each passage "costs" 2,500 tokens whatever its text length: only one fits in 4,000.
    count = lambda t: 2500  # noqa: E731
    ok = {"facts": [{"source": 1, "quote": "Revenue | 10"}], "calculation": "",
          "answer": "Revenue was 10.", "answerable": True, "missing": []}
    _fake_pipeline(monkeypatch, [a, b, c], [], {"plan": {"queries": []}, "answer": ok}, count)
    qs = [{"id": "q", "question": "Revenue?", "gold": "10"}]
    run = lambda t: answer_mod.answer(t, object(), strategy="plan+retry")  # noqa: E731
    gate.record_questions(qs, run, tmp_path, "plan+retry")
    monkeypatch.undo()
    call = gate.read_jsonl(tmp_path / "calls.jsonl")[0]
    ans, _ = gate.run_one_replay("Revenue?", call, "plan+retry")
    assert len(ans.sources) == 1  # the budget dropped two hits, as when recording
    assert gate.run_replay(tmp_path)["violations"] == []


def test_failed_retry_call_is_recorded_and_replayed(tmp_path, monkeypatch):
    from docs_rag.llm import LLMError

    a = _hit("a", "Revenue | 10")
    no = {"facts": [], "calculation": "", "answer": "?", "answerable": False,
          "missing": ["costs"]}
    failure = LLMError("cut_off")
    _fake_pipeline(monkeypatch, [a], [], {"plan": {"queries": []}, "answer": no, "retry": failure},
                   lambda t: 5)
    qs = [{"id": "q", "question": "Costs?", "gold": "4"}]
    run = lambda t: answer_mod.answer(t, object(), strategy="plan+retry")  # noqa: E731
    gate.record_questions(qs, run, tmp_path, "plan+retry")
    monkeypatch.undo()
    assert gate.read_jsonl(tmp_path / "calls.jsonl")[0]["replies"]["retry"]["error"] == "cut_off"
    assert gate.run_replay(tmp_path)["violations"] == []


def test_changed_prompt_is_reported_not_silently_passed(monkeypatch, capsys):
    """A changed prompt has no recording, so the gate fails and says so."""
    monkeypatch.setattr(answer_mod, "SYSTEM", answer_mod.SYSTEM + "\nBe brief.")
    assert gate.main(["--replay", str(MINI)]) == 1
    out = capsys.readouterr().out
    assert "replay diverged at mini_01/answer: prompt differs" in out
