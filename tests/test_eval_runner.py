"""Pure parts of scripts/eval_answers.py: run names, code hash, rows, --limit, resuming."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

from docs_rag.answer import Answer, Citation
from docs_rag.llm import LLMError
from docs_rag.retrieve import Hit

spec = importlib.util.spec_from_file_location(
    "eval_answers", Path(__file__).parents[1] / "scripts" / "eval_answers.py"
)
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)

RR = "BAAI/bge-reranker-v2-m3"


def q(i):
    return SimpleNamespace(
        id=i, question=f"q{i}", answer="a", question_type="metrics", company="3M", doc_name="d"
    )


def test_claude_run_names():
    n = lambda m, **k: ev.run_name("test", "shared", "dense", RR, "anthropic", m, **k)  # noqa: E731
    assert n("claude-haiku-5-5") == "test_shared_haiku55"
    assert n("claude-sonnet-5-5", unanswerable=True) == "test_shared_unans_sonnet55"
    assert n("claude-opus-5-5", oracle=True) == "test_oracle_opus55"
    assert (
        ev.run_name("dev", "single", "dense", RR, "anthropic", "claude-haiku-5-5")
        == "dev_single_haiku55"
    )


def test_other_providers_keep_v1_name():
    name = ev.run_name("dev", "shared", "dense", RR, "vllm", "org/gemma-x", oracle=True)
    assert name == "dev_shared_dense_bge-reranker-v2-m3_gemma-x_oracle"


def test_code_hash_is_the_shared_provenance_hash():
    from docs_rag import provenance

    assert ev.code_hash is provenance.code_hash and len(provenance.code_hash()) == 64


def test_row_has_v1_and_v2_fields():
    ans = Answer(
        "4,625", False, "answered", [Citation(1, "d", [60], "quote")],
        sources=[Hit("d:1", "d", [60], "t", "c", 0.9)], top_score=0.91234,
        cost_usd=0.03, n_calls=2, in_tokens=300, out_tokens=40, errors=["cut_off"],
        timings={"read": 1.0},
    )  # fmt: skip
    row = ev.make_row(
        q("x"), ans, 2.345, run="r", model="m", effort="medium", unanswerable=False, chash="h"
    )
    v1 = {"id", "question", "gold", "question_type", "unanswerable", "pred", "refused", "reason",
          "top_score", "citations", "raw", "retrieved", "plan", "cost_usd", "seconds",
          "wall_s"}  # fmt: skip
    v2 = {"run", "model", "effort", "strategy", "timed", "n_calls", "in_tokens",
          "out_tokens", "usd", "errors", "timings", "code_hash"}  # fmt: skip
    assert set(row) == v1 | v2
    assert row["usd"] == row["cost_usd"] == 0.03 and row["top_score"] == 0.9123
    json.dumps(row)  # must be serialisable


def test_limit_takes_first_n_by_id():
    qs = [q("c"), q("a"), q("b"), q("z")]
    assert [x.id for x in ev.pick_questions(qs, {"a", "b", "c"}, 2)] == ["a", "b"]
    # no limit: the file's own order, as in v1
    assert [x.id for x in ev.pick_questions(qs, {"a", "b", "c"}, None)] == ["c", "a", "b"]


def test_resume_skips_done_ids_and_threads_write_whole_lines(tmp_path):
    out = tmp_path / "run.jsonl"
    out.write_text(json.dumps({"id": "a"}) + "\n")
    seen = []

    def process(question):
        seen.append(question.id)
        return {"id": question.id, "reason": "answered", "pred": "p"}

    failed, code = ev.run_questions(
        [q("a"), q("b"), q("c")], out, process, workers=4, log=lambda s: None
    )
    assert (failed, code) == (0, 0) and sorted(seen) == ["b", "c"]
    ids = [json.loads(line)["id"] for line in out.read_text().splitlines()]
    assert sorted(ids) == ["a", "b", "c"]


def test_a_crashing_question_is_not_saved_and_is_counted(tmp_path):
    out = tmp_path / "run.jsonl"

    def process(question):
        if question.id == "b":
            raise RuntimeError("boom")
        return {"id": question.id, "reason": "answered", "pred": "p"}

    failed, code = ev.run_questions([q("a"), q("b")], out, process, workers=1, log=lambda s: None)
    assert (failed, code) == (1, 0) and ev.done_ids(out) == {"a"}


# ---- scripts/batch_oracle.py: pure functions only ----
spec2 = importlib.util.spec_from_file_location(
    "batch_oracle", Path(__file__).parents[1] / "scripts" / "batch_oracle.py"
)
bo = importlib.util.module_from_spec(spec2)
spec2.loader.exec_module(bo)

HIT = Hit("d:1", "d", [60], "t", "| Net revenue | 4,625 |", 0.9)
GOOD_JSON = {
    "facts": [{"source": 1, "quote": "Net revenue | 4,625"}],
    "calculation": "",
    "answer": "4,625",
    "answerable": True,
    "missing": [],
}


def message(text, stop="end_turn"):
    usage = SimpleNamespace(input_tokens=1000, output_tokens=200)
    block = SimpleNamespace(type="text", text=text)
    return SimpleNamespace(usage=usage, model="m", stop_reason=stop, content=[block])


def test_batch_request_uses_question_id_and_live_settings():
    r = bo.build_request(q("x"), [HIT], "claude-haiku-5-5", "medium")
    assert r["custom_id"] == "x"
    assert r["params"]["max_tokens"] == 8000
    assert r["params"]["output_config"]["effort"] == "medium"
    assert "Question: q" in r["params"]["messages"][0]["content"]


def test_hits_round_trip(tmp_path):
    bo.save_hits(tmp_path / "h.jsonl", {"x": [HIT]})
    assert bo.load_hits(tmp_path / "h.jsonl")["x"] == [HIT]


def test_batch_result_becomes_checked_answer_at_half_price():
    ok = SimpleNamespace(type="succeeded", message=message(json.dumps(GOOD_JSON)))
    a, _ = bo.answer_from_result(ok, [HIT], "claude-haiku-5-5")
    assert not a.refused and a.in_tokens == 1000
    assert a.cost_usd == (1000 * 0.10 + 200 * 0.50) / 1e6 / 2


def test_failed_batch_entries_become_llm_error_refusals():
    for res, kind in [
        (SimpleNamespace(type="expired"), "batch_expired"),
        (SimpleNamespace(type="errored"), "batch_errored"),
        (None, "batch_missing"),
        (SimpleNamespace(type="succeeded", message=message("{", "end_turn")), "invalid_json"),
        (SimpleNamespace(type="succeeded", message=message("", "max_tokens")), "cut_off"),
    ]:
        a, _ = bo.answer_from_result(res, [HIT], "claude-haiku-5-5")
        assert a.refused and a.reason == "llm_error" and a.errors == [kind]


def test_find_batch_takes_newest_entry():
    b = [{"run": "r", "batch_id": "1"}, {"run": "r", "batch_id": "2"}]
    assert bo.find_batch(b, "r")["batch_id"] == "2"
    assert bo.oracle_run_name("dev", "claude-opus-5-5") == "dev_oracle_opus55_batch"
    assert bo.oracle_run_name("dev", "claude-haiku-5-5", 5) == "dev_oracle_haiku55_batch_n5"


def test_resume_refuses_other_settings(tmp_path):
    import pytest

    out = tmp_path / "r.jsonl"
    first = {"strategy": "plan+retry", "model": "m", "effort": "medium", "code_hash": "h",
             "timed": False}  # fmt: skip
    out.write_text(json.dumps(first) + "\n")
    ok = ("plan+retry", "m", "medium", "h", False)
    ev.check_resume(out, *ok)  # same settings: fine
    for i, other in enumerate(("single", "x", "low", "h2", True)):
        args = list(ok)
        args[i] = other
        with pytest.raises(SystemExit):
            ev.check_resume(out, *args)
    ev.check_resume(tmp_path / "new.jsonl", "single", "m", None, "h", False)  # no file: fine


def llm_row(i, kind):
    return {"id": i, "reason": "llm_error", "pred": "", "errors": [kind]}


def test_infra_failures_are_not_saved_and_model_outcomes_are(tmp_path):
    out = tmp_path / "r.jsonl"
    kinds = {"a": "cut_off", "b": "rate_limit", "c": "invalid_json"}
    failed, code = ev.run_questions(
        [q(i) for i in kinds], out, lambda x: llm_row(x.id, kinds[x.id]), 1, log=lambda s: None
    )
    assert (failed, code) == (1, 0) and ev.done_ids(out) == {"a", "c"}


def test_five_infra_failures_in_a_row_stop_the_run_with_6(tmp_path):
    out = tmp_path / "r.jsonl"
    seen = []

    def process(x):
        seen.append(x.id)
        return llm_row(x.id, "connection")

    failed, code = ev.run_questions(
        [q(str(i)) for i in range(9)], out, process, 1, log=lambda s: None
    )
    assert code == 6 and failed == 5 and len(seen) == 5 and not out.read_text()


def test_fatal_error_stops_the_run_with_7(tmp_path):
    out = tmp_path / "r.jsonl"
    seen = []

    def process(x):
        seen.append(x.id)
        raise ev.LLMFatal("auth")

    failed, code = ev.run_questions(
        [q(str(i)) for i in range(5)], out, process, 1, log=lambda s: None
    )
    assert code == 7 and seen == ["0"]


def test_test_split_submit_needs_matching_freeze(tmp_path):
    import pytest

    with pytest.raises(SystemExit):  # no freeze.json
        bo.check_freeze(tmp_path, "h")
    (tmp_path / "reports" / "v2").mkdir(parents=True)
    (tmp_path / "reports" / "v2" / "freeze.json").write_text('{"code_hash": "h"}')
    bo.check_freeze(tmp_path, "h")
    with pytest.raises(SystemExit):
        bo.check_freeze(tmp_path, "other")


def test_collect_stamps_submit_hash_logs_every_result_and_costs_a_refusal():
    qs = [q("x"), q("y")]
    hits = {"x": [HIT], "y": [HIT]}
    refusal = LLMError("refusal", info={"in": 1000, "out": 200, "stop_reason": "refusal"})
    results = {"x": SimpleNamespace(type="succeeded", message=message(json.dumps(GOOD_JSON)))}
    # y: no entry -> batch_missing; patch parse for a refusal result below
    entry = {"run": "dev_oracle_haiku55_batch", "model": "claude-haiku-5-5", "effort": "medium"}
    logged = []
    rows = bo.build_rows(qs, hits, results, entry, "SUBMITHASH", logged.append)
    assert {r["code_hash"] for r in rows} == {"SUBMITHASH"}
    keys = ("qid", "batch", "step", "attempt")
    assert [tuple(e[k] for k in keys) for e in logged] == [
        ("x", True, "answer", 1),
        ("y", True, "answer", 1),
    ]
    assert logged[0]["usd"] == rows[0]["usd"] > 0 and logged[1]["error"] == "batch_missing"
    # a refusal still costs its tokens, at batch price
    a = bo.failed_answer([HIT], refusal.kind, refusal.info, "claude-haiku-5-5")
    assert a.cost_usd == (1000 * 0.10 + 200 * 0.50) / 1e6 / 2 and a.in_tokens == 1000


def test_planning_failure_row_is_not_saved_on_claude_but_saved_locally(tmp_path):
    def process(x):  # answered, but the planning call hit a rate limit
        return {"id": x.id, "reason": "answered", "pred": "p", "errors": ["rate_limit"]}

    quiet = {"log": lambda s: None}
    out = tmp_path / "claude.jsonl"
    assert ev.run_questions([q("a")], out, process, 1, **quiet) == (1, 0)
    assert ev.done_ids(out) == set()
    out = tmp_path / "local.jsonl"
    assert ev.run_questions([q("a")], out, process, 1, skip_infra=False, **quiet) == (0, 0)
    assert ev.done_ids(out) == {"a"}


def test_cut_off_is_saved_on_both_paths(tmp_path):
    def process(x):
        return {"id": x.id, "reason": "answered", "pred": "p", "errors": ["cut_off"]}

    for skip in (True, False):
        out = tmp_path / f"{skip}.jsonl"
        ev.run_questions([q("a")], out, process, 1, skip_infra=skip, log=lambda s: None)
        assert ev.done_ids(out) == {"a"}
