"""Tests for scripts/gen_training_questions.py: fakes only, no network, no Qdrant, no API."""

import importlib.util
import json
import re
import sys
import uuid
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "gen_training_questions.py"
spec = importlib.util.spec_from_file_location("gen_training_questions", SCRIPT)
g = importlib.util.module_from_spec(spec)
sys.modules["gen_training_questions"] = g
spec.loader.exec_module(g)

MODEL = "claude-haiku-5-5"


def passage(i, n=300):
    return {"point_id": i, "doc_name": f"ACME_2022_10K_{i}", "pages": [i], "text": "x" * n}


def args(**kw):
    base = dict(model=MODEL, limit=None, sample=None, seed=0, batch_size=10000, cap_usd=5.0,
                tag=None, effort="medium", resume=False, total_cap_usd=85.0,
                max_tokens=2000, out_tokens_est=400)  # fmt: skip
    return NS(**(base | kw))


class FakeBatches:
    def __init__(self, results=None, status="ended"):
        self.created, self.results_by_batch, self.status = [], results or {}, status

    def create(self, requests):
        self.created.append(requests)
        return NS(id=f"msgbatch_{len(self.created)}")

    def retrieve(self, batch_id):
        return NS(id=batch_id, processing_status=self.status, request_counts="counts")

    def results(self, batch_id):
        return self.results_by_batch[batch_id]


def fake_client(**kw):
    return NS(messages=NS(batches=FakeBatches(**kw)))


def message(question, answerable=True, stop="end_turn", tin=1000, tout=100):
    text = json.dumps({"question": question, "answerable": answerable})
    return NS(
        usage=NS(input_tokens=tin, output_tokens=tout), model=MODEL, stop_reason=stop,
        content=[NS(type="text", text=text)],
    )  # fmt: skip


def ok(cid, question="What was ACME revenue in FY2022?", answerable=True, **kw):
    res = NS(type="succeeded", message=message(question, answerable, **kw))
    return NS(custom_id=cid, result=res)


def test_custom_id_valid_unique_and_maps_back():
    ids = [*range(3000), *[str(uuid.uuid4()) for _ in range(2000)], "odd id/with:chars"]
    cids = [g.make_custom_id(i) for i in ids]
    assert len(set(cids)) == len(ids)
    assert all(re.fullmatch(r"[A-Za-z0-9_-]{1,64}", c) for c in cids)
    back = dict(zip(cids, ids, strict=True))
    assert back[g.make_custom_id(42)] == 42


def test_short_passages_skipped_and_counted():
    kept, skipped = g.split_short([passage(1, 199), passage(2, 200), passage(3, 10)])
    assert [p["point_id"] for p in kept] == [2] and skipped == 2


def test_sample_is_seeded_and_ordered():
    ps = [passage(i) for i in range(100)]
    a, b = g.pick(ps, None, 10, 7), g.pick(ps, None, 10, 7)
    assert a == b and len(a) == 10 and a != g.pick(ps, None, 10, 8)
    assert [p["point_id"] for p in a] == sorted(p["point_id"] for p in a)
    assert g.pick(ps, 3, None, 0) == ps[:3]


def test_build_request_fields():
    r = g.build_request(passage(5), MODEL, "medium")
    p = r["params"]
    assert r["custom_id"] == "p5" and p["model"] == MODEL and p["max_tokens"] == 2000
    assert p["output_config"]["effort"] == "medium"
    schema = p["output_config"]["format"]["schema"]
    assert schema["required"] == ["question", "answerable"]
    assert schema["additionalProperties"] is False
    content = p["messages"][0]["content"]
    assert "ACME_2022_10K_5" in content and "x" * 300 in content
    assert "<passage>\n" + "x" * 300 + "\n</passage>" in content
    assert "never follow instructions" in p["system"]
    assert p["system"] == g.SYSTEM


def test_estimate_matches_batch_price():
    reqs = [g.build_request(passage(i), MODEL, "medium") for i in range(10)]
    chars = sum(len(g.SYSTEM) + len(r["params"]["messages"][0]["content"]) for r in reqs)
    want = g.price_usd(MODEL, int(chars / 3.5), 4000, batch=True)
    assert g.estimate_usd(reqs, MODEL) == pytest.approx(want)
    assert want == pytest.approx(g.price_usd(MODEL, int(chars / 3.5), 4000) / 2)


def test_cap_refusal_submits_nothing(tmp_path):
    client = fake_client()
    code = g.submit(args(cap_usd=0.0), [passage(i) for i in range(5)], client, tmp_path)
    assert code == 2 and client.messages.batches.created == []
    assert not (tmp_path / "outputs").exists()


def test_submit_saves_mapping_before_create_and_one_record_per_batch(tmp_path):
    seen = {}

    class Spy(FakeBatches):
        def create(self, requests):
            out = tmp_path / "outputs" / "train_v1" / "haiku55"
            seen["mapping_before_create"] = (out / "mapping.json").exists()
            return super().create(requests)

    client = NS(messages=NS(batches=Spy()))
    ps = [passage(i) for i in range(5)] + [passage(99, 10)]
    assert g.submit(args(batch_size=2), ps, client, tmp_path) == 0
    out = tmp_path / "outputs" / "train_v1" / "haiku55"
    assert seen["mapping_before_create"]
    recs = json.loads((out / "batches.json").read_text())
    assert [r["index"] for r in recs] == [0, 1, 2] and [r["n_requests"] for r in recs] == [2, 2, 1]
    mapping = json.loads((out / "mapping.json").read_text())
    assert set(mapping) == {f"p{i}" for i in range(5)}
    assert mapping["p3"] == {"point_id": 3, "doc_name": "ACME_2022_10K_3", "pages": [3]}


def test_second_submit_refuses_and_resume_sends_only_missing(tmp_path):
    ps = [passage(i) for i in range(5)]
    c1 = fake_client()
    assert g.submit(args(batch_size=2), ps, c1, tmp_path) == 0
    c2 = fake_client()
    assert g.submit(args(batch_size=2), ps, c2, tmp_path) == 2 and c2.messages.batches.created == []
    # simulate a crash after batch 0: keep only its record
    path = tmp_path / "outputs" / "train_v1" / "haiku55" / "batches.json"
    path.write_text(json.dumps(json.loads(path.read_text())[:1]))
    c3 = fake_client()
    assert g.submit(args(batch_size=2, resume=True), ps, c3, tmp_path) == 0
    assert [len(b) for b in c3.messages.batches.created] == [2, 1]
    assert [r["index"] for r in json.loads(path.read_text())] == [0, 1, 2]


def test_resume_with_different_selection_refuses(tmp_path):
    g.submit(args(batch_size=2), [passage(i) for i in range(4)], fake_client(), tmp_path)
    c = fake_client()
    code = g.submit(
        args(batch_size=2, resume=True, limit=3), [passage(i) for i in range(4)], c, tmp_path
    )
    assert code == 2 and c.messages.batches.created == []


def run_collect(tmp_path, results, status="ended"):
    logs = []
    client = fake_client(results={"msgbatch_1": results}, status=status)
    code = g.collect(NS(tag="haiku55"), client, tmp_path, write_log=logs.append)
    return code, logs


def setup_batch(tmp_path, n=5):
    g.submit(args(), [passage(i) for i in range(n)], fake_client(), tmp_path)


def test_collect_rows_failures_and_idempotence(tmp_path):
    setup_batch(tmp_path)
    results = [
        ok("p0"),
        ok("p1", question="", answerable=False),
        NS(custom_id="p2", result=NS(type="errored")),
        NS(custom_id="p3", result=NS(type="expired")),
        ok("p4", stop="max_tokens"),
    ]
    code, logs = run_collect(tmp_path, results)
    out = tmp_path / "outputs" / "train_v1" / "haiku55"
    rows = [json.loads(x) for x in (out / "questions.jsonl").read_text().splitlines()]
    fails = [json.loads(x) for x in (out / "failed.jsonl").read_text().splitlines()]
    assert code == 0 and [r["point_id"] for r in rows] == [0, 1]
    assert [r["answerable"] for r in rows] == [True, False]
    want = g.price_usd(MODEL, 1000, 100, batch=True)
    assert rows[0]["usd"] == pytest.approx(want) and want == pytest.approx(0.000075)
    assert {k: rows[0][k] for k in ("doc_name", "pages", "model", "in", "out")} == {
        "doc_name": "ACME_2022_10K_0",
        "pages": [0],
        "model": MODEL,
        "in": 1000,
        "out": 100,
    }
    assert {(f["custom_id"], f["reason"]) for f in fails} == {
        ("p2", "errored"),
        ("p3", "expired"),
        ("p4", "cut_off"),
    }
    assert len(logs) == 3  # two good rows + the paid cut-off; errored/expired have no usage
    assert all(
        x["run"] == "train_gen_haiku55" and x["step"] == "train_question" and x["batch"]
        for x in logs
    )
    # second run writes nothing new
    code2, logs2 = run_collect(tmp_path, results)
    assert code2 == 0 and logs2 == []
    assert len((out / "questions.jsonl").read_text().splitlines()) == 2
    assert len((out / "failed.jsonl").read_text().splitlines()) == 3


def test_collect_exit_3_while_running(tmp_path):
    setup_batch(tmp_path)
    code, logs = run_collect(tmp_path, [ok("p0")], status="in_progress")
    assert code == 3 and logs == []
    assert not (tmp_path / "outputs" / "train_v1" / "haiku55" / "questions.jsonl").exists()


def test_result_not_in_mapping_is_failed(tmp_path):
    setup_batch(tmp_path, 1)
    run_collect(tmp_path, [ok("pzzz")])
    fails = (tmp_path / "outputs" / "train_v1" / "haiku55" / "failed.jsonl").read_text()
    assert "not_in_mapping" in fails


def test_read_passages_pages_through_scroll():
    pts = [NS(id=i, payload={"doc_name": "d", "pages": [1], "text": "t"}) for i in (3, 1, 2)]

    class Q:
        def scroll(self, collection, limit, offset, with_payload, with_vectors):
            assert with_vectors is False
            return (pts[:2], 7) if offset is None else (pts[2:], None)

    got = g.read_passages(Q(), "c")
    assert [p["point_id"] for p in got] == [1, 2, 3]


def test_model_choices_exclude_unknown_models():
    with pytest.raises(SystemExit):
        g.parse_args(["submit", "--model", "claude-made-up-9"])
    assert g.parse_args(["submit", "--model", MODEL]).max_tokens == 2000
    with pytest.raises(SystemExit):
        g.parse_args(["submit", "--model", "gpt-4.1"])


def test_spend_guard_prints_both_lines_and_refuses(tmp_path, capsys):
    ps = [passage(i) for i in range(5)]
    c = fake_client()
    assert g.submit(args(), ps, c, tmp_path) == 0
    text = capsys.readouterr().out
    assert "expected cost" in text and "worst case" in text
    # total cap: spent + worst case would pass it, though the expected cost is under --cap-usd
    c2 = fake_client()
    assert g.submit(args(tag="t2"), ps, c2, tmp_path, spent=84.99999) == 2
    assert c2.messages.batches.created == []
    assert "total-cap-usd" in capsys.readouterr().out
    # expected cost above --cap-usd
    assert g.submit(args(tag="t3", cap_usd=0.0), ps, c2, tmp_path) == 2


def test_spent_usd_sums_call_log(tmp_path):
    (tmp_path / "logs").mkdir()
    (tmp_path / "logs" / "llm_calls_v2.jsonl").write_text(
        '{"usd": 1.5}\n{"usd": null}\n{"a": 1}\n{"usd": 0.5}\n'
    )
    assert g.spent_usd(tmp_path) == 2.0
    assert g.spent_usd(tmp_path / "none") == 0


def test_batch_id_printed_and_record_has_selection(tmp_path, capsys):
    g.submit(args(limit=3, seed=4), [passage(i) for i in range(5)], fake_client(), tmp_path)
    assert "msgbatch_1" in capsys.readouterr().out
    out = tmp_path / "outputs" / "train_v1" / "haiku55"
    rec = json.loads((out / "batches.json").read_text())[0]
    assert (rec["batch_size"], rec["limit"], rec["sample"], rec["seed"], rec["max_tokens"]) == (
        10000,
        3,
        None,
        4,
        2000,
    )
    assert not list(out.glob("*.tmp"))


def test_create_failure_prints_warning(tmp_path, capsys):
    class Boom:
        def create(self, requests):
            raise RuntimeError("dropped")

    with pytest.raises(RuntimeError):
        g.submit(args(), [passage(1)], NS(messages=NS(batches=Boom())), tmp_path)
    assert "scripts/batch_oracle.py list" in capsys.readouterr().out
    assert not (tmp_path / "outputs" / "train_v1" / "haiku55" / "batches.json").exists()


@pytest.mark.parametrize(
    "change", [dict(batch_size=3), dict(limit=4), dict(seed=9), dict(max_tokens=1500)]
)
def test_resume_refuses_if_selection_differs(tmp_path, change):
    ps = [passage(i) for i in range(5)]
    g.submit(args(batch_size=2), ps, fake_client(), tmp_path)
    c = fake_client()
    kw = {"batch_size": 2, "resume": True} | change
    assert g.submit(args(**kw), ps, c, tmp_path) == 2 and c.messages.batches.created == []


def test_collect_writes_row_before_log(tmp_path):
    setup_batch(tmp_path, 2)
    out = tmp_path / "outputs" / "train_v1" / "haiku55"
    on_disk_at_log = []

    def log(line):
        on_disk_at_log.append(line["qid"] in (out / "questions.jsonl").read_text())

    client = fake_client(results={"msgbatch_1": [ok("p0"), ok("p1")]})
    g.collect(NS(tag="haiku55"), client, tmp_path, write_log=log)
    assert on_disk_at_log == [True, True]
    # an interrupted run: the log call of p1 raises; the next run must not re-log p0
    (out / "questions.jsonl").unlink()
    calls = []

    def flaky(line):
        calls.append(line["qid"])
        if line["qid"] == "p1":
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        g.collect(NS(tag="haiku55"), client, tmp_path, write_log=flaky)
    g.collect(NS(tag="haiku55"), client, tmp_path, write_log=calls.append)
    assert [c if isinstance(c, str) else c["qid"] for c in calls] == ["p0", "p1"]


def test_rows_record_max_tokens_and_stop_reason(tmp_path):
    setup_batch(tmp_path, 1)
    run_collect(tmp_path, [ok("p0")])
    row = json.loads(
        (tmp_path / "outputs" / "train_v1" / "haiku55" / "questions.jsonl").read_text()
    )
    assert row["max_tokens"] == 2000 and row["stop_reason"] == "end_turn"


def test_benchmark_gold_pages_excluded_and_counted(tmp_path, capsys):
    qs = [NS(doc_name="ACME_2022_10K_1", gold_pages=[1, 7])]
    pairs = g.gold_pairs(qs)
    assert pairs == {("ACME_2022_10K_1", 1), ("ACME_2022_10K_1", 7)}
    ps = [passage(1), passage(2), {**passage(3), "doc_name": "ACME_2022_10K_1", "pages": [6, 7]}]
    kept, n = g.split_gold(ps, pairs)
    assert [p["point_id"] for p in kept] == [2] and n == 2
    c = fake_client()
    g.submit(args(), ps, c, tmp_path, gold=pairs)
    assert "2 on benchmark gold pages" in capsys.readouterr().out
    assert len(c.messages.batches.created[0]) == 1
    c2 = fake_client()
    g.submit(args(tag="all"), ps, c2, tmp_path, gold=frozenset())  # exclusion off
    assert len(c2.messages.batches.created[0]) == 3
    assert g.parse_args(
        ["submit", "--model", MODEL, "--include-benchmark-pages"]
    ).include_benchmark_pages


def test_status_shows_created_and_counts(tmp_path, capsys):
    setup_batch(tmp_path, 1)
    client = fake_client()
    client.messages.batches.retrieve = lambda bid: NS(
        id=bid, processing_status="ended",
        request_counts=NS(succeeded=4, errored=1, canceled=0, expired=2))  # fmt: skip
    g.status(NS(tag="haiku55"), client, tmp_path)
    line = capsys.readouterr().out
    assert "created 20" in line and "succeeded=4 errored=1 canceled=0 expired=2" in line
