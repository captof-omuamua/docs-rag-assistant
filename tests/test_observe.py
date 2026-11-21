import json

from docs_rag import observe


def test_key_id_is_short_hash_not_the_key():
    kid = observe.key_id("super-secret")
    assert len(kid) == 8
    assert all(ch in "0123456789abcdef" for ch in kid)
    assert "secret" not in kid


def test_trace_ids_are_unique_hex():
    a, b = observe.new_trace_id(), observe.new_trace_id()
    assert a != b and len(a) == 32
    int(a, 16)


def test_write_log_line_appends_json(tmp_path):
    p = tmp_path / "sub" / "r.jsonl"
    observe.write_log_line(p, {"a": 1})
    observe.write_log_line(p, {"a": 2})
    assert [json.loads(x)["a"] for x in p.read_text().splitlines()] == [1, 2]


def test_daily_spend_rebuild_counts_today_only_and_skips_bad_lines(tmp_path):
    p = tmp_path / "r.jsonl"
    day = observe.today()
    p.write_text(
        "\n".join(
            [
                json.dumps({"ts": f"{day}T01:00:00+00:00", "usd": 0.25}),
                json.dumps({"ts": "2000-01-01T01:00:00+00:00", "usd": 9}),
                "{torn line",
                json.dumps({"ts": f"{day}T02:00:00+00:00", "usd": 0.5}),
            ]
        )
    )
    s = observe.DailySpend()
    s.rebuild(p)
    assert s.total() == 0.75
    s.add(0.25)
    assert s.total() == 1.0


def test_daily_spend_rebuild_with_no_log(tmp_path):
    s = observe.DailySpend()
    s.rebuild(tmp_path / "missing.jsonl")
    assert s.total() == 0.0


def test_render_metrics_lists_all_names():
    observe.record_metrics("answered", 1.0, {"search": 0.1}, 10, 5, 0.01)
    text = observe.render_metrics()[0].decode()
    for name in (
        "rag_requests_total",
        "rag_request_seconds_bucket",
        "rag_stage_seconds_bucket",
        "rag_tokens_total",
        "rag_cost_usd_total",
        "rag_daily_spend_usd",
    ):
        assert name in text
