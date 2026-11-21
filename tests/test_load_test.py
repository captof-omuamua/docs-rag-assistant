"""Load-test statistics and a run against a fake in-process service. CPU only."""

import asyncio
import importlib.util
import sys
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("load_test", ROOT / "scripts" / "load_test.py")
lt = importlib.util.module_from_spec(spec)
sys.modules["load_test"] = lt
spec.loader.exec_module(lt)


def test_percentile_nearest_rank():
    v = list(range(1, 101))
    assert (lt.percentile(v, 50), lt.percentile(v, 95), lt.percentile(v, 99)) == (50, 95, 99)
    assert lt.percentile([], 50) == 0.0
    assert lt.percentile([7], 99) == 7


def test_summarize_counts():
    recs = [{"status": 200, "seconds": 1.0}] * 6 + [
        {"status": 429, "seconds": 0.1}, {"status": 500, "seconds": 0.2},
        {"status": 503, "seconds": 0.2}, {"status": 0, "seconds": 5.0}]
    s = lt.summarize(recs, wall_seconds=5.0)
    assert s["n"] == 10 and s["count_429"] == 1 and s["count_5xx"] == 2
    assert s["error_rate"] == 0.4 and s["requests_per_second"] == 2.0
    assert s["p99"] == 5.0


def test_default_questions_are_the_six_fixture_ones():
    assert len(lt.load_questions(None)) == 6


def test_run_against_fake_service_sends_key_and_limits_concurrency():
    seen = {"keys": set(), "now": 0, "max": 0}

    async def handler(request: httpx.Request) -> httpx.Response:
        seen["keys"].add(request.headers["x-api-key"])
        seen["now"] += 1
        seen["max"] = max(seen["max"], seen["now"])
        await asyncio.sleep(0.01)
        seen["now"] -= 1
        return httpx.Response(200 if len(seen["keys"]) else 500, json={})

    records, wall = asyncio.run(lt.run_load(
        "http://test", "k", ["q1", "q2"], n=12, concurrency=3,
        transport=httpx.MockTransport(handler)))
    assert len(records) == 12 and all(r["status"] == 200 for r in records)
    assert seen["keys"] == {"k"} and seen["max"] <= 3 and wall > 0


def test_missing_key_env_exits_2(monkeypatch, capsys):
    monkeypatch.delenv("NO_SUCH_KEY", raising=False)
    assert lt.main(["--key-env", "NO_SUCH_KEY"]) == 2
