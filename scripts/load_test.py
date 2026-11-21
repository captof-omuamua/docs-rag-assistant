"""Load test for a running service (asyncio + httpx).

  RAG_API_KEY=... python scripts/load_test.py --url http://127.0.0.1:8080 --n 300 --concurrency 4

Sends --n POST /chat requests, --concurrency at a time. Records status and seconds per
request, prints p50/p95/p99, error rate, 429 and 5xx counts and requests per second, and
saves them to reports/v2/load_test.json. The API key comes from the environment variable
named by --key-env and is never printed.
"""

import argparse
import asyncio
import json
import math
import os
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
FIXTURE_QUESTIONS = ROOT / "tests" / "fixtures" / "mini" / "questions.jsonl"


def percentile(values: list[float], p: float) -> float:
    """Nearest-rank percentile, p in 0..100."""
    if not values:
        return 0.0
    s = sorted(values)
    return s[max(0, math.ceil(p / 100 * len(s)) - 1)]


def summarize(records: list[dict], wall_seconds: float) -> dict:
    """records: {status, seconds}; status 0 = no response (connection error or timeout)."""
    n = len(records)
    secs = [r["seconds"] for r in records]
    errors = sum(1 for r in records if r["status"] == 0 or r["status"] >= 400)
    return {
        "n": n,
        "p50": percentile(secs, 50),
        "p95": percentile(secs, 95),
        "p99": percentile(secs, 99),
        "error_rate": errors / n if n else 0.0,
        "count_429": sum(1 for r in records if r["status"] == 429),
        "count_5xx": sum(1 for r in records if 500 <= r["status"] < 600),
        "requests_per_second": n / wall_seconds if wall_seconds > 0 else 0.0,
    }


def load_questions(path: Path | None) -> list[str]:
    if path is None:  # default: the six made-up fixture questions
        return [
            json.loads(line)["question"]
            for line in FIXTURE_QUESTIONS.read_text().splitlines()
            if line.strip()
        ]
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


async def one_request(client: httpx.AsyncClient, question: str) -> dict:
    t = time.perf_counter()
    try:
        r = await client.post("/chat", json={"question": question})
        status = r.status_code
    except httpx.HTTPError:
        status = 0
    return {"status": status, "seconds": time.perf_counter() - t}


async def run_load(
    url: str,
    key: str,
    questions: list[str],
    n: int,
    concurrency: int,
    timeout: float = 120.0,
    transport=None,
) -> tuple[list[dict], float]:
    sem = asyncio.Semaphore(concurrency)  # at most `concurrency` requests in flight

    async def guarded(client, q):
        async with sem:
            return await one_request(client, q)

    async with httpx.AsyncClient(
        base_url=url, headers={"X-API-Key": key}, timeout=timeout, transport=transport
    ) as client:
        t = time.perf_counter()
        records = await asyncio.gather(
            *(guarded(client, questions[i % len(questions)]) for i in range(n))
        )
        return list(records), time.perf_counter() - t


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--key-env", default="RAG_API_KEY")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--questions", type=Path)
    ap.add_argument("--out", type=Path, default=ROOT / "reports" / "v2" / "load_test.json")
    a = ap.parse_args(argv)
    key = os.environ.get(a.key_env)
    if not key:
        print(f"environment variable {a.key_env} is not set", file=sys.stderr)
        return 2
    records, wall = asyncio.run(
        run_load(a.url, key, load_questions(a.questions), a.n, a.concurrency)
    )
    result = summarize(records, wall)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
