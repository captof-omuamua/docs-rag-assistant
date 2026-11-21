"""Request log, Prometheus metrics and the daily spend total for the API.

Privacy rule: the log holds the question's length, never its text, and a short hash of the
API key, never the key.
"""

import hashlib
import json
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

# Own registry (not the global one): no surprise process metrics, no clash if the module reloads.
REGISTRY = CollectorRegistry()
_SECONDS = (0.1, 0.25, 0.5, 1, 2, 5, 10, 20, 30, 60, 120)

REQUESTS = Counter("rag_requests", "Chat requests by outcome", ["outcome"], registry=REGISTRY)
REQUEST_SECONDS = Histogram(
    "rag_request_seconds", "Chat request time", buckets=_SECONDS, registry=REGISTRY
)
STAGE_SECONDS = Histogram(
    "rag_stage_seconds", "Time per answering stage", ["stage"], buckets=_SECONDS, registry=REGISTRY
)
TOKENS = Counter("rag_tokens", "Model tokens used", ["kind"], registry=REGISTRY)
COST = Counter("rag_cost_usd", "Model spend in US dollars", registry=REGISTRY)
DAILY_SPEND = Gauge("rag_daily_spend_usd", "Spend so far today (UTC)", registry=REGISTRY)
DAILY_CAP = Gauge("rag_daily_cap_usd", "Daily spend cap", registry=REGISTRY)
BUILD_INFO = Gauge(
    "rag_build_info",
    "Version and model of this build",
    ["version", "provider", "model"],
    registry=REGISTRY,
)


def new_trace_id() -> str:
    return uuid.uuid4().hex


def key_id(key: str) -> str:
    """First 8 hex chars of sha256(key): tells callers apart, useless to an attacker."""
    return hashlib.sha256(key.encode()).hexdigest()[:8]


def now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def today() -> str:
    return datetime.now(UTC).date().isoformat()


def set_build_info(version: str, provider: str, model: str) -> None:
    BUILD_INFO.clear()  # one live label set only
    BUILD_INFO.labels(version, provider, model).set(1)


def render_metrics() -> tuple[bytes, str]:
    return generate_latest(REGISTRY), CONTENT_TYPE_LATEST


_log_lock = threading.Lock()


def write_log_line(path: Path, record: dict) -> None:
    """Append one JSON line. The lock keeps lines from interleaving across worker threads."""
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False)
    with _log_lock, path.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def record_metrics(
    outcome: str, seconds: float, timings: dict, in_tok: int, out_tok: int, usd: float
) -> None:
    REQUESTS.labels(outcome).inc()
    REQUEST_SECONDS.observe(seconds)
    for stage, s in timings.items():
        STAGE_SECONDS.labels(stage).observe(s)
    TOKENS.labels("in").inc(in_tok)
    TOKENS.labels("out").inc(out_tok)
    COST.inc(usd)


class DailySpend:
    """Running total of today's cost. Rebuilt from the request log, so a restart cannot reset it."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._day = today()
        self._total = 0.0

    def rebuild(self, path: Path) -> None:
        total, day = 0.0, today()
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                try:
                    rec = json.loads(line)
                    if str(rec.get("ts", "")).startswith(day):
                        total += float(rec.get("usd", 0) or 0)
                except (ValueError, TypeError, AttributeError):
                    continue  # a torn or foreign line must not stop the service starting
        with self._lock:
            self._day, self._total = day, total
        DAILY_SPEND.set(total)

    def total(self) -> float:
        with self._lock:
            self._roll_day()
            return self._total

    def add(self, usd: float) -> None:
        with self._lock:
            self._roll_day()
            self._total += usd
            DAILY_SPEND.set(self._total)

    def _roll_day(self) -> None:
        if self._day != today():  # new UTC day: the cap starts again
            self._day, self._total = today(), 0.0
            DAILY_SPEND.set(0.0)
