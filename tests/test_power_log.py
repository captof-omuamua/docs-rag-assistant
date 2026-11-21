import importlib.util
import sys
from datetime import datetime
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "power_log", Path(__file__).resolve().parents[1] / "scripts" / "power_log.py"
)
pl = importlib.util.module_from_spec(spec)
sys.modules["power_log"] = pl
spec.loader.exec_module(pl)

T0 = datetime(2026, 11, 21, 10, 0, 0).timestamp()
LINES = [
    "2026/11/21 10:00:00.000, 10.0, 1000",  # idle
    "2026/11/21 10:00:10.000, 10.0, 1000",
    "2026/11/21 10:00:20.000, 110.0, 5000",  # busy
    "2026/11/21 10:00:30.000, 110.0, 6000",
    "garbage",
    "2026/11/21 10:00:40.000, [N/A], 6000",
]


def test_parse_skips_bad_lines():
    s = pl.parse_samples(LINES)
    assert len(s) == 4 and s[0][0] == T0 and s[2][1] == 110.0


def test_joules_trapezoid_and_clipping():
    s = pl.parse_samples(LINES)
    assert pl.joules(s, T0, T0 + 10) == pytest.approx(100.0)
    # 10 s ramp from 10 W to 110 W averages 60 W; then 10 s at 110 W
    assert pl.joules(s, T0 + 10, T0 + 30) == pytest.approx(600 + 1100)
    # window edge inside a ramp is interpolated: 15 s -> 60 W, 20 s -> 110 W
    assert pl.joules(s, T0 + 15, T0 + 20) == pytest.approx(5 * 85)


def test_summarize_with_idle():
    s = pl.parse_samples(LINES)
    r = pl.summarize(s, T0 + 20, T0 + 30, answers=5, idle=(T0, T0 + 10))
    assert r["joules"] == pytest.approx(1100)
    assert r["mean_watts"] == pytest.approx(110)
    assert r["joules_per_answer"] == pytest.approx(220)
    assert r["peak_memory_mib"] == 6000
    assert r["joules_above_idle"] == pytest.approx(1000)
    assert r["joules_per_answer_above_idle"] == pytest.approx(200)
