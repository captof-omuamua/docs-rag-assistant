import importlib.util
import json
import sys
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "compare_report", Path(__file__).resolve().parents[1] / "scripts" / "compare_report.py"
)
cr = importlib.util.module_from_spec(spec)
sys.modules["compare_report"] = cr
spec.loader.exec_module(cr)


def rows(grades, usd=0.01):
    return [
        {
            "id": str(i),
            "grade": g,
            "usd": usd,
            "wall_s": 1.0 + i,
            "in_tokens": 100,
            "out_tokens": 10,
            "errors": ["e"] if i == 0 else [],
        }
        for i, g in enumerate(grades)
    ]


def test_run_row_and_mcnemar():
    base = rows(["correct"] * 8 + ["incorrect"] * 2)
    run = rows(["incorrect"] * 6 + ["correct"] * 2 + ["incorrect"] * 2)
    r = cr.run_row("run", run, base, timed=True)
    assert (r["correct_%"], r["wrong_%"], r["refused_%"]) == (20.0, 80.0, 0.0)
    assert r["ci95_%"] == [5.7, 51.0]
    assert r["usd_per_1000"] == 10.0 and r["rows_with_errors"] == 1
    assert r["mcnemar_p"] == pytest.approx(0.03125, abs=1e-4)  # base-only 6, run-only 0
    assert r["median_s"] == 5.5 and r["timed"]


def write(path, rs):
    path.write_text("".join(json.dumps(r) + "\n" for r in rs))


def run_main(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["x", *map(str, args)])
    cr.main()


def test_setting_from_name():
    assert cr.setting("test_shared_opus55") == "shared"
    assert cr.setting("test_single_opus55") == "single"
    assert cr.setting("test_shared_unans_opus55") == "unans"


def test_one_baseline_per_setting(tmp_path, monkeypatch):
    base_sh, base_si = tmp_path / "b_shared.graded.jsonl", tmp_path / "b_single.graded.jsonl"
    write(base_sh, rows(["correct"] * 10))
    write(base_si, rows(["incorrect"] * 10))
    shared = tmp_path / "test_shared_x.graded.jsonl"
    single = tmp_path / "test_single_x.graded.jsonl"
    unans = tmp_path / "test_shared_unans_x.graded.jsonl"
    for f in (shared, single, unans):
        write(f, rows(["incorrect"] * 10))
    out = tmp_path / "o"
    run_main(
        monkeypatch,
        shared,
        single,
        unans,
        "--baseline-shared",
        base_sh,
        "--baseline-single",
        base_si,
        "--expect",
        10,
        "--out-dir",
        out,
    )
    by = {r["run"]: r for r in json.loads((out / "stage1.json").read_text())["rows"]}
    assert by["test_shared_x"]["mcnemar_p"] is not None
    assert by["test_single_x"]["mcnemar_p"] == 1.0  # same grades as its own baseline
    assert by["test_shared_unans_x"]["mcnemar_p"] is None  # no baseline for this setting


def test_expect_exits_2_unless_partial(tmp_path, monkeypatch):
    f = tmp_path / "test_shared_x.graded.jsonl"
    write(f, rows(["correct"] * 8))
    with pytest.raises(SystemExit) as e:
        run_main(monkeypatch, f, "--expect", 10, "--out-dir", tmp_path / "o")
    assert e.value.code == 2
    assert "2 missing" in (tmp_path / "o" / "stage1.md").read_text()
    run_main(monkeypatch, f, "--expect", 10, "--allow-partial", "--out-dir", tmp_path / "o")


def test_call_log_includes_failed_attempts(tmp_path, monkeypatch):
    f = tmp_path / "test_shared_x.graded.jsonl"
    write(f, rows(["correct"] * 10, usd=0.01))  # rows say $10 per 1,000
    log = tmp_path / "calls.jsonl"
    write(log, [{"run": "test_shared_x", "usd": 0.15}, {"run": "other", "usd": 9.0}])
    run_main(monkeypatch, f, "--expect", 10, "--call-log", log, "--out-dir", tmp_path / "o")
    r = json.loads((tmp_path / "o" / "stage1.json").read_text())["rows"][0]
    assert r["usd_per_1000"] == 15.0
