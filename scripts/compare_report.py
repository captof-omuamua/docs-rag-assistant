"""Stage 1 table from graded files: accuracy, speed and cost per run, against a baseline.

  python scripts/compare_report.py outputs/answers_v2/test_shared_*.graded.jsonl \
      --baseline outputs/answers/test_v6_plan-retry.graded.jsonl --timed-runs test_shared_opus55
Writes reports/v2/stage1.md and stage1.json. Missing files are listed, not fatal.
"""

import argparse
import json
from pathlib import Path

from docs_rag.config import ROOT
from docs_rag.stats import mcnemar_exact, paired_counts, percentile, wilson_interval


def run_name(path: Path) -> str:
    """test_shared_haiku55.graded3.jsonl -> test_shared_haiku55 (the name used in the call log)."""
    name = path.name.removesuffix(".jsonl")
    for suffix in (".graded3B", ".graded3", ".gradedB", ".graded"):
        name = name.removesuffix(suffix)
    return name


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open()]


def mean(vals: list[float]) -> float | None:
    return sum(vals) / len(vals) if vals else None


def setting(name: str) -> str:
    """shared | single | unans, read from the run name (<split>_<scope>[_unans]_<model>)."""
    if "_unans" in name:
        return "unans"
    return "single" if "_single" in name else "shared"


def call_log_usd(path: Path) -> dict[str, float]:
    """Total usd per run over every logged call, failed and retried attempts included."""
    totals: dict[str, float] = {}
    for line in path.open():
        c = json.loads(line)
        totals[c["run"]] = totals.get(c["run"], 0.0) + (c.get("usd") or 0.0)
    return totals


def run_row(
    name: str,
    rows: list[dict],
    base_rows: list[dict] | None,
    timed: bool,
    logged_usd: float | None = None,
) -> dict:
    n = len(rows)
    k = sum(r["grade"] == "correct" for r in rows)
    lo, hi = wilson_interval(k, n)
    pct = lambda g: round(100 * sum(r["grade"] == g for r in rows) / n, 1)  # noqa: E731
    walls = [r["wall_s"] for r in rows if r.get("wall_s") is not None]
    if logged_usd is not None:
        usd = logged_usd / n
    else:
        usd = mean([r["usd"] for r in rows if r.get("usd") is not None])
    row = {
        "run": name,
        "n": n,
        "correct_%": pct("correct"),
        "wrong_%": pct("incorrect"),
        "refused_%": pct("refused"),
        "ci95_%": [round(100 * lo, 1), round(100 * hi, 1)],
        "mcnemar_p": None,
        "timed": timed,
        "median_s": round(percentile(walls, 50), 2) if walls else None,
        "p95_s": round(percentile(walls, 95), 2) if walls else None,
        "usd_per_1000": round(usd * 1000, 2) if usd is not None else None,
        "mean_in_tokens": mean([r["in_tokens"] for r in rows if r.get("in_tokens") is not None]),
        "mean_out_tokens": mean([r["out_tokens"] for r in rows if r.get("out_tokens") is not None]),
        "rows_with_errors": sum(bool(r.get("errors")) for r in rows),
    }
    # Hidden-filing runs are left out of the test: no answer can be "correct" there (refusing is
    # the good outcome), so a test on correctness would always print p = 1.
    if base_rows is not None and setting(name) != "unans":
        _, b, c, _ = paired_counts(base_rows, rows)
        row["mcnemar_p"] = mcnemar_exact(b, c)  # full precision; the table prints 3 decimals
        row["discordant_base_only_run_only"] = [b, c]
    return row


def fmt(v) -> str:
    if v is None:
        return "-"
    return (
        f"{v:.0f}"
        if isinstance(v, float) and v.is_integer()
        else (f"{v:.1f}" if isinstance(v, float) else str(v))
    )


def to_markdown(rows: list[dict], baseline: str, missing: list[str]) -> str:
    head = [
        "run",
        "n",
        "correct %",
        "wrong %",
        "refused %",
        "95% CI",
        f"McNemar p vs {baseline}",
        "timed",
        "median s",
        "p95 s",
        "$ / 1,000",
        "in tok",
        "out tok",
        "error rows",
        "J / answer",
    ]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in rows:
        cells = [
            r["run"],
            r["n"],
            r["correct_%"],
            r["wrong_%"],
            r["refused_%"],
            f"{r['ci95_%'][0]}-{r['ci95_%'][1]}",
            None if r["mcnemar_p"] is None else f"{r['mcnemar_p']:.3f}",
            "yes" if r["timed"] else "no (not comparable)",
            r["median_s"],
            r["p95_s"],
            r["usd_per_1000"],
            r["mean_in_tokens"],
            r["mean_out_tokens"],
            r["rows_with_errors"],
            r.get("joules_per_answer"),
        ]
        lines.append("| " + " | ".join(fmt(c) for c in cells) + " |")
    if missing:
        lines += ["", "Missing files (not in the table): " + ", ".join(missing)]
    lines += ["", "Seconds are meaningful only for timed runs (one worker)."]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+", type=Path)
    for k in ("shared", "single", "unans"):
        ap.add_argument(f"--baseline-{k}", type=Path, help=f"graded baseline for {k} runs")
    ap.add_argument("--timed-runs", nargs="*", default=[])
    ap.add_argument(
        "--energy-json", type=Path, help='{"joules_per_answer": x} for the shared baseline'
    )
    ap.add_argument("--call-log", type=Path, help="logs/llm_calls_v2.jsonl: usd incl. failed calls")
    ap.add_argument("--expect", type=int, default=102, help="rows every run must have")
    ap.add_argument("--allow-partial", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "reports" / "v2")
    a = ap.parse_args()

    baselines = {k: getattr(a, f"baseline_{k}") for k in ("shared", "single", "unans")}
    given = [p for p in baselines.values() if p]
    missing = [str(p) for p in [*given, *a.files] if not p.exists()]
    base_rows = {k: load(p) for k, p in baselines.items() if p and p.exists()}
    logged = call_log_usd(a.call_log) if a.call_log and a.call_log.exists() else {}
    paths = list(dict.fromkeys(p for p in [*given, *a.files] if p.exists()))
    rows, short = [], []
    for p in paths:
        name, data = run_name(p), load(p)
        kind = setting(name)
        base = None if p == baselines.get(kind) else base_rows.get(kind)
        rows.append(run_row(name, data, base, name in a.timed_runs, logged.get(name)))
        got = len({r["id"] for r in data})
        if got != a.expect or got != len(data):  # too few questions, or a question twice
            short.append(
                f"{name}: {got} ids in {len(data)} rows, expected {a.expect} "
                f"({max(0, a.expect - got)} missing)"
            )
    shared = baselines["shared"]
    if a.energy_json and a.energy_json.exists() and shared and shared.exists():
        energy = json.loads(a.energy_json.read_text())["joules_per_answer"]
        next(r for r in rows if r["run"] == run_name(shared))["joules_per_answer"] = energy
    a.out_dir.mkdir(parents=True, exist_ok=True)
    result = {"rows": rows, "missing": missing, "incomplete": short}
    (a.out_dir / "stage1.json").write_text(json.dumps(result, indent=1))
    md = to_markdown(rows, "the setting's baseline", missing)
    if short:
        md += "\nIncomplete runs: " + "; ".join(short) + "\n"
    (a.out_dir / "stage1.md").write_text(md)
    print(md)
    if short and not a.allow_partial:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
