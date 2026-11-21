"""Resumable driver for the stage 1 runs. Calls scripts/eval_answers.py as subprocesses.

  run_stage1.py --phase pilot [--models haiku55 sonnet55 opus55]
  run_stage1.py --phase dev
  run_stage1.py --phase freeze      (writes reports/v2/freeze.json once; never overwrites)
  run_stage1.py --phase test        (needs a pilot first; checks reports/v2/freeze.json)
  add --dry-run to print the commands and estimates only.

Guards: a spend cap checked before every run, a code freeze before test runs, and a void rule
after every test run (more than 3 rows with errors -> stop, exit code 4).
"""

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

from docs_rag.config import ROOT
from docs_rag.provenance import code_hash

MODEL_IDS = {
    "haiku55": "claude-haiku-5-5",
    "sonnet55": "claude-sonnet-5-5",
    "opus55": "claude-opus-5-5",
}
N_QUESTIONS = {"dev": 48, "test": 102}
COST_FACTOR = {"shared": 1.0, "single": 1.0, "unans": 1.4}
VOID_LIMIT = 3
EXIT_INFRA, EXIT_FATAL = (
    6,
    7,
)  # runner codes: infrastructure failures in a row; key/credits/model id
EFFORT = "medium"
STRATEGY = "plan+retry"
OUT_DIR = "outputs/answers_v2"


# ---------- small helpers ----------


def read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open()] if path.exists() else []


def spent_usd(root: Path) -> float:
    """Total usd over every call in the v2 call log."""
    return sum(r.get("usd") or 0 for r in read_rows(root / "logs" / "llm_calls_v2.jsonl"))


def mean_usd(root: Path, model: str) -> float | None:
    """Mean usd per question from the pilot rows of this model (None if no pilot yet)."""
    rows = read_rows(root / "outputs" / "answers_v2" / f"pilot_{model}.jsonl")
    m = sum(r["usd"] for r in rows) / len(rows) if rows else 0
    return m if m > 0 else None  # a zero mean would switch the spend guard off


def run_name(split: str, scope: str, model: str, unans: bool = False) -> str:
    return f"{split}_{scope}{'_unans' if unans else ''}_{model}"


def build_cmd(split, scope, model, name, unans=False, **opts) -> list[str]:
    """The eval_answers command line. opts: workers, timed, limit."""
    cmd = [
        sys.executable, "scripts/eval_answers.py", "--split", split, "--scope", scope,
        "--provider", "anthropic", "--model", MODEL_IDS[model], "--strategy", "plan+retry",
        "--out-dir", "outputs/answers_v2", "--effort", EFFORT, "--name", name,
    ]  # fmt: skip
    if unans:
        cmd.append("--unanswerable")
    if opts.get("timed"):
        cmd.append("--timed")
    if opts.get("workers"):
        cmd += ["--workers", str(opts["workers"])]
    if opts.get("limit"):
        cmd += ["--limit", str(opts["limit"])]
    return cmd


def default_runner(cmd: list[str], log_path: Path, cwd: Path) -> int:
    """Run cmd, copying its output to the screen and to log_path. Returns the exit code."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a") as log:
        p = subprocess.Popen(
            cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        )
        for line in p.stdout:
            print(line, end="")
            log.write(line)
        return p.wait()


# ---------- guards ----------


def questions_left(root: Path, name: str, total: int) -> int:
    return max(0, total - len(read_rows(root / "outputs" / "answers_v2" / f"{name}.jsonl")))


def estimate(root: Path, model: str, left: int, scope_key: str) -> float | None:
    m = mean_usd(root, model)
    return None if m is None else left * m * COST_FACTOR[scope_key]


def log_spend(root: Path, name: str, est: float, before: float, after: float) -> None:
    path = root / "spend_log.csv"
    new = not path.exists()
    with path.open("a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["time", "run", "estimate", "spent_before", "spent_after"])
        w.writerow(
            [
                time.strftime("%Y-%m-%d %H:%M:%S"),
                name,
                f"{est:.4f}",
                f"{before:.4f}",
                f"{after:.4f}",
            ]
        )


SETTING_FIELDS = (
    "embed_model", "rerank_model", "llm_effort", "llm_retries", "llm_timeout_s", "threshold",
    "strategy", "collection", "top_k", "context_tokens", "device", "qdrant_url", "vllm_base_url",
)  # fmt: skip


def settings_snapshot() -> dict:
    """Non-secret answering settings (an explicit list, so no key can leak into freeze.json)."""
    from docs_rag.config import settings

    return {k: getattr(settings, k, None) for k in SETTING_FIELDS}


def effective(models: list[str]) -> dict:
    return {
        "effort": EFFORT,
        "strategy": STRATEGY,
        "out_dir": OUT_DIR,
        "models": {m: MODEL_IDS[m] for m in models},
        "settings": settings_snapshot(),
    }


def freeze_path(root: Path) -> Path:
    return root / "reports" / "v2" / "freeze.json"


def write_freeze(root: Path, models: list[str]) -> str | None:
    """Write freeze.json from the pilot and dev rows. Returns an error text, or None."""
    hashes = set()
    for m in models:  # only the files that carry a hash, for the models being run
        for name in (f"pilot_{m}", run_name("dev", "shared", m)):
            f = root / "outputs" / "answers_v2" / f"{name}.jsonl"
            if not read_rows(f):
                return f"cannot freeze: no rows in {f.name}"
            hashes |= {r.get("code_hash") for r in read_rows(f)}
    if len(hashes) != 1 or None in hashes:
        return f"cannot freeze: pilot/dev rows hold {len(hashes)} different code hashes"
    if hashes != {code_hash(root)}:
        return "cannot freeze: rows were made with different code than the current code"
    freeze_path(root).parent.mkdir(parents=True, exist_ok=True)
    data = {"code_hash": hashes.pop(), **effective(models), "time": time.strftime("%F %T")}
    freeze_path(root).write_text(json.dumps(data, indent=1))
    return None


def check_freeze(root: Path, models: list[str]) -> str | None:
    """Create freeze.json if missing, then compare hash and settings. Returns an error text."""
    if not freeze_path(root).exists():
        err = write_freeze(root, models)
        if err:
            return err
    frozen = json.loads(freeze_path(root).read_text())
    now = code_hash(root)
    if frozen["code_hash"] != now:
        return f"code changed since freeze ({frozen['code_hash'][:12]} vs {now[:12]}); no test run"
    cur = effective(models)
    for field in ("effort", "strategy", "out_dir"):
        if frozen.get(field) != cur[field]:
            return f"setting changed since freeze: {field}"
    for m, mid in cur["models"].items():
        if frozen.get("models", {}).get(m) != mid:
            return f"setting changed since freeze: model id of {m}"
    for k, v in cur["settings"].items():
        if frozen.get("settings", {}).get(k) != v:
            return f"setting changed since freeze: settings.{k}"
    return None


def n_missing(root: Path, name: str, total: int) -> int:
    """Expected questions with no saved row (a crashed question is not saved)."""
    rows = read_rows(root / "outputs" / "answers_v2" / f"{name}.jsonl")
    return max(0, total - len({r["id"] for r in rows}))


def n_void_rows(root: Path, name: str) -> int:
    """Rows of questions that END in an error (retried errors inside a good answer do not count)."""
    rows = read_rows(root / "outputs" / "answers_v2" / f"{name}.jsonl")
    return sum(r.get("reason") == "llm_error" for r in rows)


# ---------- the plan ----------


def plan(phase: str, models: list[str]) -> list[dict]:
    """Ordered runs: dicts with split, scope, model, unans, total, opts."""
    runs = []
    for m in models if phase != "test" else []:
        if phase == "pilot":
            runs.append(dict(split="dev", scope="shared", model=m, unans=False, total=10,
                             name=f"pilot_{m}",
                             opts=dict(limit=10, workers=1, timed=True)))  # fmt: skip
        elif phase == "dev":
            runs.append(dict(split="dev", scope="shared", model=m, unans=False, total=48,
                             name=run_name("dev", "shared", m), opts=dict(workers=4)))  # fmt: skip
    if phase == "test":  # all timed shared runs first, then all single, then all unanswerable
        for scope, unans, opts in [
            ("shared", False, dict(timed=True)),
            ("single", False, dict(workers=4)),
            ("shared", True, dict(workers=4)),
        ]:
            for m in models:
                runs.append(dict(split="test", scope=scope, model=m, unans=unans, total=102,
                                 name=run_name("test", scope, m, unans), opts=opts))  # fmt: skip
    return runs


def pilot_summary(root: Path, models: list[str]) -> str:
    lines = []
    for m in models:
        rows = read_rows(root / "outputs" / "answers_v2" / f"pilot_{m}.jsonl")
        if not rows:
            lines.append(f"{m}: no pilot rows")
            continue
        usd = sum(r["usd"] for r in rows) / len(rows)
        secs = [r["wall_s"] for r in rows if r.get("wall_s") is not None]
        errs = sum(bool(r.get("errors")) for r in rows)
        dev = usd * N_QUESTIONS["dev"]
        test = usd * N_QUESTIONS["test"] * sum(COST_FACTOR.values())
        lines.append(
            f"{m}: ${usd:.4f}/question, {sum(secs) / max(1, len(secs)):.1f} s/question, "
            f"{errs} rows with errors; projected dev ${dev:.2f}, test ${test:.2f}"
        )
    return "\n".join(lines)


def check_pilot(root: Path, models: list[str]) -> str | None:
    """A model with no pilot rows or a mean usd of 0 would make the spend guard useless."""
    for m in models:
        if mean_usd(root, m) is None:
            return f"pilot for {m} has no saved rows or a mean usd of 0; fix before going on"
    return None


def run_with_retry(runner, cmd, log, root, name, total):
    """Run once; if questions are missing or exit code is 1, run the same command once more.

    Returns (exit code to stop with or None, missing count).
    """
    rc = runner(cmd, log, root)
    if rc in (EXIT_INFRA, EXIT_FATAL):
        return rc, n_missing(root, name, total)
    if rc != 0 or n_missing(root, name, total) > 0:
        print(f"{name}: incomplete or runner exited {rc}; retrying once (it resumes)")
        rc = runner(cmd, log, root)  # same command, so --timed stays on
        if rc in (EXIT_INFRA, EXIT_FATAL):
            return rc, n_missing(root, name, total)
    return None, n_missing(root, name, total)


def run_phase(phase, models, cap, root, runner, dry_run=False) -> int:
    """Run the phase. Exit: 0 ok, 2 refused, 4 void, 5 incomplete, 6/7 passed on from the runner."""
    if phase == "freeze":
        if freeze_path(root).exists():
            print("REFUSED: freeze.json already exists; it is never overwritten")
            return 2
        err = write_freeze(root, models)
        print(f"REFUSED: {err}" if err else f"wrote {freeze_path(root)}")
        return 2 if err else 0
    for r in plan(phase, models):
        name, model = r["name"], r["model"]
        if phase == "test" and not dry_run:
            err = check_freeze(root, models)  # before each run: code may change between runs
            if err:
                print(f"REFUSED: {err}")
                return 2
        left = questions_left(root, name, r["total"])
        key = "unans" if r["unans"] else r["scope"]
        est = 0.0 if phase == "pilot" else estimate(root, model, left, key)
        cmd = build_cmd(r["split"], r["scope"], model, name, r["unans"], **r["opts"])
        print("+ " + " ".join(cmd))
        if left == 0:
            print(f"{name}: already complete, skipping")
        else:
            if est is None:
                if dry_run:
                    print(f"{name}: no usable pilot rows yet, estimate unknown")
                    est = 0.0
                else:
                    print(f"REFUSED: no usable pilot rows for {model}; run --phase pilot first")
                    return 2
            before = spent_usd(root)
            print(f"{name}: {left} left, estimate ${est:.2f}, spent ${before:.2f}, cap ${cap:.2f}")
            if before + est > cap:
                print(f"REFUSED: spent + estimate would pass the cap for {name}")
                return 2
            if dry_run:
                continue
            log = root / "logs" / f"stage1_{name}.log"
            stop, missing = run_with_retry(runner, cmd, log, root, name, r["total"])
            log_spend(root, name, est, before, spent_usd(root))
            if stop is not None:
                kind = "infrastructure failures in a row" if stop == EXIT_INFRA else "fatal error"
                print(f"STOP: {name}: runner exit {stop} ({kind}); see logs/stage1_{name}.log")
                return stop
            if missing > 0:
                print(f"INCOMPLETE: {name} is missing {missing} questions after the retry")
                return 5
        # checked even when the run was skipped, so a re-run reports a void run again
        if phase == "test" and not dry_run and n_void_rows(root, name) > VOID_LIMIT:
            print(f"VOID: {name}")
            return 4
    if phase == "pilot" and not dry_run:
        print(pilot_summary(root, models))
        err = check_pilot(root, models)
        if err:
            print(f"STOP: {err}")
            return 2
    return 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=["pilot", "dev", "freeze", "test"])
    ap.add_argument("--models", nargs="+", default=list(MODEL_IDS), choices=list(MODEL_IDS))
    ap.add_argument("--cap", type=float, default=85.0)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    sys.exit(run_phase(a.phase, a.models, a.cap, ROOT, default_runner, a.dry_run))


if __name__ == "__main__":
    main()
