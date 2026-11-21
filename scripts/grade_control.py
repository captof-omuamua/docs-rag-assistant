"""Grading control on DEV: do the code rule (A) and the judge-on-everything rule (B) disagree
by different amounts for different models?

Pre-registered rule (SPEC section 3): if the count "code says correct, judge says incorrect"
differs between any two models by more than 2 answers, the headline grading is B for all
models; otherwise A.

Give the mode-a files (<run>.graded.jsonl); the matching <run>.gradedB.jsonl must sit beside
each (a B file given on its own is mapped to its A file).
  python scripts/grade_control.py outputs/answers_v2/dev_shared_*.graded.jsonl
"""

import argparse
import json
from pathlib import Path

from docs_rag.config import ROOT

MAX_SPREAD = 2


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open()]


def pair_paths(path: Path) -> tuple[Path, Path]:
    """(A file, B file) for a path that is either one."""
    name = path.name
    if name.endswith(".gradedB.jsonl"):
        base = name.removesuffix(".gradedB.jsonl")
    else:
        base = name.removesuffix(".graded.jsonl")
    return path.with_name(base + ".graded.jsonl"), path.with_name(base + ".gradedB.jsonl")


def counts(rows_a: list[dict], rows_b: list[dict]) -> dict:
    """Table row for one model. Unanswerable rows are skipped: they are never judged."""
    a_by_id = {r["id"]: r for r in rows_a if not r.get("unanswerable")}
    answered = code = judge = code_yes_judge_no = judge_yes_code_no = 0
    for r in rows_b:
        if r.get("unanswerable") or r["id"] not in a_by_id or r["grade"] == "refused":
            continue
        answered += 1
        code_ok = bool(r["numeric_match"])
        judge_ok = r["grade"] == "correct"
        code += code_ok
        judge += judge_ok
        code_yes_judge_no += code_ok and not judge_ok
        judge_yes_code_no += judge_ok and not code_ok
    return {
        "answered": answered,
        "code_correct": code,
        "judge_correct": judge,
        "code_yes_judge_no": code_yes_judge_no,
        "judge_yes_code_no": judge_yes_code_no,
        "a_correct": sum(r["grade"] == "correct" for r in a_by_id.values()),
    }


def decide(table: dict[str, dict]) -> tuple[str, int]:
    """Headline grading ("A" or "B") and the spread of code_yes_judge_no across models."""
    vals = [row["code_yes_judge_no"] for row in table.values()]
    spread = max(vals) - min(vals) if vals else 0
    return ("B" if spread > MAX_SPREAD else "A"), spread


def to_markdown(table: dict[str, dict], headline: str, spread: int) -> str:
    cols = ["answered", "code_correct", "judge_correct", "code_yes_judge_no", "judge_yes_code_no"]
    lines = [
        "# Grading control (dev)\n",
        "| model | answered | code-correct | judge-correct | code yes, judge no "
        "| judge yes, code no |",
        "|---|---|---|---|---|---|",
    ]
    lines += [
        f"| {m} | " + " | ".join(str(row[c]) for c in cols) + " |" for m, row in table.items()
    ]
    lines += [
        "",
        f"Spread of 'code yes, judge no' across models: {spread} (rule: more than {MAX_SPREAD} "
        "means B).",
        f"**Decision: headline grading is {headline}.**",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "reports" / "v2")
    a = ap.parse_args()

    if any(p.name.startswith("test_") for p in a.files):
        raise SystemExit("refusing: the control runs on DEV files only (test_ files hold gold)")
    table = {}
    for p in a.files:
        fa, fb = pair_paths(p)
        if not (fa.exists() and fb.exists()):
            raise SystemExit(f"need both {fa.name} and {fb.name}")
        table[fa.name.removesuffix(".graded.jsonl")] = counts(load(fa), load(fb))
    headline, spread = decide(table)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    md = to_markdown(table, headline, spread)
    (a.out_dir / "grade_control.md").write_text(md)
    result = {"headline": headline, "spread": spread, "table": table}
    (a.out_dir / "grade_control.json").write_text(json.dumps(result, indent=1))
    print(md)


if __name__ == "__main__":
    main()
