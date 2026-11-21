"""Three judges on the same answers: who agrees with whom?

Each judge's verdict for every answer comes from a grading-B file (the judge decided every answer):
  first judge   outputs/answers_v2/<run>.gradedB.jsonl
  second judge  outputs/answers_v2/j2/<run>.gradedB.jsonl
  third judge   outputs/answers_v2/j3/<run>.gradedB.jsonl

Prints agreement and Cohen's kappa for each pair of judges, overall and per answering model, how
often each judge is the odd one out, and how many answers each judge and the majority call correct
in each run. Counts only: no question or answer text. Writes reports/v2/judge_three_way_<tag>.md.

  python scripts/judge_three_way.py --tag dev dev_shared_gemma dev_shared_haiku55 ...

Rule (fixed before the third judge ran): first-vs-third kappa of 0.7 or more keeps the first judge
as the headline judge; below that, the headline verdict is the majority of the three.
"""

import argparse
import json
from pathlib import Path

from judge_agreement import kappa

from docs_rag.config import ROOT

KEEP_FIRST_JUDGE = 0.7
JUDGES = ("first", "second", "third")
PAIRS = (("first", "second"), ("first", "third"), ("second", "third"))


def verdicts(path: Path) -> dict[str, str]:
    """question id -> 'correct' or 'incorrect', for the answers the judge decided."""
    out = {}
    for line in path.open():
        r = json.loads(line)
        if r.get("grade_by") == "judge":  # refusals and hidden-filing rows are never judged
            out[r["id"]] = r["grade"]
    return out


def majority(v: dict) -> str:
    return "correct" if sum(v[j] == "correct" for j in JUDGES) >= 2 else "incorrect"


def pair_line(rows: list[dict], a: str, b: str) -> str:
    x, y = [r[a] for r in rows], [r[b] for r in rows]
    agree = sum(p == q for p, q in zip(x, y, strict=True)) / len(rows)
    return f"{100 * agree:.1f}% / {kappa(x, y):.2f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="run names, e.g. dev_shared_haiku55")
    ap.add_argument("--tag", required=True, help="name for the report file")
    ap.add_argument("--dir", type=Path, default=ROOT / "outputs" / "answers_v2")
    a = ap.parse_args()

    rows, per_run, left_out = [], [], 0
    for run in a.runs:
        by_judge = {
            "first": verdicts(a.dir / f"{run}.gradedB.jsonl"),
            "second": verdicts(a.dir / "j2" / f"{run}.gradedB.jsonl"),
            "third": verdicts(a.dir / "j3" / f"{run}.gradedB.jsonl"),
        }
        ids = set.intersection(*(set(v) for v in by_judge.values()))
        left_out += len(set.union(*(set(v) for v in by_judge.values()))) - len(ids)
        mine = []
        for i in sorted(ids):
            v = {j: by_judge[j][i] for j in JUDGES}
            v["majority"] = majority(v)
            v["model"] = run.split("_")[2]  # dev_shared_haiku55_run2 -> haiku55
            mine.append(v)
        rows += mine
        counts = " | ".join(
            str(sum(v[j] == "correct" for v in mine)) for j in (*JUDGES, "majority")
        )
        per_run.append(f"| {run} | {len(mine)} | {counts} |")
    if not rows:
        raise SystemExit("no answer was decided by all three judges")

    md = [f"# Three judges, {a.tag}: {len(rows)} answers decided by all three\n"]
    md.append("Each cell: agreement / Cohen's kappa.\n")
    md.append("| answers from | n | first vs second | first vs third | second vs third |")
    md.append("|---|---|---|---|---|")
    groups = [("all", rows)] + [
        (m, [r for r in rows if r["model"] == m]) for m in sorted({r["model"] for r in rows})
    ]
    for name, g in groups:
        md.append(
            f"| {name} | {len(g)} | " + " | ".join(pair_line(g, x, y) for x, y in PAIRS) + " |"
        )
    odd = {j: sum(1 for r in rows if r[j] != r["majority"]) for j in JUDGES}
    md.append(
        "\nOdd one out (disagrees with the other two): "
        f"first {odd['first']}, second {odd['second']}, third {odd['third']}."
    )
    said = ", ".join(f"{j} {sum(r[j] == 'correct' for r in rows)}" for j in (*JUDGES, "majority"))
    md.append(f"Said correct: {said}. Left out (a judge gave no verdict): {left_out}.\n")
    md.append("| run | n | first | second | third | majority |")
    md.append("|---|---|---|---|---|---|")
    md += per_run
    x, y = [r["first"] for r in rows], [r["third"] for r in rows]
    k = kappa(x, y)
    keep = k >= KEEP_FIRST_JUDGE
    md.append(
        f"\nFirst-vs-third kappa on all answers: {k:.2f} "
        f"(rule: {KEEP_FIRST_JUDGE} or more keeps the first judge)."
    )
    md.append(
        "**Decision: "
        + (
            "the first judge stands as the headline judge.**"
            if keep
            else "the headline verdict is the majority of the three judges.**"
        )
    )
    text = "\n".join(md) + "\n"
    out = ROOT / "reports" / "v2" / f"judge_three_way_{a.tag}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
