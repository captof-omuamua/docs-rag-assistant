"""Grade by the majority of three judges.

For each run it reads the three judges' grading-B files (the judge decided every answer):
  first judge   <dir>/<run>.gradedB.jsonl      (also holds the code's number check)
  second judge  <dir>/j2/<run>.gradedB.jsonl
  third judge   <dir>/j3/<run>.gradedB.jsonl
and writes, next to the first judge's file:
  <run>.graded3.jsonl    method A: the code's number check first, the judges' majority otherwise
  <run>.graded3B.jsonl   method B: the judges' majority on every answer
Rows that were never judged (refusals, hidden-filing runs) keep their grade.
A row is left out, and counted, when a verdict it needs is missing: method B needs all three;
method A needs them only when the number check did not already say correct.
Prints totals only.

  python scripts/majority_grade.py dev_shared_gemma dev_shared_haiku55 ...
"""

import argparse
import json
from pathlib import Path

from judge_three_way import JUDGES, majority

from docs_rag.config import ROOT


def load_rows(path: Path) -> dict[str, dict]:
    """question id -> row of a graded file ({} when the file is not there)."""
    return {r["id"]: r for r in map(json.loads, path.open())} if path.exists() else {}


def grade_run(directory: Path, run: str) -> dict:
    """Write both majority files for one run; return its totals."""
    lines = (directory / f"{run}.jsonl").open()
    answer_ids = list(dict.fromkeys(json.loads(line)["id"] for line in lines))
    judged = {  # each judge's graded rows, by question id
        "first": load_rows(directory / f"{run}.gradedB.jsonl"),
        "second": load_rows(directory / "j2" / f"{run}.gradedB.jsonl"),
        "third": load_rows(directory / "j3" / f"{run}.gradedB.jsonl"),
    }
    out_a, out_b, left_a, left_b = [], [], 0, 0
    for qid in answer_ids:
        r = judged["first"].get(qid)
        if r is None:  # the first judge gave no verdict: no row, and no number check either
            left_a += 1
            left_b += 1
            continue
        if r.get("grade_by") != "judge":  # refused or hidden-filing row: nothing to vote on
            out_a.append(r)
            out_b.append(r)
            continue
        votes = {}
        for j in JUDGES:
            other = judged[j].get(qid)
            if other is not None and other.get("grade_by") == "judge":
                if other["pred"] != r["pred"]:  # a stale copy would mix two different answers
                    raise SystemExit(f"{run} {qid}: the {j} judge saw a different answer text")
                votes[j] = other["grade"]
        vote = majority(votes) if len(votes) == len(JUDGES) else None
        if vote is None:
            left_b += 1
        else:
            out_b.append({**r, "grade": vote, "grade_by": "majority", "judges": votes})
        if r["numeric_match"]:  # method A: the code's check, when it says correct, decides
            out_a.append({**r, "grade": "correct", "grade_by": "numeric", "judges": votes})
        elif vote is None:
            left_a += 1
        else:
            out_a.append({**r, "grade": vote, "grade_by": "majority", "judges": votes})

    for suffix, out in ((".graded3.jsonl", out_a), (".graded3B.jsonl", out_b)):
        with (directory / f"{run}{suffix}").open("w") as f:
            f.writelines(json.dumps(r) + "\n" for r in out)
    return {
        "answers": len(answer_ids),
        "A": sum(r["grade"] == "correct" for r in out_a),
        "B": sum(r["grade"] == "correct" for r in out_b),
        "refused": sum(r["grade"] == "refused" for r in out_a),
        "left_a": left_a,
        "left_b": left_b,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="run names, e.g. test_shared_haiku55")
    ap.add_argument("--dir", type=Path, default=ROOT / "outputs" / "answers_v2")
    a = ap.parse_args()
    print("| run | answers | correct, A | correct, B | refused | left out of A | left out of B |")
    print("|---|---|---|---|---|---|---|")
    for run in a.runs:
        t = grade_run(a.dir, run)
        print(
            f"| {run} | {t['answers']} | {t['A']} | {t['B']} | {t['refused']} "
            f"| {t['left_a']} | {t['left_b']} |"
        )


if __name__ == "__main__":
    main()
