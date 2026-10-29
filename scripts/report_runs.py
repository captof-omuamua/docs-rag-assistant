"""Compare graded runs side by side: correct / wrong / refused and end-to-end time.

Run: python scripts/report_runs.py outputs/answers/dev_v6_*.graded.jsonl
"""

import json
import statistics
import sys
from pathlib import Path


def main() -> None:
    print("| Run | n | Correct | Wrong | Refused | p50 s | p95 s |")
    print("|---|---|---|---|---|---|---|")
    for path in map(Path, sys.argv[1:]):
        rows = [json.loads(line) for line in path.open()]
        n = len(rows)
        pct = {
            g: 100 * sum(r["grade"] == g for r in rows) / n
            for g in ["correct", "incorrect", "refused"]
        }
        wall = sorted(r.get("wall_s", r["seconds"]) for r in rows)
        p95 = wall[int(0.95 * (n - 1))]
        print(
            f"| {path.name.removesuffix('.graded.jsonl')} | {n} | {pct['correct']:.1f}% | "
            f"{pct['incorrect']:.1f}% | {pct['refused']:.1f}% | "
            f"{statistics.median(wall):.1f} | {p95:.1f} |"
        )


if __name__ == "__main__":
    main()
