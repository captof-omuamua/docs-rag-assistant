"""Summarise graded runs into reports/answers.md and reports/answers.json.

Gate-1 threshold: every run was made with threshold 0 and kept the top reranker score, so a
threshold t just turns "top_score < t" rows into refusals. t is chosen on DEV (shared answerable
+ shared unanswerable) to maximise (correct - wrong answers), then applied unchanged to test.
"""

import json
import statistics

from docs_rag.config import ROOT

RUNS = ROOT / "outputs" / "answers"
MODEL = "Qwen3-Reranker-0.6B_gemma-4-26B-A4B-it-AWQ-4bit"


def load(split: str, scope: str, unans: bool = False) -> list[dict]:
    name = f"{split}_{scope}_dense_{MODEL}{'_unans' if unans else ''}.graded.jsonl"
    return [json.loads(line) for line in (RUNS / name).open()]


def apply_threshold(rows: list[dict], t: float) -> list[dict]:
    return [{**r, "grade": "refused"} if r["top_score"] < t else r for r in rows]


def net(rows: list[dict]) -> int:
    return sum(r["grade"] == "correct" for r in rows) - sum(r["grade"] == "incorrect" for r in rows)


def pick_threshold(dev_ans: list[dict], dev_unans: list[dict]) -> float:
    candidates = sorted({0.0} | {r["top_score"] for r in dev_ans + dev_unans})
    return max(
        candidates,
        key=lambda t: (net(apply_threshold(dev_ans, t)) + net(apply_threshold(dev_unans, t)), -t),
    )


def summary(rows: list[dict]) -> dict:
    n = len(rows)
    pct = lambda g: round(100 * sum(r["grade"] == g for r in rows) / n, 1)  # noqa: E731
    secs = sorted(r["seconds"] for r in rows if r["seconds"])
    return {
        "n": n,
        "correct_%": pct("correct"),
        "incorrect_%": pct("incorrect"),
        "refused_%": pct("refused"),
        "judge_used": sum(r["grade_by"] == "judge" for r in rows),
        "llm_p50_s": round(statistics.median(secs), 2) if secs else None,
        "llm_p95_s": round(secs[int(0.95 * (len(secs) - 1))], 2) if secs else None,
        "cost_usd": round(sum(r["cost_usd"] for r in rows), 4),
    }


def main() -> None:
    t = pick_threshold(load("dev", "shared"), load("dev", "shared", unans=True))
    out = {"threshold": t, "runs": []}
    for split in ["dev", "test"]:
        for scope, unans, label in [
            ("shared", False, "All 84 filings in one index"),
            ("single", False, "Question's own filing only"),
            ("shared", True, "Company's filings hidden (should refuse)"),
        ]:
            raw = load(split, scope, unans)
            for gate, rows in [("no gate 1", raw), (f"gate 1 at {t:.3f}", apply_threshold(raw, t))]:
                row = {"split": split, "setting": label, "gate": gate, **summary(rows)}
                if not unans:
                    for qt in ["metrics-generated", "domain-relevant", "novel-generated"]:
                        sub = [r for r in rows if r["question_type"] == qt]
                        row[f"{qt}_correct_%"] = summary(sub)["correct_%"]
                out["runs"].append(row)

    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "answers.json").write_text(json.dumps(out, indent=1))
    cols = [
        "split",
        "setting",
        "gate",
        "n",
        "correct_%",
        "incorrect_%",
        "refused_%",
        "judge_used",
        "llm_p50_s",
        "llm_p95_s",
        "cost_usd",
    ]
    md = [
        f"Gate-1 threshold chosen on dev: {t:.3f}\n",
        "| " + " | ".join(cols) + " |",
        "|" + "---|" * len(cols),
    ]
    md += ["| " + " | ".join(str(r[c]) for c in cols) + " |" for r in out["runs"]]
    (ROOT / "reports" / "answers.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
