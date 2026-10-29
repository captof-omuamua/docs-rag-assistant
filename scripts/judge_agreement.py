"""How much can we trust the LLM judge? Re-grade every judge-graded answer with a second,
different judge model and report agreement and Cohen's kappa. Writes reports/judge_agreement.md.

  MODEL=Qwen/Qwen3.5-4B GPU_UTIL=0.9 scripts/serve_llm.sh &
  python scripts/judge_agreement.py --judge Qwen/Qwen3.5-4B
"""

import argparse
import json

from docs_rag.config import ROOT
from docs_rag.grade import JUDGE_SCHEMA, JUDGE_SYSTEM, judge_prompt
from docs_rag.llm import chat


def kappa(a: list[str], b: list[str]) -> float:
    """Cohen's kappa: agreement corrected for the agreement expected by chance."""
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b, strict=True)) / n
    labels = set(a) | set(b)
    expected = sum((a.count(lab) / n) * (b.count(lab) / n) for lab in labels)
    return (observed - expected) / (1 - expected) if expected < 1 else 1.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", required=True)
    a = ap.parse_args()

    rows = [
        json.loads(line)
        for path in sorted((ROOT / "outputs" / "answers").glob("*.graded.jsonl"))
        for line in path.open()
    ]
    judged = [r for r in rows if r["grade_by"] == "judge"]
    first, second = [], []
    for r in judged:
        v = chat(
            JUDGE_SYSTEM,
            judge_prompt(r["question"], r["gold"], r["pred"]),
            JUDGE_SCHEMA,
            "vllm",
            a.judge,
            max_tokens=400,
        ).data
        first.append(r["grade"])
        second.append(v["verdict"])
    agree = sum(x == y for x, y in zip(first, second, strict=True)) / len(judged)
    md = (
        f"Second judge: {a.judge}, on the {len(judged)} answers graded by the first judge.\n\n"
        f"- Agreement: {100 * agree:.1f}%\n- Cohen's kappa: {kappa(first, second):.2f}\n"
        f"- First judge said correct: {first.count('correct')}; second: {second.count('correct')}\n"
    )
    (ROOT / "reports" / "judge_agreement.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
