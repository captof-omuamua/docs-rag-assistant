"""How much can we trust the LLM judge? Re-grade every judge-graded answer with a second,
different judge model and report agreement and Cohen's kappa.

  MODEL=Qwen/Qwen3.5-4B GPU_UTIL=0.9 scripts/serve_llm.sh &
  python scripts/judge_agreement.py --judge Qwen/Qwen3.5-4B
  python scripts/judge_agreement.py --judge Qwen/Qwen3.5-4B \
      outputs/answers_v2/dev_shared_*.graded.jsonl --out reports/v2/judge_agreement_dev.md

With no files it reads every graded file in outputs/answers and writes reports/judge_agreement.md.
"""

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from docs_rag.config import ROOT
from docs_rag.grade import JUDGE_SCHEMA, JUDGE_SYSTEM, judge_prompt
from docs_rag.llm import LLMError, chat


def kappa(a: list[str], b: list[str]) -> float:
    """Cohen's kappa: agreement corrected for the agreement expected by chance."""
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b, strict=True)) / n
    labels = set(a) | set(b)
    expected = sum((a.count(lab) / n) * (b.count(lab) / n) for lab in labels)
    return (observed - expected) / (1 - expected) if expected < 1 else 1.0


def second_verdict(r: dict, judge: str) -> str | None:
    """The second judge's verdict for one answer; None if it fails twice (the row is left out)."""
    for _ in range(2):
        try:
            reply = chat(
                JUDGE_SYSTEM,
                judge_prompt(r["question"], r["gold"], r["pred"]),
                JUDGE_SCHEMA,
                "vllm",
                judge,
                max_tokens=400,
            )
            return reply.data["verdict"]
        except LLMError:
            continue
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*", type=Path, help="graded files (default: outputs/answers)")
    ap.add_argument("--judge", required=True)
    ap.add_argument("--out", type=Path, default=ROOT / "reports" / "judge_agreement.md")
    ap.add_argument("--workers", type=int, default=1, help="judge calls sent at the same time")
    a = ap.parse_args()

    paths = a.files or sorted((ROOT / "outputs" / "answers").glob("*.graded.jsonl"))
    rows = [json.loads(line) for path in paths for line in path.open()]
    judged = [r for r in rows if r["grade_by"] == "judge"]
    first, second, left_out = [], [], 0
    with ThreadPoolExecutor(max_workers=a.workers) as pool:  # map() keeps the input order
        verdicts = list(pool.map(lambda r: second_verdict(r, a.judge), judged))
    for r, verdict in zip(judged, verdicts, strict=True):
        if verdict is None:
            left_out += 1
            continue
        first.append(r["grade"])
        second.append(verdict)
    if not first:
        sys.exit("no judge-graded answers to compare")
    agree = sum(x == y for x, y in zip(first, second, strict=True)) / len(first)
    md = (
        f"Second judge: {a.judge}, on the {len(first)} answers graded by the first judge.\n\n"
        f"- Agreement: {100 * agree:.1f}%\n- Cohen's kappa: {kappa(first, second):.2f}\n"
        f"- First judge said correct: {first.count('correct')}; second: {second.count('correct')}\n"
        f"- Files: {len(paths)}; answers left out because the second judge failed: {left_out}\n"
    )
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(md)
    print(md)


if __name__ == "__main__":
    main()
