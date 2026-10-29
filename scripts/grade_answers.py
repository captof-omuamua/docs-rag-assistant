"""Grade saved predictions: refused / correct / incorrect. Writes <run>.graded.jsonl next to each.

The numeric check runs first; the LLM judge only sees answers it can't confirm. Serve the judge
model (a different model from the generator) on the vLLM port before running:
  MODEL=Qwen/Qwen3-VL-8B-Instruct GPU_UTIL=0.9 scripts/serve_llm.sh &
  python scripts/grade_answers.py outputs/answers/*.jsonl --judge Qwen/Qwen3-VL-8B-Instruct
"""

import argparse
import json
from pathlib import Path

from docs_rag.grade import JUDGE_SCHEMA, JUDGE_SYSTEM, judge_prompt, numeric_match
from docs_rag.llm import chat


def judge(r: dict, provider: str, model: str) -> dict | None:
    """One judge verdict; retry once with more room if the JSON comes back cut off."""
    for max_tokens in (400, 1000):
        try:
            return chat(
                JUDGE_SYSTEM,
                judge_prompt(r["question"], r["gold"], r["pred"]),
                JUDGE_SCHEMA,
                provider,
                model,
                max_tokens=max_tokens,
            ).data
        except json.JSONDecodeError:
            continue
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--judge", required=True)
    ap.add_argument("--provider", default="vllm")
    a = ap.parse_args()

    for path in a.files:
        if path.name.endswith(".graded.jsonl"):
            continue
        out = path.with_suffix(".graded.jsonl")
        graded = {json.loads(line)["id"] for line in out.open()} if out.exists() else set()
        with out.open("a") as f:
            for line in path.open():
                r = json.loads(line)
                if r["id"] in graded:
                    continue
                if r["refused"]:
                    r["grade"], r["grade_by"] = "refused", "-"
                elif not r["unanswerable"] and numeric_match(r["pred"], r["gold"]):
                    r["grade"], r["grade_by"] = "correct", "numeric"
                else:
                    # For unanswerable runs any answer is wrong: the company's filings were hidden.
                    if r["unanswerable"]:
                        r["grade"], r["grade_by"] = "incorrect", "hidden-docs"
                    else:
                        v = judge(r, a.provider, a.judge)
                        if v is None:  # judge failed twice: leave it out, and say so
                            print(f"judge failed on {r['id']}; not graded", flush=True)
                            continue
                        r["grade"], r["grade_by"], r["judge_reason"] = (
                            v["verdict"],
                            "judge",
                            v["reason"],
                        )
                f.write(json.dumps(r) + "\n")
        print(f"graded -> {out}")


if __name__ == "__main__":
    main()
