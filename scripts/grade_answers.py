"""Grade saved predictions: refused / correct / incorrect. Writes a graded file next to each.

Mode a (default, the v1 rule): the numeric check runs first; the LLM judge only sees answers it
can't confirm. Output: <run>.graded.jsonl
Mode b: the judge decides every non-refused answer; the numeric check is still recorded in the
field numeric_match. Output: <run>.gradedB.jsonl (never collides with mode a).

Serve the judge model (a different model from the generator) on the vLLM port before running:
  MODEL=Qwen/Qwen3-VL-8B-Instruct GPU_UTIL=0.9 scripts/serve_llm.sh &
  python scripts/grade_answers.py outputs/answers_v2/*.jsonl --judge Qwen/Qwen3-VL-8B-Instruct
  python scripts/grade_answers.py outputs/answers_v2/*.jsonl --judge ... --mode b
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from docs_rag.grade import JUDGE_SCHEMA, JUDGE_SYSTEM, judge_prompt, numeric_match

SKIP_SUFFIXES = (
    ".hits.jsonl",
    ".graded.jsonl",
    ".gradedB.jsonl",
    ".graded3.jsonl",  # majority-of-three files written by majority_grade.py
    ".graded3B.jsonl",
    ".control.jsonl",
)
SUFFIX = {"a": ".graded.jsonl", "b": ".gradedB.jsonl"}


def judge(r: dict, provider: str, model: str) -> dict | None:
    """One judge verdict; retry once with more room if the JSON comes back cut off."""
    # imported here so the helpers load without the model stack
    from docs_rag.llm import LLMError, chat, set_context

    set_context(step="judge", qid=r.get("id"))  # so the call log says this was a judge call
    # On the Claude API the model's thinking counts toward the limit, so it needs more room.
    budgets = (2000, 4000) if provider == "anthropic" else (400, 1000)
    for max_tokens in budgets:
        try:
            return chat(
                JUDGE_SYSTEM,
                judge_prompt(r["question"], r["gold"], r["pred"]),
                JUDGE_SCHEMA,
                provider,
                model,
                max_tokens=max_tokens,
            ).data
        except (json.JSONDecodeError, LLMError):  # cut-off or bad JSON: retry with more room
            continue
    return None


def is_graded_file(path: Path) -> bool:
    return path.name.endswith(SKIP_SUFFIXES)


def out_path(path: Path, mode: str) -> Path:
    """<run>.jsonl -> <run>.graded.jsonl (mode a) or <run>.gradedB.jsonl (mode b)."""
    return path.with_name(path.name.removesuffix(".jsonl") + SUFFIX[mode])


def grade_row(r: dict, mode: str, judge_fn) -> dict | None:
    """Return the graded row, or None when the judge failed twice. judge_fn(r) -> verdict dict."""
    if r["refused"]:
        r["grade"], r["grade_by"] = "refused", "-"
        if mode == "b":
            r["numeric_match"] = False
        return r
    # For unanswerable runs any answer is wrong: the company's filings were hidden.
    if r["unanswerable"]:
        r["grade"], r["grade_by"] = "incorrect", "hidden-docs"
        if mode == "b":
            r["numeric_match"] = False
        return r
    code_ok = numeric_match(r["pred"], r["gold"])
    if mode == "b":
        r["numeric_match"] = code_ok  # kept so the grading control can compare code and judge
    elif code_ok:
        r["grade"], r["grade_by"] = "correct", "numeric"
        return r
    v = judge_fn(r)
    if v is None:
        return None
    r["grade"], r["grade_by"], r["judge_reason"] = v["verdict"], "judge", v["reason"]
    return r


def grade_file(path: Path, mode: str, judge_fn, workers: int = 1) -> Path:
    """Grade the rows not graded yet. workers > 1 sends that many judge calls at the same time."""
    out = out_path(path, mode)
    graded = {json.loads(line)["id"] for line in out.open()} if out.exists() else set()
    todo = [r for r in map(json.loads, path.open()) if r["id"] not in graded]
    with out.open("a") as f, ThreadPoolExecutor(max_workers=workers) as pool:
        # map() returns results in input order, so the file's row order is the same at any speed
        results = pool.map(lambda r: grade_row(r, mode, judge_fn), todo)
        for r, g in zip(todo, results, strict=True):
            if g is None:  # judge failed twice: leave it out, and say so
                print(f"judge failed on {r['id']}; not graded", flush=True)
                continue
            f.write(json.dumps(g) + "\n")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--judge", required=True)
    ap.add_argument("--provider", default="vllm")
    ap.add_argument("--mode", choices=["a", "b"], default="a")
    ap.add_argument("--workers", type=int, default=1, help="judge calls sent at the same time")
    a = ap.parse_args()

    for path in a.files:
        if is_graded_file(path):
            continue
        out = grade_file(path, a.mode, lambda r: judge(r, a.provider, a.judge), a.workers)
        print(f"graded -> {out}")


if __name__ == "__main__":
    main()
