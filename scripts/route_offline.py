"""Two fixed routing rules, computed from graded files only (no model calls).

Rule 1: take the local model's row; if it refused, take Sonnet's row instead.
Rule 2: if the local and Haiku answers are both not refused and their figures match, take the
        local row; otherwise take Opus's row.
Figures "agree" per figures_agree: every figure of the answer with fewer figures is found in
the other, years ignored, same scale factors as the grader.

  python scripts/route_offline.py --split dev --local L.graded.jsonl --haiku H.graded.jsonl \
      --sonnet S.graded.jsonl --opus O.graded.jsonl
"""

import argparse
import json
from pathlib import Path

from docs_rag.config import ROOT
from docs_rag.grade import SCALES
from docs_rag.metrics import numbers


def load(path: Path) -> dict[str, dict]:
    return {r["id"]: r for r in map(json.loads, path.open())}


def figures(text: str) -> set[float]:
    """Numbers in an answer, without zero and without years (1990-2030)."""
    return {n for n in numbers(text) if n != 0 and not (n.is_integer() and 1990 <= n <= 2030)}


def figures_agree(a: str, b: str, tol: float = 0.01) -> bool:
    """True when every figure of the answer with fewer figures appears in the other answer.

    Scale factors (x100, x1000 and inverses) are allowed, as in grade.numeric_match. No length
    limit, so long answers can agree.
    """
    fa, fb = figures(a), figures(b)
    if not fa or not fb:
        return False
    small, large = (fa, fb) if len(fa) <= len(fb) else (fb, fa)
    return all(any(abs(x * s - y) <= tol * abs(y) for s in SCALES for y in large) for x in small)


def figures_match(a: dict, b: dict) -> bool:
    return figures_agree(a["pred"], b["pred"])


def refused(r: dict) -> bool:
    return r["grade"] == "refused"


def rule1(local: dict, sonnet: dict) -> tuple[dict, bool]:
    """(chosen row, passed on to the bigger model?)"""
    return (sonnet, True) if refused(local) else (local, False)


def rule2(local: dict, haiku: dict, opus: dict) -> tuple[dict, bool]:
    agree = not refused(local) and not refused(haiku) and figures_match(local, haiku)
    return (local, False) if agree else (opus, True)


def summarise(chosen: list[dict], passed: list[bool], cost_usd: float) -> dict:
    n = len(chosen)
    pct = lambda g: round(100 * sum(r["grade"] == g for r in chosen) / n, 1) if n else None  # noqa: E731
    return {
        "n": n,
        "correct_%": pct("correct"),
        "wrong_%": pct("incorrect"),
        "refused_%": pct("refused"),
        "passed_on_%": round(100 * sum(passed) / n, 1) if n else None,
        "api_usd_per_1000": round(1000 * cost_usd / n, 2) if n else None,
    }


def route(local, haiku, sonnet, opus) -> dict:
    """All inputs are {id: row}; only ids present in every file are used."""
    ids = sorted(set(local) & set(haiku) & set(sonnet) & set(opus))
    out = {}
    picks = [rule1(local[i], sonnet[i]) for i in ids]
    cost = sum(sonnet[i].get("usd") or 0 for i, (_, p) in zip(ids, picks, strict=True) if p)
    out["rule1"] = summarise([c for c, _ in picks], [p for _, p in picks], cost)
    picks = [rule2(local[i], haiku[i], opus[i]) for i in ids]
    cost = sum(haiku[i].get("usd") or 0 for i in ids)
    cost += sum(opus[i].get("usd") or 0 for i, (_, p) in zip(ids, picks, strict=True) if p)
    out["rule2"] = summarise([c for c, _ in picks], [p for _, p in picks], cost)
    return out


def to_markdown(split: str, res: dict) -> str:
    names = {
        "rule1": "1: local, Sonnet if it refused",
        "rule2": "2: local if Haiku agrees, else Opus",
    }
    lines = [
        f"# Routing on {split} (from saved answers)\n",
        "| rule | n | correct % | wrong % | refused % | passed on % | API $ per 1,000 |",
        "|---|---|---|---|---|---|---|",
    ]
    for k, label in names.items():
        r = res[k]
        lines.append(
            f"| {label} | {r['n']} | {r['correct_%']} | {r['wrong_%']} | {r['refused_%']} | "
            f"{r['passed_on_%']} | {r['api_usd_per_1000']} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    for k in ("local", "haiku", "sonnet", "opus"):
        ap.add_argument(f"--{k}", required=True, type=Path, help=f"graded file of the {k} run")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "reports" / "v2")
    a = ap.parse_args()

    res = route(load(a.local), load(a.haiku), load(a.sonnet), load(a.opus))
    a.out_dir.mkdir(parents=True, exist_ok=True)
    (a.out_dir / f"routing_{a.split}.json").write_text(json.dumps(res, indent=1))
    md = to_markdown(a.split, res)
    (a.out_dir / f"routing_{a.split}.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
