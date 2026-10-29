"""Gold pages given vs normal retrieval, same model and judge. Writes reports/oracle.md."""

import json

from docs_rag.config import ROOT

RUNS = ROOT / "outputs" / "answers"
BASE = "shared_dense_Qwen3-Reranker-0.6B_gemma-4-26B-A4B-it-AWQ-4bit"


def counts(path) -> str:
    rows = [json.loads(line) for line in path.open()]
    pct = {
        g: 100 * sum(r["grade"] == g for r in rows) / len(rows)
        for g in ["correct", "incorrect", "refused"]
    }
    return f"{len(rows)} | {pct['correct']:.1f}% | {pct['incorrect']:.1f}% | {pct['refused']:.1f}%"


def main() -> None:
    md = ["| Split | Passages given | n | Correct | Wrong | Refused |", "|---|---|---|---|---|---|"]
    for split in ["dev", "test"]:
        md.append(
            f"| {split} | our retrieval (top 5) | {counts(RUNS / f'{split}_{BASE}.graded.jsonl')} |"
        )
        md.append(
            f"| {split} | gold pages (top 5) | "
            f"{counts(RUNS / f'{split}_{BASE}_oracle.graded.jsonl')} |"
        )
    text = "Gold-page diagnostic (Gemma 4 26B, judge Qwen3-VL-8B)\n\n" + "\n".join(md) + "\n"
    (ROOT / "reports" / "oracle.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
