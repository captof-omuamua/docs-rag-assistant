"""README figure: this project's FinanceBench accuracy next to published results.

Run: python scripts/make_figures.py   ->  docs/images/results.png
Numbers: ours from reports/ (test split, 102 questions); published from the papers and posts
cited in the README. Setups differ (see README caveats), so this is context, not a leaderboard.
"""

import matplotlib.pyplot as plt

from docs_rag.config import ROOT

OURS, OTHERS = "#2a78d6", "#8d8c86"  # validated pair: blue = this project, gray = published
INK, MUTED, SURFACE = "#0b0b0b", "#52514e", "#fcfcfb"

# (label, % correct, is ours, hatched = diagnostic ceiling, not a deployable setup)
ROWS = [
    ("GPT-4-Turbo, whole filing in prompt (2023)", 79.0, False, False),
    ("Gemma 4 given the gold pages (our ceiling)", 71.6, True, True),
    ("This project, question's filing selected", 66.7, True, False),
    ("This project, all 84 filings", 61.8, True, False),
    ("GPT-4o, shared index of 368 filings (2024)", 55.0, False, False),
    ("This project, first version, all filings", 54.9, True, False),
    ("GPT-4, element chunks (Unstructured, 2024)", 53.2, False, False),
    ("GPT-4-Turbo, single-filing index (2023)", 50.0, False, False),
    ("GPT-4-Turbo, shared index (2023)", 19.0, False, False),
]


def main() -> None:
    fig, ax = plt.subplots(figsize=(9, 4.6), dpi=200)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    y = range(len(ROWS))[::-1]
    for yi, (_label, value, ours, hatched) in zip(y, ROWS, strict=True):
        ax.barh(
            yi,
            value,
            height=0.62,
            color=OURS if ours else OTHERS,
            hatch="////" if hatched else None,
            edgecolor=SURFACE,
            linewidth=2,
        )
        ax.text(value + 1, yi, f"{value:.1f}%", va="center", fontsize=9, color=INK)
    ax.set_yticks(list(y), [r[0] for r in ROWS], fontsize=9, color=INK)
    ax.set_xlim(0, 100)
    ax.set_xlabel("% of FinanceBench questions answered correctly", fontsize=9, color=MUTED)
    ax.tick_params(axis="x", colors=MUTED, labelsize=8)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color="#e6e5e0", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#c9c8c1")
    ax.set_title(
        "Local RAG on one laptop GPU vs published results",
        loc="left",
        fontsize=12,
        color=INK,
        pad=12,
    )
    fig.text(
        0.01,
        0.01,
        "Blue: this project (Gemma 4 26B, 4-bit, local; 102 test questions). "
        "Gray: published, mostly GPT-4 class via API. Setups differ; see README.",
        fontsize=7.5,
        color=MUTED,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    out = ROOT / "docs" / "images" / "results.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor=SURFACE)
    print(out)


if __name__ == "__main__":
    main()
