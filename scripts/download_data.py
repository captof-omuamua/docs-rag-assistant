"""Download the FinanceBench open set: 150 questions + the 84 filings they ask about.

Writes data/financebench/questions.jsonl and data/financebench/pdfs/<doc_name>.pdf.
Safe to re-run: files already on disk are skipped.
"""

import json
import urllib.request

from docs_rag.config import settings

QUESTIONS_URL = (
    "https://huggingface.co/datasets/PatronusAI/financebench/resolve/main/financebench_merged.jsonl"
)
PDF_URL = "https://raw.githubusercontent.com/patronus-ai/financebench/main/pdfs/{}.pdf"


def fetch(url: str, path) -> None:
    if path.exists() and path.stat().st_size > 0:
        return
    tmp = path.with_suffix(".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.rename(path)


def main() -> None:
    out = settings.data_dir / "financebench"
    (out / "pdfs").mkdir(parents=True, exist_ok=True)

    fetch(QUESTIONS_URL, out / "questions.jsonl")
    rows = [json.loads(line) for line in open(out / "questions.jsonl")]
    docs = sorted({r["doc_name"] for r in rows})
    print(f"{len(rows)} questions over {len(docs)} filings")

    for i, doc in enumerate(docs, 1):
        fetch(PDF_URL.format(doc), out / "pdfs" / f"{doc}.pdf")
        print(f"[{i}/{len(docs)}] {doc}")

    # Guard against Git LFS pointer files (tiny text files instead of PDFs).
    bad = [p.name for p in (out / "pdfs").glob("*.pdf") if open(p, "rb").read(4) != b"%PDF"]
    if bad:
        raise SystemExit(f"Not real PDFs: {bad}")
    print("done")


if __name__ == "__main__":
    main()
