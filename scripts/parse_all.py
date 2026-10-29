"""Parse every downloaded filing with Docling. Resumable; logs seconds per page.

Run: make parse   (then: tail -f logs/parse.*.log)
"""

import sys
import time

import pypdfium2

from docs_rag.config import settings
from docs_rag.parse import make_converter, parse_pdf


def main() -> None:
    src = settings.data_dir / "financebench" / "pdfs"
    out = settings.data_dir / "financebench" / "parsed"
    out.mkdir(parents=True, exist_ok=True)
    # Optional "k/n" argument: this worker takes every n-th file starting at k (run n in parallel).
    k, n = map(int, sys.argv[1].split("/")) if len(sys.argv) > 1 else (0, 1)
    pdfs = sorted(src.glob("*.pdf"))[k::n]

    converter = make_converter(ocr=False)
    total_pages, total_s = 0, 0.0
    limit = len(pdfs)
    for i, pdf in enumerate(pdfs, 1):
        if (out / f"{pdf.stem}.json").exists():
            continue
        pages = len(pypdfium2.PdfDocument(pdf))
        t = time.time()
        parse_pdf(converter, pdf, out)
        s = time.time() - t
        total_pages, total_s = total_pages + pages, total_s + s
        print(
            f"[{i}/{limit}] {pdf.stem}: {pages} pages in {s:.0f}s "
            f"({s / pages:.2f} s/page; running avg {total_s / total_pages:.2f})",
            flush=True,
        )
    print("done", flush=True)


if __name__ == "__main__":
    main()
