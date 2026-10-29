"""PDF -> DoclingDocument JSON, one file per document, cached on disk.

OCR is off by default (FinanceBench filings have a text layer). With ocr=True, Docling runs
RapidOCR only on bitmap regions, which covers scanned pages without system packages.
"""

import json
from pathlib import Path

from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions, RapidOcrOptions
from docling.document_converter import DocumentConverter, PdfFormatOption


def make_converter(ocr: bool = False) -> DocumentConverter:
    opts = PdfPipelineOptions(
        do_ocr=ocr,
        ocr_options=RapidOcrOptions(),
        do_table_structure=True,
        accelerator_options=AcceleratorOptions(device=AcceleratorDevice.CUDA),
    )
    return DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)}
    )


def parse_pdf(converter: DocumentConverter, pdf: Path, out_dir: Path) -> Path:
    out = out_dir / f"{pdf.stem}.json"
    if not out.exists():
        doc = converter.convert(pdf).document
        out.write_text(json.dumps(doc.export_to_dict()))
    return out
