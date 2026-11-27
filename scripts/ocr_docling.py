"""OCR of guide_integral.pdf with Docling (forced full-page OCR + TableFormer), CPU only.

One Markdown file per page in data/rfe-3.1/ocr_docling/page_XXX.md (resumable: existing pages
are skipped). ~2 GB RAM, ~13 s/page on CPU.
"""
import sys
import time
from pathlib import Path

from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions, TableFormerMode
from docling.document_converter import DocumentConverter, PdfFormatOption

PDF = Path("data/rfe-3.1/source_integrale/guide_integral.pdf")
OUT = Path("data/rfe-3.1/ocr_docling")
OUT.mkdir(parents=True, exist_ok=True)
opts = PdfPipelineOptions(do_ocr=True, do_table_structure=True)
opts.ocr_options.force_full_page_ocr = True
opts.table_structure_options.mode = TableFormerMode.ACCURATE
conv = DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)})
n = int(sys.argv[1]) if len(sys.argv) > 1 else 122
t0 = time.time()
for p in range(1, n + 1):
    f = OUT / f"page_{p:03d}.md"
    if f.exists():
        continue
    doc = conv.convert(str(PDF), page_range=(p, p)).document
    f.write_text(f"<!-- page {p} -->\n\n" + doc.export_to_markdown(), encoding="utf-8")
    print(f"page {p}/{n} ({time.time()-t0:.0f}s)", flush=True)
