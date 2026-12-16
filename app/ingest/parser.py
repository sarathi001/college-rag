"""PDF text extraction.

PyMuPDF does the work for every PDF: it reads the text layer near-instantly
and finds tables (cutoff ranks, fee structures, placement counts) and writes
them as markdown, so rows and columns survive into the index.

Docling is used only for OCR of scanned PDFs, which have no text layer at
all. Running Docling on every PDF made one college's refresh take 93 minutes,
41 of them in Docling, for text PyMuPDF reads the same in under a second.

Long PDFs (syllabus books, regulations, compliance filings) are read only up
to LONG_PDF_PAGES_READ pages. Their opening pages hold what students ask
about: the semester-wise course structure, the attendance and credit rules.
A 374-page syllabus book otherwise became over a thousand chunks.
"""
from __future__ import annotations

import logging
import tempfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from urllib.parse import unquote

logger = logging.getLogger(__name__)

# A PDF longer than this is read only for its first LONG_PDF_PAGES_READ pages.
LONG_PDF_PAGES = 30
LONG_PDF_PAGES_READ = 20
# A page with less text than this is treated as a scan that needs OCR.
MIN_PAGE_TEXT_CHARS = 50


@dataclass
class PdfText:
    text: str
    title: str
    pages: int            # pages in the whole PDF
    pages_read: int
    scanned_pages: int    # pages read that had no text layer

    @property
    def is_scan(self) -> bool:
        """Mostly image pages: only OCR will get the text out."""
        return self.pages_read > 0 and self.scanned_pages * 2 >= self.pages_read


def _title_from_url(url: str) -> str:
    name = unquote(url.rstrip("/").split("/")[-1].split("?")[0])
    return name.replace("-", " ").replace("_", " ").removesuffix(".pdf").strip() or url


def _page_text_with_tables(page) -> str:
    """Page text, with any tables written as markdown instead of loose words."""
    import pymupdf

    try:
        tables = page.find_tables().tables
    except Exception:  # table detection is a nicety, never a reason to fail
        tables = []
    if not tables:
        return page.get_text("text")

    boxes = [pymupdf.Rect(t.bbox) for t in tables]
    parts = [
        block[4]
        for block in page.get_text("blocks")
        if block[6] == 0  # text blocks, not images
        and not any(pymupdf.Rect(block[:4]).intersects(box) for box in boxes)
    ]
    for table in tables:
        try:
            parts.append(table.to_markdown())
        except Exception:
            pass
    return "\n".join(parts)


def read_pdf(data: bytes, url: str) -> PdfText:
    """Fast text-layer read of a PDF. Never raises: a bad file reads as empty."""
    import pymupdf

    title = _title_from_url(url)
    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except Exception as exc:
        logger.info("Not a readable PDF %s: %s", url, exc)
        return PdfText("", title, 0, 0, 0)

    with doc:
        meta_title = (doc.metadata or {}).get("title") or ""
        # PDF metadata titles are often junk like "Microsoft Word - doc1".
        if meta_title.strip() and "microsoft" not in meta_title.lower():
            title = meta_title.strip()
        total = len(doc)
        limit = LONG_PDF_PAGES_READ if total > LONG_PDF_PAGES else total
        parts: list[str] = []
        scanned = 0
        for page in doc.pages(0, limit):
            text = _page_text_with_tables(page)
            if len(text.strip()) < MIN_PAGE_TEXT_CHARS:
                scanned += 1
            parts.append(text)

    if total > LONG_PDF_PAGES:
        logger.info("%s: read first %d of %d pages", url, limit, total)
    return PdfText("\n\n".join(parts), title, total, limit, scanned)


@lru_cache(maxsize=1)
def _ocr_converter():
    """Built once: construction loads Docling's layout and OCR models."""
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    options = PdfPipelineOptions(do_ocr=True, do_table_structure=True)
    return DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)}
    )


def ocr_pdf(data: bytes, url: str) -> str:
    """OCR a scanned PDF with Docling. Slow: call only when read_pdf found a scan."""
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=True) as tmp:
        tmp.write(data)
        tmp.flush()
        try:
            from app.gpu import GPU_LOCK

            with GPU_LOCK:
                result = _ocr_converter().convert(str(Path(tmp.name)))
            return result.document.export_to_markdown()
        except Exception as exc:
            logger.warning("OCR failed on %s: %s", url, exc)
            return ""
