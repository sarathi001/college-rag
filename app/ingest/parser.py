"""PDF text extraction.

Docling first — it keeps tables and multi-column layout intact, which is what
placement reports and fee structures actually are. PyMuPDF is the fallback for
speed and for PDFs Docling chokes on.
"""
from __future__ import annotations

import logging
import tempfile
from pathlib import Path

logger = logging.getLogger(__name__)


def _title_from_url(url: str) -> str:
    name = url.rstrip("/").split("/")[-1].split("?")[0]
    return name.replace("-", " ").replace("_", " ").removesuffix(".pdf").strip() or url


def _parse_with_docling(path: Path) -> str:
    from docling.document_converter import DocumentConverter

    converter = DocumentConverter()
    result = converter.convert(str(path))
    return result.document.export_to_markdown()


def _parse_with_pymupdf(path: Path) -> str:
    try:
        import pymupdf as fitz          # PyMuPDF 1.24+
    except ImportError:
        import fitz                     # older releases

    parts: list[str] = []
    with fitz.open(str(path)) as doc:
        for page in doc:
            parts.append(page.get_text("text"))
    return "\n\n".join(parts)


def parse_pdf_bytes(data: bytes, url: str) -> tuple[str, str]:
    """Return (text, title) for a PDF fetched from `url`."""
    title = _title_from_url(url)

    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=True) as tmp:
        tmp.write(data)
        tmp.flush()
        path = Path(tmp.name)

        try:
            text = _parse_with_docling(path)
            if text.strip():
                return text, title
            logger.info("Docling returned empty text for %s, trying PyMuPDF", url)
        except Exception as exc:
            logger.warning("Docling failed on %s (%s), trying PyMuPDF", url, exc)

        try:
            return _parse_with_pymupdf(path), title
        except Exception as exc:
            logger.warning("PyMuPDF failed on %s: %s", url, exc)
            return "", title
