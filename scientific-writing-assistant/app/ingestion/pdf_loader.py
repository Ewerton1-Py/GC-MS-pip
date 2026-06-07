"""PDF loading via PyMuPDF (fitz)."""

import os
from pathlib import Path
from typing import Dict, List, Optional

from app.utils.logger import get_logger

logger = get_logger(__name__)


class PDFLoadError(Exception):
    pass


def load_pdf(path: str) -> Dict:
    """
    Load a PDF file and extract text + metadata.

    Returns a dict:
        filename   : str
        path       : str (resolved absolute path)
        raw_text   : str (full concatenated text)
        page_count : int
        title      : Optional[str]
        pages      : List[str]  (per-page text)
    """
    try:
        import fitz  # PyMuPDF
    except ImportError:
        raise ImportError("PyMuPDF is required. Install with: pip install PyMuPDF")

    abs_path = str(Path(path).resolve())
    if not os.path.exists(abs_path):
        raise PDFLoadError(f"File not found: {abs_path}")

    filename = Path(abs_path).name
    logger.info(f"Loading PDF: {filename}")

    try:
        doc = fitz.open(abs_path)
    except Exception as exc:
        raise PDFLoadError(f"Failed to open {filename}: {exc}") from exc

    pages: List[str] = []
    for page_num in range(len(doc)):
        page = doc[page_num]
        pages.append(page.get_text("text"))

    raw_text = "\n".join(pages)
    page_count = len(doc)
    title = _extract_title(doc, pages)
    doc.close()

    logger.info(f"  → {page_count} pages, {len(raw_text):,} chars, title={title!r}")

    return {
        "filename": filename,
        "path": abs_path,
        "raw_text": raw_text,
        "page_count": page_count,
        "title": title,
        "pages": pages,
    }


def _extract_title(doc, pages: List[str]) -> Optional[str]:
    """Attempt to extract a paper title from metadata or first-page text."""
    meta = doc.metadata
    if meta and meta.get("title"):
        t = meta["title"].strip()
        if len(t) > 8:
            return t[:250]

    if pages:
        for line in pages[0].split("\n"):
            line = line.strip()
            if len(line) > 20 and not line.lower().startswith(
                ("doi", "http", "vol", "page", "©", "journal", "published", "received")
            ):
                return line[:250]
    return None
