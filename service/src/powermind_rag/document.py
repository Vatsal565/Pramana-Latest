"""PDF reading: page text and page images (PyMuPDF only)."""

from __future__ import annotations

import re
from pathlib import Path

import pymupdf


def document_id_for(path: Path) -> str:
    return re.sub(r"[^a-zA-Z0-9_.-]+", "_", path.stem).strip("_")


def extract_page_texts(pdf_path: Path, sort: bool = True) -> list[str]:
    """Body text per page (index 0 = page 1); sort=True gives reading order."""
    with pymupdf.open(pdf_path) as doc:
        return [page.get_text("text", sort=sort).strip() for page in doc]


def render_pages(pdf_path: Path, output_dir: Path, dpi: int = 150) -> list[Path]:
    """Render every page to PNG once; reuse existing images on later runs."""
    output_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    with pymupdf.open(pdf_path) as doc:
        matrix = pymupdf.Matrix(dpi / 72, dpi / 72)
        for number, page in enumerate(doc, start=1):
            out = output_dir / f"page_{number:04d}.png"
            if not out.exists():
                page.get_pixmap(matrix=matrix, alpha=False).save(str(out))
            paths.append(out)
    return paths
