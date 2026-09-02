"""Document loading and chunking.

Pure-Python, no LangChain. Loads text from PDF, TXT, MD files and splits
into overlapping character chunks suitable for embedding.
"""
from __future__ import annotations

import io
from dataclasses import dataclass
from typing import List

from pypdf import PdfReader


@dataclass
class TextChunk:
    text: str
    chunk_index: int
    page: int  # 1-based page number when available; 0 for whole-document files.


SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".markdown"}


def is_supported(filename: str) -> bool:
    ext = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    return ext in SUPPORTED_EXTENSIONS


def _read_pdf(data: bytes) -> List[tuple[int, str]]:
    """Return list of (page_number, page_text) for a PDF."""
    reader = PdfReader(io.BytesIO(data))
    pages: List[tuple[int, str]] = []
    for i, page in enumerate(reader.pages):
        try:
            text = page.extract_text() or ""
        except Exception:
            text = ""
        text = text.strip()
        if text:
            pages.append((i + 1, text))
    return pages


def _read_text(data: bytes) -> List[tuple[int, str]]:
    for encoding in ("utf-8", "utf-16", "latin-1"):
        try:
            return [(1, data.decode(encoding))]
        except UnicodeDecodeError:
            continue
    return [(1, data.decode("utf-8", errors="ignore"))]


def load_document(filename: str, data: bytes) -> List[tuple[int, str]]:
    """Load a document and return list of (page_number, text)."""
    ext = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ext in {".md", ".markdown"}:
        return _read_text(data)
    if ext == ".pdf":
        return _read_pdf(data)
    if ext == ".txt":
        return _read_text(data)
    raise ValueError(f"Unsupported file type: {ext}")


def split_chunks(
    pages: List[tuple[int, str]],
    chunk_size: int,
    chunk_overlap: int,
) -> List[TextChunk]:
    """Split page text into overlapping character chunks, preserving page metadata."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be > 0")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be in [0, chunk_size)")

    chunks: List[TextChunk] = []
    idx = 0
    for page_num, text in pages:
        text = text.strip()
        if not text:
            continue
        start = 0
        n = len(text)
        while start < n:
            end = min(start + chunk_size, n)
            piece = text[start:end].strip()
            if piece:
                chunks.append(TextChunk(text=piece, chunk_index=idx, page=page_num))
                idx += 1
            if end == n:
                break
            start = end - chunk_overlap
    return chunks