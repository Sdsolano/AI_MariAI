"""
Shared document text extraction for Mao teacher chat and student ask_doc.

Supports pdf, docx, doc, txt, csv, pptx (case-insensitive extensions).

The extractors try lightweight, dependency-friendly libraries first
(python-docx / python-pptx / pypdf) and only fall back to ``unstructured``
when those are unavailable. This keeps DOCX/PPTX reading working in
environments where the heavy ``unstructured`` extra is not installed.
"""
from __future__ import annotations

import csv
import io
import logging
import os
import tempfile
from typing import Optional, Tuple

logger = logging.getLogger(__name__)

DEFAULT_MAX_CHARS = 15000

SUPPORTED_EXTENSIONS = {
    ".pdf",
    ".docx",
    ".doc",
    ".txt",
    ".csv",
    ".pptx",
}


def normalize_extension(filename: Optional[str]) -> str:
    if not filename:
        return ""
    return os.path.splitext(filename)[1].lower()


def is_supported_filename(filename: str) -> bool:
    return normalize_extension(filename) in SUPPORTED_EXTENSIONS


def _extract_pdf_text(path: str) -> str:
    """Try PyMuPDF → pypdf → langchain PyMuPDFLoader."""
    try:
        import fitz  # type: ignore

        parts = []
        with fitz.open(path) as doc:
            for page in doc:
                parts.append(page.get_text("text") or "")
        text = "\n".join(parts).strip()
        if text:
            return text
    except Exception as e:
        logger.warning("PDF extract via pymupdf failed: %s", e)

    try:
        from pypdf import PdfReader

        reader = PdfReader(path)
        parts = [(p.extract_text() or "") for p in reader.pages]
        text = "\n".join(parts).strip()
        if text:
            return text
    except Exception as e:
        logger.warning("PDF extract via pypdf failed: %s", e)

    try:
        from langchain_community.document_loaders import PyMuPDFLoader

        docs = PyMuPDFLoader(path).load()
        text = "\n".join((d.page_content or "") for d in docs).strip()
        if text:
            return text
    except Exception as e:
        logger.warning("PDF extract via PyMuPDFLoader failed: %s", e)

    raise ValueError(
        "No pude extraer texto del PDF. Prueba otro archivo o un DOCX/TXT."
    )


def _extract_docx_text(path: str) -> str:
    """Extract paragraphs + tables from a .docx using python-docx."""
    from docx import Document  # type: ignore

    doc = Document(path)
    parts: list[str] = []
    for para in doc.paragraphs:
        if para.text and para.text.strip():
            parts.append(para.text)
    for table in doc.tables:
        for row in table.rows:
            cells = [(c.text or "").strip() for c in row.cells]
            if any(cells):
                parts.append(" | ".join(cells))
    text = "\n".join(parts).strip()
    if not text:
        raise ValueError("El documento DOCX no contiene texto legible.")
    return text


def _extract_pptx_text(path: str) -> str:
    """Extract text from a .pptx (slides + notes) using python-pptx."""
    from pptx import Presentation  # type: ignore

    prs = Presentation(path)
    parts: list[str] = []
    for slide in prs.slides:
        for shape in slide.shapes:
            if getattr(shape, "has_text_frame", False) and shape.text_frame:
                t = shape.text_frame.text
                if t and t.strip():
                    parts.append(t)
        if slide.has_notes_slide and slide.notes_slide.notes_text_frame:
            t = slide.notes_slide.notes_text_frame.text
            if t and t.strip():
                parts.append(t)
    text = "\n".join(parts).strip()
    if not text:
        raise ValueError("La presentación PPTX no contiene texto legible.")
    return text


def _extract_txt_text(path: str) -> str:
    for encoding in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            with open(path, "r", encoding=encoding) as fh:
                return fh.read()
        except UnicodeDecodeError:
            continue
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        return fh.read()


def _extract_csv_text(path: str) -> str:
    raw = _extract_txt_text(path)
    reader = csv.reader(io.StringIO(raw))
    rows = [" | ".join(cell.strip() for cell in row) for row in reader]
    return "\n".join(rows)


def _extract_with_unstructured(path: str, ext: str) -> str:
    """Last-resort fallback for legacy .doc and other formats."""
    from langchain_community.document_loaders import (
        UnstructuredFileLoader,
        UnstructuredWordDocumentLoader,
    )

    if ext == ".doc":
        loader = UnstructuredWordDocumentLoader(path)
    else:
        loader = UnstructuredFileLoader(path)
    docs = loader.load()
    return "\n".join((d.page_content or "") for d in docs).strip()


def extract_text_from_path(
    path: str,
    filename: Optional[str] = None,
    max_chars: int = DEFAULT_MAX_CHARS,
) -> str:
    ext = normalize_extension(filename or path)
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            "Formato no soportado. Usa PDF, DOC, DOCX, TXT, CSV o PPTX."
        )

    if ext == ".pdf":
        text = _extract_pdf_text(path)
    elif ext == ".docx":
        text = _extract_docx_text(path)
    elif ext == ".pptx":
        text = _extract_pptx_text(path)
    elif ext == ".txt":
        text = _extract_txt_text(path)
    elif ext == ".csv":
        text = _extract_csv_text(path)
    else:  # .doc legacy
        try:
            text = _extract_with_unstructured(path, ext)
        except Exception as e:  # pragma: no cover - depends on optional deps
            raise ValueError(
                "No pude leer el archivo .doc. Guárdalo como .docx y vuelve a intentar."
            ) from e

    text = (text or "").strip()
    if not text:
        raise ValueError("No pude extraer texto del documento.")
    if max_chars and len(text) > max_chars:
        text = text[:max_chars]
    return text


async def extract_text_from_upload(
    file_bytes: bytes,
    filename: str,
    max_chars: int = DEFAULT_MAX_CHARS,
) -> Tuple[str, str]:
    """
    Write upload to a temp file, extract text, clean up.
    Returns (text, original_filename).
    """
    ext = normalize_extension(filename)
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            "Formato no soportado. Usa PDF, DOC, DOCX, TXT, CSV o PPTX."
        )

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
            tmp.write(file_bytes)
            tmp_path = tmp.name
        text = extract_text_from_path(tmp_path, filename=filename, max_chars=max_chars)
        return text, filename
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError as e:
                logger.warning("Could not remove temp doc %s: %s", tmp_path, e)
