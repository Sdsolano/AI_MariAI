"""Institutional template channel (F08) with format-preserving fill.

The DOCX path edits only the text nodes of the original package
(``<w:t>`` values), so styles, tables, logos, headers and footers are kept.
XLSX uses openpyxl cell replacement. PDFs without form fields are reported as
unsupported instead of pretending an exact Word-equivalent is produced.
"""
from __future__ import annotations

import io
import re
import zipfile
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple
from xml.sax.saxutils import escape

from sqlalchemy.orm import Session

from app.copilot import repo
from app.copilot.models import GeneratedDocument, InstitutionalTemplate

PLACEHOLDER_RE = re.compile(r"({{\s*([\w\.\-]+)\s*}}|\$\{\s*([\w\.\-]+)\s*\}|\[\[\s*([\w\.\-]+)\s*\]\])")
DOCX_TEXT_RE = re.compile(r"(<w:t[^>]*>)(.*?)(</w:t>)", re.DOTALL)


def detect_format(filename: str) -> str:
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ext == "docx":
        return "docx"
    if ext == "xlsx":
        return "xlsx"
    if ext == "pdf":
        return "pdf"
    raise ValueError("Formato no soportado. Usa DOCX, XLSX o PDF.")


def _placeholder_key(match: re.Match) -> str:
    return match.group(2) or match.group(3) or match.group(4) or ""


def extract_fields(filename: str, content: bytes) -> List[str]:
    fmt = detect_format(filename)
    found: set[str] = set()
    if fmt == "docx":
        with zipfile.ZipFile(io.BytesIO(content)) as zf:
            for name in zf.namelist():
                if name.startswith("word/") and name.endswith(".xml"):
                    xml = zf.read(name).decode("utf-8", errors="ignore")
                    for text in DOCX_TEXT_RE.findall(xml):
                        found.update(_placeholder_key(m) for m in PLACEHOLDER_RE.finditer(text[1]))
        return sorted(f for f in found if f)
    if fmt == "xlsx":
        from openpyxl import load_workbook

        wb = load_workbook(io.BytesIO(content), data_only=False)
        for ws in wb.worksheets:
            for row in ws.iter_rows():
                for cell in row:
                    if isinstance(cell.value, str):
                        found.update(_placeholder_key(m) for m in PLACEHOLDER_RE.finditer(cell.value))
        return sorted(f for f in found if f)
    if fmt == "pdf":
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(content))
        try:
            fields = reader.get_fields() or {}
            return sorted(fields.keys())
        except Exception:
            return []
    return sorted(found)


def _value_for(key: str, values: Dict[str, Any]) -> str:
    if key in values:
        val = values[key]
    elif "." in key:
        parts = key.split(".")
        cur: Any = values
        for part in parts:
            if isinstance(cur, dict) and part in cur:
                cur = cur[part]
            else:
                cur = None
                break
        val = cur
    else:
        val = None
    if val is None:
        return ""
    if isinstance(val, (dict, list)):
        return str(val)
    return str(val)


def _fill_docx(content: bytes, values: Dict[str, Any]) -> Tuple[bytes, Dict[str, Any]]:
    included = []
    input_zip = zipfile.ZipFile(io.BytesIO(content))
    output = io.BytesIO()
    remaining: set[str] = set()
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as out_zip:
        for item in input_zip.infolist():
            data = input_zip.read(item.filename)
            if item.filename.startswith("word/") and item.filename.endswith(".xml"):
                xml = data.decode("utf-8")

                def repl_text(tmatch: re.Match) -> str:
                    inner = tmatch.group(2)
                    def repl_ph(pmatch: re.Match) -> str:
                        key = _placeholder_key(pmatch)
                        return escape(_value_for(key, values))
                    new_inner = PLACEHOLDER_RE.sub(repl_ph, inner)
                    for m in PLACEHOLDER_RE.finditer(new_inner):
                        remaining.add(_placeholder_key(m))
                    return tmatch.group(1) + new_inner + tmatch.group(3)

                xml = DOCX_TEXT_RE.sub(repl_text, xml)
                data = xml.encode("utf-8")
                included.append(item.filename)
            out_zip.writestr(item, data)
    return output.getvalue(), {"parts": included, "unfilled": sorted(remaining)}


def _fill_xlsx(content: bytes, values: Dict[str, Any]) -> Tuple[bytes, Dict[str, Any]]:
    from openpyxl import load_workbook

    wb = load_workbook(io.BytesIO(content), data_only=False)
    filled = 0
    remaining: set[str] = set()
    for ws in wb.worksheets:
        for row in ws.iter_rows():
            for cell in row:
                if isinstance(cell.value, str) and PLACEHOLDER_RE.search(cell.value):
                    def repl(m: re.Match) -> str:
                        return _value_for(_placeholder_key(m), values)
                    new_val = PLACEHOLDER_RE.sub(repl, cell.value)
                    for m in PLACEHOLDER_RE.finditer(new_val):
                        remaining.add(_placeholder_key(m))
                    cell.value = new_val
                    filled += 1
    out = io.BytesIO()
    wb.save(out)
    return out.getvalue(), {"cells_filled": filled, "unfilled": sorted(remaining)}


def _fill_pdf(content: bytes, values: Dict[str, Any]) -> Tuple[bytes, Dict[str, Any]]:
    from pypdf import PdfReader, PdfWriter

    reader = PdfReader(io.BytesIO(content))
    fields = reader.get_fields() or {}
    if not fields:
        raise ValueError(
            "El PDF no tiene campos de formulario rellenables. No se promete un "
            "DOCX equivalente; adjunta el editable o pide una conversión con aviso."
        )
    writer = PdfWriter()
    writer.append(reader)
    mapped = {k: _value_for(k, values) for k in fields.keys()}
    for page in writer.pages:
        writer.update_page_form_field_values(page, mapped)
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue(), {"fields_filled": len(mapped)}


def add_template(
    db: Session,
    *,
    institution_id: str,
    name: str,
    filename: str,
    content: bytes,
    doc_type: str = "documento",
    is_institutional: bool = False,
    owner_id: Optional[str] = None,
    version: Optional[int] = None,
) -> Dict[str, Any]:
    fmt = detect_format(filename)
    existing = (
        db.query(InstitutionalTemplate)
        .filter(
            InstitutionalTemplate.institution_id == institution_id,
            InstitutionalTemplate.name == name,
        )
        .order_by(InstitutionalTemplate.version.desc())
        .first()
    )
    next_version = version or ((existing.version + 1) if existing else 1)
    if existing and next_version <= existing.version:
        next_version = existing.version + 1
    db.query(InstitutionalTemplate).filter(
        InstitutionalTemplate.institution_id == institution_id,
        InstitutionalTemplate.name == name,
        InstitutionalTemplate.is_active.is_(True),
    ).update({InstitutionalTemplate.is_active: False})
    row = InstitutionalTemplate(
        institution_id=institution_id,
        doc_type=doc_type,
        name=name,
        version=next_version,
        filename=filename,
        content=content,
        is_institutional=is_institutional,
        owner_id=owner_id,
        is_active=True,
    )
    db.add(row)
    db.flush()
    return {
        "id": row.id,
        "name": row.name,
        "version": row.version,
        "format": fmt,
        "fields": extract_fields(filename, content),
        "is_institutional": row.is_institutional,
    }


def list_templates(db: Session, institution_id: str) -> List[Dict[str, Any]]:
    rows = (
        db.query(InstitutionalTemplate)
        .filter(InstitutionalTemplate.institution_id == institution_id)
        .order_by(InstitutionalTemplate.is_active.desc(), InstitutionalTemplate.name)
        .all()
    )
    return [
        {
            "id": r.id,
            "name": r.name,
            "version": r.version,
            "doc_type": r.doc_type,
            "filename": r.filename,
            "is_institutional": r.is_institutional,
            "is_active": r.is_active,
            "owner_id": r.owner_id,
        }
        for r in rows
    ]


def fill_template(
    db: Session,
    *,
    template: InstitutionalTemplate,
    values: Dict[str, Any],
    output_name: Optional[str],
) -> Dict[str, Any]:
    fmt = detect_format(template.filename)
    if fmt == "docx":
        filled, warnings = _fill_docx(template.content, values)
        ext = ".docx"
    elif fmt == "xlsx":
        filled, warnings = _fill_xlsx(template.content, values)
        ext = ".xlsx"
    else:
        filled, warnings = _fill_pdf(template.content, values)
        ext = ".pdf"

    base = (output_name or template.name).rsplit(".", 1)[0]
    filename = f"{base}{ext}"
    return {
        "filename": filename,
        "format": fmt,
        "content": filled,
        "fields_applied": sorted(values.keys()),
        "warnings": warnings,
        "source_template": template.name,
        "source_version": template.version,
        "note": (
            "Se editó una copia del original. El tamaño de página puede cambiar "
            "si el contenido crece; no se alteran logos ni firmas."
        ),
    }


def store_generated(
    db: Session,
    *,
    template_id: Optional[int],
    institution_id: str,
    owner_id: Optional[str],
    filename: str,
    content: bytes,
    fields: Dict[str, Any],
    status: str = "borrador",
    source_version: Optional[str] = None,
) -> Dict[str, Any]:
    if status not in {"borrador", "revisado"}:
        raise ValueError("status debe ser 'borrador' o 'revisado'.")
    row = GeneratedDocument(
        template_id=template_id,
        institution_id=institution_id,
        owner_id=owner_id,
        filename=filename,
        content=content,
        fields=fields,
        status=status,
        source_version=source_version,
    )
    db.add(row)
    db.flush()
    return {
        "id": row.id,
        "filename": row.filename,
        "status": row.status,
        "source_version": row.source_version,
    }
