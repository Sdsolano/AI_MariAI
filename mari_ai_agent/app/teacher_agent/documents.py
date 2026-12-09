"""Exportación de borradores y evidencias (DOCX/PDF/XLSX), sin calificar."""
from __future__ import annotations

from io import BytesIO
from typing import Any, Dict, Iterable, List

from app.services.support_material_pdf_service import markdown_to_pdf_bytes


def _clean(value: Any) -> str:
    if value is None:
        return ""
    return str(value)


def sequence_markdown(content: Dict[str, Any], audience: str = "docente") -> str:
    context = content.get("context") or {}
    lines: List[str] = [f"# {_clean(content.get('title') or 'Secuencia didáctica')}", ""]
    lines.append(
        f"**Curso:** {_clean(context.get('curso'))} · "
        f"**Área:** {_clean(context.get('area'))} · "
        f"**Duración:** {_clean(context.get('duracion_min'))} min"
    )
    lines.append("")
    lines.append(f"**Propósito:** {_clean(content.get('purpose'))}")
    lines.append("")
    criteria = content.get("success_criteria") or []
    if criteria:
        lines.append("## Criterios de logro")
        lines.extend(f"- {_clean(c)}" for c in criteria)
        lines.append("")
    lines.append("## Secuencia")
    for item in content.get("sequence") or []:
        lines.append(
            f"### {_clean(item.get('momento'))} ({_clean(item.get('minutos'))} min)"
        )
        lines.append(_clean(item.get("descripcion")))
        lines.append("")
    supports = content.get("supports")
    if supports:
        lines.append("## Apoyos")
        if isinstance(supports, list):
            lines.extend(f"- {_clean(s)}" for s in supports)
        else:
            lines.append(_clean(supports))
        lines.append("")
    evaluation = content.get("evaluation") or {}
    if evaluation:
        lines.append(f"## Evaluación ({_clean(evaluation.get('instrument'))})")
        for crit in evaluation.get("criteria") or []:
            levels = ", ".join(_clean(x) for x in crit.get("niveles") or [])
            lines.append(f"- {_clean(crit.get('criterio'))}: {levels}")
        lines.append("")
    if audience == "docente":
        notes = content.get("teacher_notes") or []
        if notes:
            lines.append("## Notas del docente")
            lines.extend(f"- {_clean(n)}" for n in notes)
            lines.append("")
    else:
        student = content.get("student_version") or {}
        if student:
            lines.append("## Versión estudiante")
            lines.append(f"**{_clean(student.get('title'))}**")
            lines.append(_clean(student.get("purpose")))
            lines.append(_clean(student.get("instructions")))
            for act in student.get("activities") or []:
                lines.append(f"- {_clean(act)}")
            lines.append("")
    sources = content.get("sources") or []
    if sources:
        lines.append("## Fuentes")
        lines.extend(
            f"- {_clean(s.get('type'))}: {_clean(s.get('name'))} (v{_clean(s.get('version'))})"
            for s in sources
        )
        lines.append("")
    limits = content.get("limits") or []
    if limits:
        lines.append("## Limitaciones")
        lines.extend(f"- {_clean(x)}" for x in limits)
    return "\n".join(lines)


def _docx_from_markdown(markdown: str) -> bytes:
    from docx import Document

    doc = Document()
    for raw in markdown.splitlines():
        line = raw.rstrip()
        if not line:
            doc.add_paragraph("")
        elif line.startswith("### "):
            doc.add_heading(line[4:], level=3)
        elif line.startswith("## "):
            doc.add_heading(line[3:], level=2)
        elif line.startswith("# "):
            doc.add_heading(line[2:], level=1)
        elif line.startswith("- "):
            doc.add_paragraph(line[2:], style="List Bullet")
        else:
            text = line.replace("**", "")
            doc.add_paragraph(text)
    buf = BytesIO()
    doc.save(buf)
    return buf.getvalue()


def draft_export(content: Dict[str, Any], *, audience: str, fmt: str) -> Dict[str, Any]:
    markdown = sequence_markdown(content, audience=audience)
    fmt = (fmt or "docx").lower()
    title = _clean(content.get("title") or "Secuencia didáctica")
    if fmt == "pdf":
        data = markdown_to_pdf_bytes(markdown, title=title)
        return {"filename": f"{_safe(title)}_{audience}.pdf", "format": "pdf", "content": data}
    data = _docx_from_markdown(markdown)
    return {"filename": f"{_safe(title)}_{audience}.docx", "format": "docx", "content": data}


def _safe(name: str) -> str:
    import unicodedata

    normalized = unicodedata.normalize("NFKD", name or "")
    ascii_name = normalized.encode("ascii", "ignore").decode("ascii")
    keep = [c if c.isalnum() or c in "-_ " else "_" for c in ascii_name]
    return "".join(keep).strip().replace(" ", "_")[:80] or "documento"


EVIDENCE_HEADERS = [
    "competencia", "contribución", "criterio", "descripción",
    "actividad", "resultado_observado", "estado", "revisor", "observaciones",
]


def _evidence_row(row: Dict[str, Any]) -> List[str]:
    return [
        _clean(row.get("competence")),
        _clean(row.get("contribution")),
        _clean(row.get("criterion")),
        _clean(row.get("description")),
        _clean(row.get("source_activity")),
        _clean(row.get("observed_result")),
        _clean(row.get("status")),
        _clean(row.get("reviewer")),
        _clean(row.get("observations")),
    ]


def evidence_export(rows: Iterable[Dict[str, Any]], *, fmt: str, title: str) -> Dict[str, Any]:
    data_rows = [_evidence_row(r) for r in rows]
    fmt = (fmt or "xlsx").lower()
    if fmt == "xlsx":
        from openpyxl import Workbook

        wb = Workbook()
        ws = wb.active
        ws.title = "Evidencias"
        ws.append([h.replace("_", " ").title() for h in EVIDENCE_HEADERS])
        for row in data_rows:
            ws.append(row)
        buf = BytesIO()
        wb.save(buf)
        return {"filename": f"{_safe(title)}.xlsx", "format": "xlsx", "content": buf.getvalue()}
    if fmt == "docx":
        from docx import Document

        doc = Document()
        doc.add_heading(title, level=1)
        table = doc.add_table(rows=1, cols=len(EVIDENCE_HEADERS))
        table.style = "Light Grid Accent 1"
        for i, h in enumerate(EVIDENCE_HEADERS):
            table.rows[0].cells[i].text = h.replace("_", " ").title()
        for row in data_rows:
            cells = table.add_row().cells
            for i, value in enumerate(row):
                cells[i].text = value
        buf = BytesIO()
        doc.save(buf)
        return {"filename": f"{_safe(title)}.docx", "format": "docx", "content": buf.getvalue()}
    lines = [f"# {title}", ""]
    for row in data_rows:
        lines.append("## Evidencia")
        for header, value in zip(EVIDENCE_HEADERS, row):
            if value:
                lines.append(f"- **{header.replace('_', ' ').title()}:** {value}")
        lines.append("")
    data = markdown_to_pdf_bytes("\n".join(lines), title=title)
    return {"filename": f"{_safe(title)}.pdf", "format": "pdf", "content": data}


def _matrix_rows(matrix: Dict[str, Any]) -> List[List[str]]:
    rows: List[List[str]] = []
    for group in matrix.get("groups") or []:
        for name, comp in (group.get("competences") or {}).items():
            rows.append([
                str(group.get("competency_type") or ""),
                str(name),
                str(comp.get("total") or 0),
                str(comp.get("validated") or 0),
                ", ".join(f"{k}:{v}" for k, v in (comp.get("kinds") or {}).items()),
            ])
    return rows


def consolidated_export(
    evidence_rows: Iterable[Dict[str, Any]], matrix: Dict[str, Any],
    *, fmt: str, title: str = "Consolidado de evidencias",
) -> Dict[str, Any]:
    fmt = (fmt or "docx").lower()
    data_rows = [_evidence_row(r) for r in evidence_rows]
    matrix_rows = _matrix_rows(matrix)
    missing = matrix.get("missing") or []
    totals = matrix.get("totals") or {}
    weights = matrix.get("reference_weights") or {}
    if fmt == "xlsx":
        from openpyxl import Workbook

        wb = Workbook()
        ws = wb.active
        ws.title = "Matriz"
        ws.append(["Tipo", "Competencia", "Evidencias", "Validadas", "Tipos"])
        for row in matrix_rows:
            ws.append(row)
        ws2 = wb.create_sheet("Evidencias")
        ws2.append([h.replace("_", " ").title() for h in EVIDENCE_HEADERS])
        for row in data_rows:
            ws2.append(row)
        ws3 = wb.create_sheet("Faltantes")
        ws3.append(["Tipo", "Competencia", "Motivo"])
        for item in missing:
            ws3.append([
                item.get("competency_type", ""), item.get("competence", ""),
                item.get("reason", ""),
            ])
        buf = BytesIO()
        wb.save(buf)
        return {"filename": f"{_safe(title)}.xlsx", "format": "xlsx", "content": buf.getvalue()}

    lines = [f"# {title}", ""]
    lines.append(
        f"Evidencias: {totals.get('evidences', 0)} · "
        f"Revisadas: {totals.get('reviewed', 0)} "
        f"({totals.get('reviewed_pct', 0)} %)"
    )
    lines.append("")
    lines.append(
        "Pesos de referencia: funcional "
        f"{weights.get('funcional')} % / comportamental {weights.get('comportamental')} %. "
        "No es un puntaje de desempeño."
    )
    lines.append("")
    lines.append("## Matriz de contribuciones y evidencias")
    lines.append("| Tipo | Competencia | Evidencias | Validadas | Tipos |")
    lines.append("|---|---|---:|---:|---|")
    for row in matrix_rows:
        lines.append("| " + " | ".join(row) + " |")
    lines.append("")
    lines.append("## Relación de faltantes")
    if missing:
        for item in missing:
            lines.append(
                f"- {item.get('competency_type')}: {item.get('competence')} — "
                f"{item.get('reason')}"
            )
    else:
        lines.append("- Sin faltantes registrados.")
    lines.append("")
    lines.append("## Índice de soportes")
    for row in data_rows:
        lines.append(
            f"- {row[0]} · {row[2]} · {row[6]} · {row[3][:120]}"
        )
    lines.append("")
    lines.append("## Síntesis narrativa")
    lines.append(
        "El expediente reúne evidencias preparadas, trabajadas y de aprendizaje "
        "cuando existen. La valoración y la decisión final corresponden al evaluador."
    )
    lines.append("")
    lines.append("## Seguimiento al plan de desarrollo")
    lines.append(
        "El plan de desarrollo personal y profesional se gestiona por separado "
        "del plan del estudiante y del plan institucional."
    )
    markdown = "\n".join(lines)
    if fmt == "pdf":
        data = markdown_to_pdf_bytes(markdown, title=title)
        return {"filename": f"{_safe(title)}.pdf", "format": "pdf", "content": data}
    data = _docx_from_markdown(markdown)
    return {"filename": f"{_safe(title)}.docx", "format": "docx", "content": data}
