from __future__ import annotations

import base64
import io
import uuid

TEACHER = 10


def _plan_payload(institution, approve=False, key=None):
    return {
        "user_id": str(TEACHER), "role": "docente",
        "institution_id": institution, "iddocente": TEACHER,
        "asignatura": "Matemáticas", "grado": "9A",
        "competencia": "Resolución de problemas", "tema": "Sistemas 2x2",
        "duration_min": 40, "instrument": "prueba escrita",
        "description": "", "rubric": [],
        "approve": approve,
        "idempotency_key": key,
    }


def _pdm_payload(institution, approve=False, key=None):
    return {
        "user_id": str(TEACHER), "role": "docente",
        "institution_id": institution, "iddocente": TEACHER,
        "student_ref": "EST-1", "competencia": "Sistemas 2x2",
        "objective": "Resolver sistemas", "activities": [{"step": "modelar"}],
        "evidence_expected": "ejercicio",
        "approve": approve, "idempotency_key": key,
    }


def test_activity_plan_requires_approval_and_is_idempotent(client, institution, db_url):
    preview = client.post(
        "/api/v1/copilot/planning/activity",
        params={"db_url": db_url}, json=_plan_payload(institution),
    )
    assert preview.status_code == 200
    assert preview.json()["persisted"] is False
    assert preview.json()["rubric"]

    key = f"plan-{uuid.uuid4().hex}"
    approved = client.post(
        "/api/v1/copilot/planning/activity",
        params={"db_url": db_url}, json=_plan_payload(institution, True, key),
    )
    assert approved.status_code == 200
    assert approved.json()["persisted"] is True
    assert approved.json()["status"] == "aprobada"

    replay = client.post(
        "/api/v1/copilot/planning/activity",
        params={"db_url": db_url}, json=_plan_payload(institution, True, key),
    )
    assert replay.json()["idempotent_replay"] is True
    assert replay.json()["id"] == approved.json()["id"]

    plans = client.get(
        "/api/v1/copilot/planning/activities",
        params={"db_url": db_url, "iddocente": TEACHER, "institution_id": institution},
    ).json()["plans"]
    assert len([p for p in plans if p["id"] == approved.json()["id"]]) == 1


def test_pdm_preview_approval_and_superado_requires_evidence(client, institution, db_url):
    preview = client.post(
        "/api/v1/copilot/pdm", params={"db_url": db_url},
        json=_pdm_payload(institution),
    )
    assert preview.status_code == 200
    assert preview.json()["persisted"] is False

    key = f"pdm-{uuid.uuid4().hex}"
    approved = client.post(
        "/api/v1/copilot/pdm", params={"db_url": db_url},
        json=_pdm_payload(institution, True, key),
    )
    assert approved.status_code == 200
    pdm_id = approved.json()["id"]
    assert approved.json()["status"] == "pendiente"

    no_evidence = client.patch(
        f"/api/v1/copilot/pdm/{pdm_id}", params={"db_url": db_url},
        json={"user_id": str(TEACHER), "role": "docente",
              "institution_id": institution, "status": "superado",
              "approve": True},
    )
    assert no_evidence.status_code == 400

    ok = client.patch(
        f"/api/v1/copilot/pdm/{pdm_id}", params={"db_url": db_url},
        json={"user_id": str(TEACHER), "role": "docente",
              "institution_id": institution, "status": "superado",
              "approve": True, "note": "Evaluación aplicada, evidencia adjunta"},
    )
    assert ok.status_code == 200
    assert ok.json()["status"] == "superado"


def _upload_template(client, institution, db_url, filename, content, name):
    return client.post(
        "/api/v1/copilot/templates/upload",
        data={
            "db_url": db_url, "name": name, "user_id": str(TEACHER),
            "role": "docente", "institution_id": institution,
            "doc_type": "secuencia",
        },
        files={"file": (filename, content, "application/octet-stream")},
    )


def test_docx_template_preserves_format_and_original(client, institution, db_url):
    from docx import Document
    from docx.shared import Pt

    doc = Document()
    doc.add_heading("Secuencia {{titulo}}", level=0)
    p = doc.add_paragraph("Docente: ")
    run = p.add_run("{{docente}}")
    run.bold = True
    run.font.size = Pt(14)
    table = doc.add_table(rows=2, cols=2)
    table.style = "Table Grid"
    table.cell(0, 0).text = "Competencia"
    table.cell(0, 1).text = "{{competencia}}"
    table.cell(1, 0).text = "Periodo"
    table.cell(1, 1).text = "${periodo}"
    buf = io.BytesIO()
    doc.save(buf)
    original = buf.getvalue()

    upload = _upload_template(client, institution, db_url, "secuencia.docx", original, "Secuencia")
    assert upload.status_code == 200
    assert set(upload.json()["fields"]) == {"titulo", "docente", "competencia", "periodo"}
    tpl_id = upload.json()["id"]

    fill = client.post(
        f"/api/v1/copilot/templates/{tpl_id}/fill",
        params={"db_url": db_url},
        json={
            "user_id": str(TEACHER), "role": "docente",
            "institution_id": institution,
            "values": {"titulo": "Matemáticas 9A", "docente": "Andrea",
                       "competencia": "Resolver sistemas", "periodo": "Periodo 3"},
            "output_name": "Secuencia_9A", "store": True, "status": "revisado",
        },
    )
    assert fill.status_code == 200
    body = fill.json()
    assert body["warnings"]["unfilled"] == []
    assert body["stored"]["status"] == "revisado"
    filled = base64.b64decode(body["content_base64"])

    out = Document(io.BytesIO(filled))
    assert out.paragraphs[0].text == "Secuencia Matemáticas 9A"
    assert out.paragraphs[0].style.name == "Title"
    bold = [(r.text, r.bold, r.font.size.pt if r.font.size else None)
            for r in out.paragraphs[1].runs]
    assert ("Andrea", True, 14.0) in bold
    assert out.tables[0].style.name == "Table Grid"
    assert out.tables[0].cell(0, 1).text == "Resolver sistemas"
    assert out.tables[0].cell(1, 1).text == "Periodo 3"

    # The stored template must never be mutated by filling a copy.
    from app.copilot.db import session
    from app.copilot.models import InstitutionalTemplate

    with session(db_url) as db:
        row = db.get(InstitutionalTemplate, tpl_id)
        assert bytes(row.content) == original


def test_xlsx_template_preserves_formula_and_style(client, institution, db_url):
    from openpyxl import Workbook, load_workbook

    wb = Workbook()
    ws = wb.active
    ws["A1"] = "Nombre"
    ws["B1"] = "{{nombre}}"
    ws["A2"] = "Total"
    ws["B2"] = "=1+2"
    ws["A1"].font = ws["A1"].font.copy(bold=True)
    buf = io.BytesIO()
    wb.save(buf)

    upload = _upload_template(client, institution, db_url, "planilla.xlsx", buf.getvalue(), "Planilla")
    assert upload.status_code == 200
    assert upload.json()["fields"] == ["nombre"]
    tpl_id = upload.json()["id"]

    fill = client.post(
        f"/api/v1/copilot/templates/{tpl_id}/fill",
        params={"db_url": db_url},
        json={"user_id": str(TEACHER), "role": "docente",
              "institution_id": institution, "values": {"nombre": "Ana"},
              "store": False},
    )
    assert fill.status_code == 200
    filled = load_workbook(io.BytesIO(base64.b64decode(fill.json()["content_base64"])))
    sheet = filled.active
    assert sheet["B1"].value == "Ana"
    assert sheet["B2"].value == "=1+2"
    assert sheet["A1"].font.bold is True


def test_pdf_without_form_fields_reports_limitation(client, institution, db_url):
    from fpdf import FPDF

    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("helvetica", size=12)
    pdf.cell(0, 10, "sin campos")
    buf = io.BytesIO()
    pdf.output(buf)

    upload = _upload_template(client, institution, db_url, "doc.pdf", buf.getvalue(), "PDF sin campos")
    assert upload.status_code == 200
    assert upload.json()["fields"] == []
    tpl_id = upload.json()["id"]

    fill = client.post(
        f"/api/v1/copilot/templates/{tpl_id}/fill",
        params={"db_url": db_url},
        json={"user_id": str(TEACHER), "role": "docente",
              "institution_id": institution, "values": {}, "store": False},
    )
    assert fill.status_code == 400
    assert "campos" in fill.json()["detail"].lower()
