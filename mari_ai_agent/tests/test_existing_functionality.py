"""Regression tests for functionality that already existed in the agent."""
from __future__ import annotations

import asyncio
import io
import os
import tempfile


def test_health_endpoints(client):
    assert client.get("/api/v1/health/").status_code == 200
    assert client.get("/api/v1/health/services").status_code == 200
    # These two used to fail with a broken session dependency / missing import.
    db_health = client.get("/api/v1/health/database")
    assert db_health.status_code == 200, db_health.text
    stats = client.get("/api/v1/academic/stats/institutional")
    assert stats.status_code == 200, stats.text
    assert stats.json()["institution_metrics"]["total_active_students"] > 0


def test_teacher_and_rag_health(client):
    for path in (
        "/api/v1/chat/teacher/health",
        "/api/v1/chat/teacher/multiagent/health",
        "/api/v1/chat/teacher/responses/health",
        "/api/v1/rag/status",
        "/api/v1/recommendation/",
    ):
        assert client.get(path).status_code == 200, path


def test_prediction_models_load_and_predict(client, db_url):
    status = client.get("/api/v1/prediction/models/status")
    assert status.status_code == 200
    assert status.json()["available_models"], status.text

    from app.services.prediction_service import ml_manager

    if not ml_manager.models:
        assert ml_manager.load_models()
    prediction = ml_manager.predict_risk(3739, db_url, "random_forest")
    assert prediction is not None
    assert 0.0 <= prediction.risk_probability <= 1.0
    # The pipeline key-factor resolution must not crash.
    assert isinstance(prediction.key_factors, list)


def test_deterministic_sql_path_works_without_llm(db_url):
    from app.services.teacher_multiagent_service import try_deterministic

    result = asyncio.run(
        try_deterministic(db_url, 37, "¿Cuál es el mejor estudiante del tercer periodo?")
    )
    assert result is not None
    assert result.get("satisfactory") is True
    assert result.get("response")


def test_docx_extraction_does_not_require_unstructured():
    from docx import Document

    from app.services.document_extract_service import extract_text_from_path

    doc = Document()
    doc.add_heading("Guía", 0)
    doc.add_paragraph("Resolver sistemas 2x2 por eliminación.")
    table = doc.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "Competencia"
    table.cell(0, 1).text = "Ecuaciones"
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".docx")
    tmp.close()
    doc.save(tmp.name)
    try:
        text = extract_text_from_path(tmp.name, "guia.docx")
        assert "sistemas 2x2" in text.lower()
        assert "Ecuaciones" in text
    finally:
        os.unlink(tmp.name)


def test_support_material_pdf_generation():
    from app.services.support_material_pdf_service import (
        build_support_material_attachment,
    )

    attachment = build_support_material_attachment("## Taller\n- a\n- b", title="Test")
    assert attachment is not None
    assert attachment["mime_type"] == "application/pdf"
    assert attachment["filename"].endswith(".pdf")
    assert attachment["size_bytes"] > 0
