"""Cobertura de verificación, evidencias tipadas, matriz, planes y auditoría."""
from __future__ import annotations

from tests.teacher_agent._teacher import TEACHER, USER


def _actor(**extra):
    return {"user_id": USER, "role": "docente", **extra}


def _day(client, db_url, institution):
    return client.post(
        "/api/v1/teacher-agent/day",
        json={**_actor(institution_id=institution), "iddocente": TEACHER, "db_url": db_url},
    ).json()


def _draft(client, db_url, institution):
    start = client.post(
        "/api/v1/teacher-agent/guided/prepare-class",
        json={
            **_actor(institution_id=institution), "iddocente": TEACHER, "db_url": db_url,
            "context": {"curso": "5A", "area": "Matemáticas", "tema": "fracciones",
                        "duracion_min": 110},
        },
    ).json()
    session_id = start["session_id"]
    draft_id = None
    for option in ["confirmar", "resolver", "practica_guiada", "visual", "rubrica"]:
        res = client.post(
            f"/api/v1/teacher-agent/guided/{session_id}/answer",
            json={**_actor(institution_id=institution), "db_url": db_url,
                  "answer": option, "option_id": option},
        ).json()
        if res.get("completed"):
            draft_id = res["draft"]["id"]
    return draft_id


def test_draft_verification_returns_checks_and_sources(client, db_url, institution):
    draft_id = _draft(client, db_url, institution)
    res = client.post(
        f"/api/v1/teacher-agent/drafts/{draft_id}/verify",
        json={**_actor(institution_id=institution), "db_url": db_url},
    )
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["ready"] in (True, False)
    assert body["checks"]
    assert any(c["id"] == "duracion" for c in body["checks"])
    assert "no evalúa calidad pedagógica" in body["note"]


def test_evidence_kind_learning_requires_observed_result(client, db_url, institution):
    created = client.post(
        "/api/v1/teacher-agent/evidence",
        json={
            **_actor(institution_id=institution), "iddocente": TEACHER, "db_url": db_url,
            "competence": "Comprensión", "contribution": "Secuencia",
            "criterion": "Aplica", "description": "Cierre de clase",
            "kind": "aprendizaje", "competency_type": "comportamental",
        },
    )
    assert created.status_code == 200, created.text
    evidence_id = created.json()["id"]

    invalid = client.patch(
        f"/api/v1/teacher-agent/evidence/{evidence_id}",
        json={**_actor(institution_id=institution, user_id="9001", role="coordinacion"),
              "db_url": db_url, "status": "validada", "observations": "Cumple"},
    )
    assert invalid.status_code == 400

    valid = client.patch(
        f"/api/v1/teacher-agent/evidence/{evidence_id}",
        json={**_actor(institution_id=institution, user_id="9001", role="coordinacion"),
              "db_url": db_url, "status": "validada", "observations": "Cumple",
              "observed_result": "Resuelve sin apoyo"},
    )
    assert valid.status_code == 200
    assert valid.json()["kind"] == "aprendizaje"

    matrix = client.get(
        "/api/v1/teacher-agent/evidence/matrix",
        params={"iddocente": TEACHER, "db_url": db_url, "user_id": USER,
                "institution_id": institution},
    )
    assert matrix.status_code == 200
    assert matrix.json()["groups"]
    assert matrix.json()["reference_weights"]["funcional"] == 70

    consolidated = client.get(
        "/api/v1/teacher-agent/evidence/consolidated",
        params={"iddocente": TEACHER, "db_url": db_url, "user_id": USER,
                "institution_id": institution, "fmt": "xlsx"},
    )
    assert consolidated.status_code == 200
    assert consolidated.json()["content_base64"]


def test_plans_are_separate_and_review_requires_evidence(client, db_url, institution):
    created = client.post(
        "/api/v1/teacher-agent/plans",
        json={
            **_actor(institution_id=institution), "iddocente": TEACHER, "db_url": db_url,
            "kind": "pdm", "student_ref": "ABRAHAN DE JESUS ALVAREZ VELAIDES",
            "title": "Plan focalizado", "learning": "Fracciones",
            "goal": "Mejorar", "review_date": "2026-12-20",
        },
    )
    assert created.status_code == 200, created.text
    plan_id = created.json()["id"]

    close_without = client.post(
        f"/api/v1/teacher-agent/plans/{plan_id}/review",
        json={**_actor(institution_id=institution), "db_url": db_url,
              "action": "cerrar", "note": "Cierre"},
    )
    assert close_without.status_code == 400

    continued = client.post(
        f"/api/v1/teacher-agent/plans/{plan_id}/review",
        json={**_actor(institution_id=institution), "db_url": db_url,
              "action": "continuar", "note": "Sigue con apoyo"},
    )
    assert continued.status_code == 200
    assert continued.json()["kind"] == "pdm"

    prepared = client.post(
        "/api/v1/teacher-agent/plans/prepare",
        json={**_actor(institution_id=institution), "iddocente": TEACHER,
              "db_url": db_url, "student_ref": "ABRAHAN DE JESUS ALVAREZ VELAIDES"},
    )
    assert prepared.status_code == 200, prepared.text
    assert prepared.json().get("plan") or prepared.json().get("error")


def test_reminders_poa_summary_and_sources(client, db_url, institution):
    reminders = client.get(
        "/api/v1/teacher-agent/reminders",
        params={"iddocente": TEACHER, "db_url": db_url, "user_id": USER,
                "institution_id": institution},
    )
    assert reminders.status_code == 200
    assert "grouped" in reminders.json()

    summary = client.get(
        "/api/v1/teacher-agent/poa/summary",
        params={"iddocente": TEACHER, "db_url": db_url, "user_id": USER,
                "institution_id": institution},
    )
    assert summary.status_code == 200
    assert set(summary.json()["counts"]) >= {
        "al_dia", "pendiente", "requiere_revision", "sin_informacion"
    }

    sources = client.get(
        "/api/v1/teacher-agent/sources",
        params={"iddocente": TEACHER, "db_url": db_url, "user_id": USER,
                "institution_id": institution},
    )
    assert sources.status_code == 200
    assert "documents" in sources.json()


def test_audit_logs_task_actions(client, db_url, institution):
    day = _day(client, db_url, institution)
    task_id = day["priorities"][0]["id"]
    client.post(
        f"/api/v1/teacher-agent/tasks/{task_id}/actions",
        json={**_actor(institution_id=institution), "db_url": db_url,
              "action": "recordarme"},
    )
    audit = client.get(
        "/api/v1/teacher-agent/audit",
        params={"iddocente": TEACHER, "db_url": db_url, "user_id": USER,
                "institution_id": institution},
    )
    assert audit.status_code == 200
    assert any(e["action"] == "task.recordarme" for e in audit.json()["events"])


def test_class_prep_honors_sie_threshold(monkeypatch):
    """El diagnóstico de clase usa el umbral recibido (SIE), no un 3.0 fijo."""
    from app.copilot import repo as copilot_repo
    from app.teacher_agent import class_prep

    notes = [
        {"asignatura": "Matemáticas", "nota": 4.0, "actividad": "Taller",
         "idestumatricula": 1},
        {"asignatura": "Matemáticas", "nota": 4.6, "actividad": "Taller",
         "idestumatricula": 2},
        {"asignatura": "Matemáticas", "nota": 2.5, "actividad": "Quiz",
         "idestumatricula": 3},
    ]
    monkeypatch.setattr(copilot_repo, "notes_for_teacher", lambda *a, **k: notes)
    with_five = class_prep._performance_snapshot(
        None, iddocente=1, period_id=None, asignatura="Matemáticas", ga_ids=[],
        threshold=5.0,
    )
    with_default = class_prep._performance_snapshot(
        None, iddocente=1, period_id=None, asignatura="Matemáticas", ga_ids=[],
    )
    assert with_five["notas_bajas"] == 3
    assert with_default["notas_bajas"] == 1
