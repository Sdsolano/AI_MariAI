"""Tests de integración del agente docente nuevo (/api/v1/teacher-agent)."""
from __future__ import annotations

from tests.teacher_agent._teacher import TEACHER, USER


def _actor(**extra):
    return {"user_id": USER, "role": "docente", **extra}


def test_health(client):
    res = client.get("/api/v1/teacher-agent/health")
    assert res.status_code == 200
    body = res.json()
    assert body["isolated_tables"] == "ta_*"


def test_day_is_limited_and_actionable(client, db_url, institution):
    res = client.post(
        "/api/v1/teacher-agent/day",
        json={
            **_actor(institution_id=institution),
            "iddocente": TEACHER,
            "db_url": db_url,
        },
    )
    assert res.status_code == 200, res.text
    body = res.json()
    assert len(body["priorities"]) <= 3
    assert len(body["cards"]) == 4
    for task in body["priorities"]:
        assert "por_que" in task["actions"]
        assert task["source"]["type"]


def test_teacher_cannot_read_other_teacher(client, db_url, institution):
    res = client.post(
        "/api/v1/teacher-agent/day",
        json={
            "user_id": "999",
            "role": "docente",
            "institution_id": institution,
            "iddocente": TEACHER,
            "db_url": db_url,
        },
    )
    assert res.status_code == 403


def test_task_actions_require_note_to_close(client, db_url, institution):
    day = client.post(
        "/api/v1/teacher-agent/day",
        json={**_actor(institution_id=institution), "iddocente": TEACHER, "db_url": db_url},
    ).json()
    assert day["priorities"], "Se esperaban alertas reales en el periodo"
    task_id = day["priorities"][0]["id"]

    why = client.post(
        f"/api/v1/teacher-agent/tasks/{task_id}/actions",
        json={**_actor(institution_id=institution), "db_url": db_url, "action": "por_que"},
    )
    assert why.status_code == 200
    assert why.json()["why"]["evidence"]

    missing_note = client.post(
        f"/api/v1/teacher-agent/tasks/{task_id}/actions",
        json={**_actor(institution_id=institution), "db_url": db_url, "action": "ya_lo_resolvi"},
    )
    assert missing_note.status_code == 400

    closed = client.post(
        f"/api/v1/teacher-agent/tasks/{task_id}/actions",
        json={
            **_actor(institution_id=institution), "db_url": db_url,
            "action": "no_corresponde", "note": "Prueba: no aplica al grupo",
        },
    )
    assert closed.status_code == 200
    assert closed.json()["task"]["status"] == "descartada"


def test_guided_flow_creates_editable_draft(client, db_url, institution):
    start = client.post(
        "/api/v1/teacher-agent/guided/prepare-class",
        json={
            **_actor(institution_id=institution), "iddocente": TEACHER, "db_url": db_url,
            "context": {
                "curso": "5A", "area": "Matemáticas", "tema": "fracciones",
                "duracion_min": 90,
            },
        },
    )
    assert start.status_code == 200, start.text
    session_id = start.json()["session_id"]
    assert start.json()["step"]["one_question_at_a_time"] is True

    draft_id = None
    for option in ["confirmar", "resolver", "practica_guiada", "visual", "rubrica"]:
        res = client.post(
            f"/api/v1/teacher-agent/guided/{session_id}/answer",
            json={
                **_actor(institution_id=institution), "db_url": db_url,
                "answer": option, "option_id": option,
            },
        )
        assert res.status_code == 200, res.text
        if res.json().get("completed"):
            draft_id = res.json()["draft"]["id"]
    assert draft_id
    draft = client.get(
        f"/api/v1/teacher-agent/drafts/{draft_id}",
        params={
            "iddocente": TEACHER, "db_url": db_url, "user_id": USER,
            "institution_id": institution, "audience": "docente",
        },
    ).json()
    assert "teacher_notes" in draft["teacher_version"]
    assert draft["student_version"]["activities"]

    edited = client.post(
        f"/api/v1/teacher-agent/drafts/{draft_id}/actions",
        json={
            **_actor(institution_id=institution), "db_url": db_url,
            "action": "add_visual", "payload": {},
        },
    )
    assert edited.status_code == 200
    assert edited.json()["version"] == 2

    applied = client.post(
        f"/api/v1/teacher-agent/drafts/{draft_id}/apply",
        json={**_actor(institution_id=institution), "db_url": db_url, "approve": True},
    )
    assert applied.status_code == 200
    assert applied.json()["status"] == "aprobado"

    download = client.get(
        f"/api/v1/teacher-agent/drafts/{draft_id}/download",
        params={
            "iddocente": TEACHER, "db_url": db_url, "user_id": USER,
            "institution_id": institution, "audience": "estudiante", "fmt": "pdf",
        },
    )
    assert download.status_code == 200
    assert download.content.startswith(b"%PDF")


def test_evidence_folder_and_export_without_score(client, db_url, institution):
    created = client.post(
        "/api/v1/teacher-agent/evidence",
        json={
            **_actor(institution_id=institution), "iddocente": TEACHER,
            "db_url": db_url, "competence": "Comprensión conceptual",
            "contribution": "Secuencia de fracciones",
            "criterion": "Aplica el procedimiento",
            "description": "Producción de estudiante",
            "source_activity": "Taller 1",
            "observed_result": "Resuelve con apoyo",
        },
    )
    assert created.status_code == 200, created.text
    evidence_id = created.json()["id"]

    invalid = client.patch(
        f"/api/v1/teacher-agent/evidence/{evidence_id}",
        json={
            **_actor(institution_id=institution, user_id="9001", role="coordinacion"),
            "db_url": db_url, "status": "validada",
        },
    )
    assert invalid.status_code == 400

    valid = client.patch(
        f"/api/v1/teacher-agent/evidence/{evidence_id}",
        json={
            **_actor(institution_id=institution, user_id="9001", role="coordinacion"),
            "db_url": db_url,
            "status": "validada", "observations": "Cumple el criterio",
            "reviewer": "docente",
        },
    )
    assert valid.status_code == 200
    assert valid.json()["status"] == "validada"
    assert valid.json()["reviewed_at"]

    export = client.get(
        "/api/v1/teacher-agent/evidence/export",
        params={
            "iddocente": TEACHER, "db_url": db_url, "user_id": USER,
            "institution_id": institution, "fmt": "xlsx",
        },
    )
    assert export.status_code == 200
    assert export.json()["content_base64"]
    assert "no incluye puntaje" in export.json()["note"]


def test_appointment_not_reserved_until_confirmed(client, db_url, institution):
    created = client.post(
        "/api/v1/teacher-agent/appointments",
        json={
            **_actor(institution_id=institution), "iddocente": TEACHER,
            "db_url": db_url, "student_ref": "Estudiante prueba", "guardian": "Acudiente",
            "reason": "Seguimiento académico", "duration_min": 20,
        },
    )
    assert created.status_code == 200
    appt = created.json()
    assert appt["status"] == "propuesta"
    assert "no está reservado" in appt["note"]

    rejected = client.post(
        f"/api/v1/teacher-agent/appointments/{appt['id']}/confirm",
        json={
            **_actor(institution_id=institution), "db_url": db_url,
            "slot": appt["proposed_slots"][0], "approve": False,
        },
    )
    assert rejected.status_code == 400

    confirmed = client.post(
        f"/api/v1/teacher-agent/appointments/{appt['id']}/confirm",
        json={
            **_actor(institution_id=institution), "db_url": db_url,
            "slot": appt["proposed_slots"][0], "approve": True,
            "message": "Confirmo el horario",
        },
    )
    assert confirmed.status_code == 200
    assert confirmed.json()["status"] == "confirmada"


def test_poa_action_and_delivery_requires_verification(client, db_url, institution):
    created = client.post(
        "/api/v1/teacher-agent/poa",
        json={
            **_actor(institution_id=institution), "iddocente": TEACHER,
            "db_url": db_url, "title": "Informe de avance", "goal": "Documentar el seguimiento",
            "steps": [{"name": "Recolectar evidencias"}],
        },
    )
    assert created.status_code == 200, created.text
    assert "result" in created.json()
    poa_id = created.json()["id"]

    action = client.post(
        f"/api/v1/teacher-agent/poa/{poa_id}/actions",
        json={
            **_actor(institution_id=institution), "db_url": db_url,
            "action": "preparar_informe", "payload": {},
        },
    )
    assert action.status_code == 200
    assert action.json()["result"]["sections"]

    listed = client.get(
        "/api/v1/teacher-agent/poa",
        params={"iddocente": TEACHER, "db_url": db_url, "user_id": USER,
                "institution_id": institution},
    ).json()["items"]
    stored = next(item for item in listed if item["id"] == poa_id)
    assert stored["result"]["sections"]


def test_session_crud(client, db_url, institution):
    res = client.post(
        "/api/v1/teacher-agent/sessions",
        json={
            **_actor(institution_id=institution), "iddocente": TEACHER,
            "db_url": db_url, "context": {"curso": "5A"},
        },
    )
    assert res.status_code == 200
    assert res.json()["context"]["curso"] == "5A"
