"""Permisos del agente docente: identidad, llave interna y revisión de evidencias."""
from __future__ import annotations

import pytest
from fastapi import HTTPException

from app.copilot import permissions as perms
from tests.teacher_agent._teacher import TEACHER, USER

BASE = "/api/v1/teacher-agent"
OTHER = str(TEACHER + 100000)


def _who(institution, user_id=USER, role="docente"):
    return {"user_id": user_id, "role": role, "institution_id": institution}


def _create_evidence(client, db_url, institution, **extra):
    res = client.post(
        f"{BASE}/evidence",
        json={**_who(institution), "iddocente": TEACHER, "db_url": db_url,
              "competence": "Comprensión conceptual", "contribution": "Fracciones",
              "criterion": "Aplica el procedimiento", "description": "Producción",
              "source_activity": "Taller 1", **extra},
    )
    assert res.status_code == 200, res.text
    return res.json()["id"]


def _patch(client, db_url, institution, evidence_id, role="docente", user_id=USER, **fields):
    return client.patch(
        f"{BASE}/evidence/{evidence_id}",
        json={**_who(institution, user_id, role), "db_url": db_url, **fields},
    )


# ------------------------------ identidad ------------------------------

def test_teacher_cannot_read_or_write_another_teacher(client, db_url, institution):
    read = client.post(f"{BASE}/day", json={
        **_who(institution), "iddocente": int(OTHER), "db_url": db_url})
    assert read.status_code == 403
    write = client.post(f"{BASE}/evidence", json={
        **_who(institution), "iddocente": int(OTHER), "db_url": db_url,
        "competence": "X"})
    assert write.status_code == 403


def test_coordination_can_read_a_teacher(client, db_url, institution):
    res = client.post(f"{BASE}/day", json={
        **_who(institution, "9001", "coordinacion"),
        "iddocente": TEACHER, "db_url": db_url})
    assert res.status_code == 200, res.text


def test_coordination_cannot_write_teacher_records(client, db_url, institution):
    res = client.post(f"{BASE}/evidence", json={
        **_who(institution, "9001", "coordinacion"), "iddocente": TEACHER,
        "db_url": db_url, "competence": "X"})
    assert res.status_code == 403


# ------------------------------ llave interna ------------------------------

def test_client_admin_role_rejected_when_internal_key_is_configured(
    client, db_url, institution, monkeypatch,
):
    monkeypatch.setenv(perms.INTERNAL_KEY_ENV, "clave-de-prueba")
    body = {**_who(institution, OTHER, "admin"), "iddocente": TEACHER, "db_url": db_url}
    assert client.post(f"{BASE}/day", json=body).status_code == 401
    wrong = client.post(f"{BASE}/day", json=body, headers={"X-Internal-Key": "otra"})
    assert wrong.status_code == 401


def test_signed_call_is_accepted_when_internal_key_is_configured(
    client, db_url, institution, monkeypatch,
):
    monkeypatch.setenv(perms.INTERNAL_KEY_ENV, "clave-de-prueba")
    ok = client.post(
        f"{BASE}/day",
        json={**_who(institution, "9001", "coordinacion"),
              "iddocente": TEACHER, "db_url": db_url},
        headers={"X-Internal-Key": "clave-de-prueba"},
    )
    assert ok.status_code == 200, ok.text


def test_health_stays_public_with_internal_key(client, monkeypatch):
    monkeypatch.setenv(perms.INTERNAL_KEY_ENV, "clave-de-prueba")
    assert client.get(f"{BASE}/health").status_code == 200


def test_resolve_actor_rejects_elevated_role_on_untrusted_call():
    token = perms._trusted_call.set(False)
    try:
        for role in ("admin", "coordinacion", "rectoria"):
            with pytest.raises(HTTPException) as exc:
                perms.resolve_actor("1", role, "x")
            assert exc.value.status_code == 403
        assert perms.resolve_actor("1", "docente", "x").role == "docente"
    finally:
        perms._trusted_call.reset(token)


# ------------------------------ H4: validación ------------------------------

def test_teacher_cannot_validate_or_return_own_evidence(client, db_url, institution):
    ev = _create_evidence(client, db_url, institution)
    sent = _patch(client, db_url, institution, ev, status="por_revisar")
    assert sent.status_code == 200, sent.text
    assert sent.json()["status"] == "por_revisar"
    for status in ("validada", "devuelta"):
        res = _patch(client, db_url, institution, ev, status=status,
                     observations="Cumple", observed_result="ok")
        assert res.status_code == 403, res.text
        assert "persona evaluadora" in res.json()["detail"]


def test_teacher_can_discard_own_suggestion_without_review_stamp(client, db_url, institution):
    ev = _create_evidence(client, db_url, institution)
    res = _patch(client, db_url, institution, ev, status="devuelta",
                 observations="No corresponde")
    assert res.status_code == 200, res.text
    assert res.json()["reviewed_at"] is None


def test_reviewer_validates_and_reviewed_at_is_naive_utc(client, db_url, institution):
    ev = _create_evidence(client, db_url, institution)
    _patch(client, db_url, institution, ev, status="por_revisar")
    res = _patch(client, db_url, institution, ev, role="rectoria", user_id="9002",
                 status="validada", observations="Cumple el criterio")
    assert res.status_code == 200, res.text
    stamp = res.json()["reviewed_at"]
    assert stamp and "+" not in stamp and not stamp.endswith("Z")
    listed = client.get(f"{BASE}/evidence", params={
        "iddocente": TEACHER, "db_url": db_url, "user_id": USER,
        "institution_id": institution}).json()
    rows = listed if isinstance(listed, list) else listed.get("items", listed)
    assert [r for r in rows if r["id"] == ev][0]["reviewed_at"] == stamp


# ------------------------------ M9: vínculos ------------------------------

def test_link_by_id_cannot_mutate_validated_row(client, db_url, institution):
    ev = _create_evidence(client, db_url, institution)
    _patch(client, db_url, institution, ev, role="coordinacion", user_id="9001",
           status="validada", observations="Cumple")
    res = client.post(f"{BASE}/evidence/link", json={
        **_who(institution), "iddocente": TEACHER, "db_url": db_url,
        "support_type": "muestra_trabajo", "evidence_id": ev})
    assert res.status_code == 400
    assert "validada" in res.json()["detail"]


def test_relink_clears_reviewed_at(client, db_url, institution):
    ev = _create_evidence(client, db_url, institution)
    _patch(client, db_url, institution, ev, role="coordinacion", user_id="9001",
           status="devuelta", observations="Falta el criterio")
    res = client.post(f"{BASE}/evidence/link", json={
        **_who(institution), "iddocente": TEACHER, "db_url": db_url,
        "support_type": "muestra_trabajo", "evidence_id": ev})
    assert res.status_code == 200, res.text
    out = res.json()["evidence"]
    assert out["status"] == "vinculada" and out["reviewed_at"] is None


def test_empty_reference_does_not_block_new_supports(client, db_url, institution):
    ids = set()
    for _ in range(2):
        res = client.post(f"{BASE}/evidence/link", json={
            **_who(institution), "iddocente": TEACHER, "db_url": db_url,
            "support_type": "muestra_trabajo", "competence": "Comprensión conceptual"})
        assert res.status_code == 200, res.text
        assert res.json()["created"] is True
        ids.add(res.json()["evidence"]["id"])
    assert len(ids) == 2
