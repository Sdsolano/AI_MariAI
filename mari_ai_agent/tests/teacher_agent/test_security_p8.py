"""P8 (seguridad): llave interna fail-closed, plan_id, revisor, errores genéricos y verificación."""
from __future__ import annotations

import pytest

from app.copilot import permissions as perms
from app.teacher_agent.db import session as ta_session
from app.teacher_agent.models import TaPlan
from tests.teacher_agent._teacher import TEACHER, USER
from tests.teacher_agent.test_permissions import BASE, _create_evidence, _patch, _who


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for name in (perms.INTERNAL_KEY_ENV, *perms._PROD_ENV_VARS):
        monkeypatch.delenv(name, raising=False)


# ------------------------------ llave interna ------------------------------

def test_production_without_key_fails_closed(client, monkeypatch):
    monkeypatch.setenv("ENVIRONMENT", "production")
    for path in ("/api/v1/teacher-agent/day", "/api/v1/copilot/anything",
                 "/api/v1/prediction/anything", "/api/v1/chat/"):
        assert client.post(path, json={}).status_code == 503, path
    # health y docs siguen públicos
    assert client.get(f"{BASE}/health").status_code == 200
    assert client.get("/api/v1/health/").status_code != 503


def test_production_without_key_logs_clear_error(caplog):
    import os
    os.environ["APP_ENV"] = "prod"
    try:
        with caplog.at_level("ERROR"):
            assert perms.check_internal_key_config() is False
        assert perms.INTERNAL_KEY_ENV in caplog.text
    finally:
        os.environ.pop("APP_ENV", None)


def test_development_without_key_stays_permissive(client):
    assert not perms.is_production()
    assert client.post("/api/v1/prediction/anything", json={}).status_code not in (401, 503)


def test_key_protects_all_api_v1_but_not_health(client, monkeypatch):
    monkeypatch.setenv(perms.INTERNAL_KEY_ENV, "clave-de-prueba")
    for path in ("/api/v1/chat/", "/api/v1/prediction/x", "/api/v1/rag/x",
                 "/api/v1/copilot/x", "/api/v1/teacher-agent/day"):
        assert client.post(path, json={}).status_code == 401, path
        ok = client.post(path, json={}, headers={"X-Internal-Key": "clave-de-prueba"})
        assert ok.status_code != 401, path
    assert client.get("/api/v1/health/").status_code != 401
    # la excepción es la ruta exacta, no cualquier sufijo /health
    assert client.get("/api/v1/copilot/evil/health").status_code == 401


def test_protected_path_matching():
    assert perms.is_protected_path("/api/v1/copilot/x")
    assert perms.is_protected_path("/api/v1")
    assert not perms.is_protected_path("/api/v1/health/")
    assert not perms.is_protected_path("/api/v1/teacher-agent/health")
    assert not perms.is_protected_path("/docs")
    assert not perms.is_protected_path("/api/v10/x")


# ------------------------------ evidencias ------------------------------

def _make_plan(db_url, institution, iddocente):
    with ta_session(db_url) as db:
        plan = TaPlan(institution_id=institution, iddocente=iddocente, kind="pdm",
                      title="Plan", status="borrador")
        db.add(plan)
        db.flush()
        return plan.id


def test_update_evidence_rejects_foreign_plan(client, db_url, institution):
    ev = _create_evidence(client, db_url, institution)
    foreign = _make_plan(db_url, institution, TEACHER + 100000)
    other_inst = _make_plan(db_url, institution + "_x", TEACHER)
    own = _make_plan(db_url, institution, TEACHER)
    for bad in (foreign, other_inst, 99999999):
        res = _patch(client, db_url, institution, ev, status="por_revisar", plan_id=bad)
        assert res.status_code == 400, res.text
    ok = _patch(client, db_url, institution, ev, status="por_revisar", plan_id=own)
    assert ok.status_code == 200, ok.text
    assert ok.json()["plan_id"] == own


def test_reviewer_comes_from_authenticated_actor(client, db_url, institution):
    ev = _create_evidence(client, db_url, institution)
    res = _patch(client, db_url, institution, ev, role="coordinacion", user_id="9001",
                 status="validada", observations="Cumple", reviewer="Otra Persona")
    assert res.status_code == 200, res.text
    assert res.json()["reviewer"] == "9001"


def test_teacher_cannot_set_reviewer_text(client, db_url, institution):
    ev = _create_evidence(client, db_url, institution)
    res = _patch(client, db_url, institution, ev, status="por_revisar", reviewer="Falso")
    assert res.status_code == 200, res.text
    assert res.json().get("reviewer") in (None, "")


# ------------------------------ errores ------------------------------

def test_plans_prepare_does_not_leak_internal_errors(client, db_url, institution, monkeypatch):
    from app.teacher_agent import service as ta

    def boom(*a, **k):
        raise RuntimeError("SELECT secreto FROM tabla host=10.0.0.5")

    monkeypatch.setattr(ta, "prepare_student_plan", boom)
    res = client.post(f"{BASE}/plans/prepare", json={
        **_who(institution), "iddocente": TEACHER, "db_url": db_url,
        "idestumatricula": 1})
    assert res.status_code == 500
    assert "secreto" not in res.text and "10.0.0.5" not in res.text
    assert "plan" in res.json()["detail"].lower()


# ------------------------------ verificación y datos ------------------------------

def test_verification_without_sources_is_pending_not_compliant(db_url, institution):
    from app.teacher_agent.models import TaDraft
    from app.teacher_agent.verification import verify_draft

    content = {
        "purpose": "Comprender fracciones",
        "success_criteria": ["Resuelve sumas"],
        "sequence": [
            {"momento": "Inicio", "minutos": 10, "descripcion": "ejemplo"},
            {"momento": "Desarrollo", "minutos": 30, "hacer": ["Practicar"]},
            {"momento": "Cierre", "minutos": 10},
        ],
        "evaluation": {"instrument": "Rúbrica", "criteria": [{"criterio": "a"}]},
        "context": {"duracion_min": 50},
        "generation": {"mode": "fallback_datos"},
    }
    draft = TaDraft(institution_id=institution, iddocente=TEACHER, kind="secuencia",
                    title="t", content=content, status="borrador")
    with ta_session(db_url) as db:
        out = verify_draft(db, draft=draft, institution_id=institution)
    assert out["overall"] == "pendiente_contrastar"
    assert out["overall_label"] == "Pendiente de contrastar"
    assert out["overall_status"] == "warning"
    assert out["contrasted_with_sources"] is False
    assert "sin IA" in out["overall_detail"]


def test_data_summary_counts_grades_as_data():
    from app.teacher_agent.class_prep import data_summary

    with_notes = data_summary([{"type": "desempeno"}, {"type": "asignacion"}])
    assert with_notes["has_academic_data"] is True
    assert "No encontré" not in with_notes["note"]
    empty = data_summary([{"type": "asignacion"}])
    assert empty["has_academic_data"] is False
    assert "No encontré" in empty["note"]
