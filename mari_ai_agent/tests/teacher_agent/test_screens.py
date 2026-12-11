"""Tests de los endpoints por pantalla (Mi día, Preparar, Seguimiento, Evidencias, Asistente)."""
from __future__ import annotations

import uuid

from tests.teacher_agent._teacher import TEACHER, USER

B = "/api/v1/teacher-agent"


def _q(db_url, institution, **extra):
    return {"iddocente": TEACHER, "db_url": db_url, "user_id": USER,
            "institution_id": institution, **extra}


def _body(db_url, institution, **extra):
    return {"user_id": USER, "role": "docente", "institution_id": institution,
            "db_url": db_url, **extra}


def _day(client, db_url, institution):
    r = client.post(f"{B}/day", json=_body(db_url, institution, iddocente=TEACHER))
    assert r.status_code == 200, r.text
    return r.json()


def test_day_priorities_have_origin_and_actions(client, db_url, institution):
    d = _day(client, db_url, institution)
    assert 1 <= len(d["priorities"]) <= 3
    for p in d["priorities"]:
        assert p["origin"]["label"] and p["next"]["screen"]
        assert [a["id"] for a in p["action_labels"]][:4] == [
            "hacer_ahora", "recordarme", "ya_lo_resolvi", "no_corresponde"]
    for key in ("greeting", "context", "agenda_hoy", "planeacion_evidencias", "cards"):
        assert key in d
    assert d["agenda_hoy"]["estado"] in {"con_datos", "sin_informacion", "vacio"}


def test_day_is_idempotent(client, db_url, institution):
    a = [p["id"] for p in _day(client, db_url, institution)["priorities"]]
    b = [p["id"] for p in _day(client, db_url, institution)["priorities"]]
    assert a == b


def test_closed_priority_does_not_reappear(client, db_url, institution):
    d = _day(client, db_url, institution)
    tid = d["priorities"][0]["id"]
    r = client.post(f"{B}/tasks/{tid}/actions", json=_body(
        db_url, institution, action="no_corresponde", note="No aplica a mi curso"))
    assert r.status_code == 200, r.text
    ids = [p["id"] for p in _day(client, db_url, institution)["priorities"]]
    assert tid not in ids
    # una tarea cerrada solo admite «por qué»
    r = client.post(f"{B}/tasks/{tid}/actions", json=_body(db_url, institution, action="hacer_ahora"))
    assert r.status_code == 400


def test_snooze_hides_priority(client, db_url, institution):
    d = _day(client, db_url, institution)
    tid = d["priorities"][0]["id"]
    r = client.post(f"{B}/tasks/{tid}/actions", json=_body(db_url, institution, action="recordarme"))
    assert r.status_code == 200
    assert tid not in [p["id"] for p in _day(client, db_url, institution)["priorities"]]


def test_followup_contract(client, db_url, institution):
    r = client.get(f"{B}/followup", params=_q(db_url, institution))
    assert r.status_code == 200, r.text
    f = r.json()
    assert {"requieren_apoyo", "planes_en_seguimiento", "dato_por_completar"} <= set(f["metricas"])
    assert f["sin_promocion_automatica"] is True
    for s in f["estudiantes"]:
        assert s["estado"] in {"requiere_apoyo", "en_seguimiento", "verificar_datos"}
        assert s["proxima_accion"]["id"] in {"preparar_plan", "revisar_avance", "revisar_registro"}


def test_followup_rejects_foreign_group(client, db_url, institution):
    r = client.get(f"{B}/followup", params=_q(db_url, institution, id_grado_grupo=99999999))
    assert r.status_code == 403


def test_prepare_context_draft_preview_and_adjust(client, db_url, institution):
    r = client.get(f"{B}/prepare/context", params=_q(db_url, institution))
    assert r.status_code == 200 and r.json()["contexto"]["cursos"] is not None
    loads = r.json()["contexto"]["cursos"]
    assert loads
    s = client.post(f"{B}/guided/prepare-class", json=_body(
        db_url, institution, iddocente=TEACHER,
        context={"curso": loads[0]["label"], "area": "Matematicas", "tema": "Fracciones",
                 "duracion_min": 60})).json()
    sid = s["session_id"]
    done = None
    for opt in ["confirmar", "resolver", "practica_guiada", "visual", "rubrica"]:
        done = client.post(f"{B}/guided/{sid}/answer", json=_body(
            db_url, institution, answer=opt, option_id=opt)).json()
    assert done["completed"], done
    did = done["draft"]["id"]
    pv = client.get(f"{B}/drafts/{did}/preview", params=_q(db_url, institution)).json()
    assert [p["label"] for p in pv["pasos"]] == ["Contexto", "Preparación", "Revisar"]
    assert pv["preparado_no_trabajado"] is False
    total = pv["minutos_totales"]
    adj = client.post(f"{B}/drafts/{did}/adjust", json=_body(
        db_url, institution, adjustment="mas_practica_guiada", idempotency_key="k1")).json()
    assert adj["applied"] and adj["preview"]["minutos_totales"] == total
    again = client.post(f"{B}/drafts/{did}/adjust", json=_body(
        db_url, institution, adjustment="mas_practica_guiada", idempotency_key="k1")).json()
    assert again["preview"]["version"] == adj["preview"]["version"]
    bad = client.post(f"{B}/drafts/{did}/adjust", json=_body(
        db_url, institution, adjustment="inventado"))
    assert bad.status_code == 400
    # preparado != trabajado: registrar ejecución exige guardar primero
    ex = client.post(f"{B}/drafts/{did}/execution", json=_body(db_url, institution, note="Se aplicó"))
    assert ex.status_code == 400


def test_evidence_panel_and_idempotent_link(client, db_url, institution):
    p = client.get(f"{B}/evidence/panel", params=_q(db_url, institution))
    assert p.status_code == 200, p.text
    panel = p.json()
    assert panel["contexto"]["tipo_evaluacion"]["id"] == "anual"
    assert {t["id"] for t in panel["tipos_soporte"]} >= {
        "registro_clase", "muestra_trabajo", "resultado_observado"}
    ref = f"muestra-{uuid.uuid4().hex[:8]}"
    payload = _body(db_url, institution, iddocente=TEACHER, support_type="muestra_trabajo",
                    competence="Planeación", contribution="Muestra de trabajo", file_ref=ref)
    first = client.post(f"{B}/evidence/link", json=payload).json()
    second = client.post(f"{B}/evidence/link", json=payload).json()
    assert first["created"] is True and second["created"] is False
    assert first["evidence"]["id"] == second["evidence"]["id"]
    bad = client.post(f"{B}/evidence/link", json={**payload, "support_type": "otro"})
    assert bad.status_code == 400
    crit = client.get(f"{B}/evidence/criteria", params=_q(db_url, institution))
    assert crit.status_code == 200 and "fuente" in crit.json()


def test_assistant_suggestions_and_history(client, db_url, institution):
    for view in ("dia", "preparar", "seguimiento", "evidencias"):
        r = client.get(f"{B}/assistant/suggestions", params=_q(db_url, institution, view=view))
        assert r.status_code == 200, r.text
        assert r.json()["sugerencias"] and r.json()["usa_informacion"]
    assert client.get(f"{B}/assistant/suggestions",
                      params=_q(db_url, institution, view="nada")).status_code == 400
    h = client.get(f"{B}/chat/history", params=_q(db_url, institution))
    assert h.status_code == 200 and "messages" in h.json()


def test_chat_degrades_without_openai(client, db_url, institution, monkeypatch):
    from app.teacher_agent import service as svc

    async def boom(**_kw):
        raise RuntimeError("sin red")

    monkeypatch.setattr(svc, "run_agent_chat", boom)
    r = client.post(f"{B}/chat", json=_body(
        db_url, institution, iddocente=TEACHER, message="¿Qué priorizo hoy?", view="dia"))
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["degraded"] is True and body["info_used"]
    hist = client.get(f"{B}/chat/history", params=_q(db_url, institution)).json()
    assert len(hist["messages"]) >= 2


def test_screen_endpoints_isolated_between_teachers(client, db_url, institution):
    other = {"iddocente": TEACHER, "db_url": db_url, "user_id": "999999",
             "institution_id": institution}
    for path in ("/followup", "/prepare/context", "/evidence/panel", "/evidence/criteria",
                 "/chat/history"):
        assert client.get(f"{B}{path}", params=other).status_code == 403, path
    assert client.get(f"{B}/assistant/suggestions",
                      params={**other, "view": "dia"}).status_code == 403
