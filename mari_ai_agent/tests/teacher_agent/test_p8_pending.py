"""P8 (fix C): fuente única de pendientes, errores transitorios, reapertura,
verificación y fechas locales."""
from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from app.teacher_agent import context as ta_ctx
from app.teacher_agent import pending as ta_pending
from app.teacher_agent import priorities as ta_prio
from app.teacher_agent import service as ta
from app.teacher_agent.db import session as ta_session
from tests.teacher_agent._teacher import TEACHER, USER

B = "/api/v1/teacher-agent"


def _q(db_url, institution, **extra):
    return {"iddocente": TEACHER, "db_url": db_url, "user_id": USER,
            "institution_id": institution, **extra}


def _day(client, db_url, institution):
    r = client.post(f"{B}/day", json={
        "user_id": USER, "role": "docente", "institution_id": institution,
        "db_url": db_url, "iddocente": TEACHER})
    assert r.status_code == 200, r.text
    return r.json()


def _canonical(db_url, period_id=None):
    with ta_session(db_url) as db:
        return ta_pending.pending_rows(
            db, iddocente=TEACHER, today=ta_ctx.local_today(), period_id=period_id,
            raise_errors=True,
        )


# --------------------------- H3 / M1: fuente única ---------------------------

def test_pending_counts_agree_across_day_followup_and_detail(client, db_url, institution):
    day = _day(client, db_url, institution)
    pid = (day["context"]["periodo"] or {}).get("id")
    rows = _canonical(db_url, pid)
    total, students = len(rows), len({r["sid"] for r in rows})

    card = next(c for c in day["cards"] if c["id"] == "acompanar_grupo")
    assert card["stats"]["registros_pendientes"] == total
    assert card["stats"]["estudiantes_con_dato_pendiente"] == students

    f = client.get(f"{B}/followup", params=_q(db_url, institution, period_id=pid, limit=100))
    assert f.status_code == 200, f.text
    f = f.json()
    assert f["metricas"]["dato_por_completar"]["count"] == students
    if not f["truncado"]:
        assert sum(s["registros_pendientes"] for s in f["estudiantes"]) == total

    # Alcance «curso/todos» del contexto de planes: misma definición.
    ctx = client.get(f"{B}/plans/context", params=_q(db_url, institution, period_id=pid))
    assert ctx.status_code == 200, ctx.text
    assert ctx.json()["pending_grades_count"] == total

    # Detalle de un estudiante con pendientes: mismo conteo que la lista.
    by_sid = {}
    for r in rows:
        by_sid[r["sid"]] = by_sid.get(r["sid"], 0) + 1
    if by_sid:
        sid, n = next(iter(by_sid.items()))
        one = client.get(f"{B}/plans/context",
                         params=_q(db_url, institution, period_id=pid, idestumatricula=sid))
        assert one.status_code == 200, one.text
        assert one.json()["pending_count"] == n
        row = next((s for s in f["estudiantes"] if s["idestumatricula"] == sid), None)
        if row:
            assert row["registros_pendientes"] == n


def test_candidates_pending_count_is_canonical_for_all(client, db_url, institution):
    r = client.get(f"{B}/plans/candidates", params=_q(db_url, institution, limit=100))
    assert r.status_code == 200, r.text
    body = r.json()
    rows = _canonical(db_url, (body.get("period") or {}).get("id"))
    per = {}
    for row in rows:
        per[row["sid"]] = per.get(row["sid"], 0) + 1
    for item in body["items"]:
        assert item["pending_count"] == per.get(item["idestumatricula"], 0)
        # el detalle se trunca (documentado), el conteo no
        assert len(item["pending_grades"]) <= 6
        assert item["pending_grades_truncated"] == (item["pending_count"] > len(item["pending_grades"]))
    assert body["errors"] == {"pending": False}


# ------------------------------ M10: errores ------------------------------

def test_failed_pending_query_is_not_a_false_zero(client, db_url, institution, monkeypatch):
    _day(client, db_url, institution)  # crea las prioridades abiertas

    def boom(*a, **k):
        raise RuntimeError("db caida")

    monkeypatch.setattr(ta_pending, "pending_rows", boom)
    day = _day(client, db_url, institution)
    assert day["errors"]["pending"] is True and day["partial"] is True
    card = next(c for c in day["cards"] if c["id"] == "acompanar_grupo")
    assert card["stats"]["registros_pendientes"] is None
    assert "sin datos" in card["detail"]
    # no se cierra la prioridad por un fallo transitorio
    with ta_session(db_url) as db:
        from app.teacher_agent.models import TaTask

        closed = db.query(TaTask).filter(
            TaTask.institution_id == institution,
            TaTask.task_type == "registros_pendientes",
            TaTask.status.in_(["cerrada", "descartada"]),
        ).count()
    assert closed == 0

    f = client.get(f"{B}/followup", params=_q(db_url, institution))
    assert f.status_code == 200
    fj = f.json()
    assert fj["errors"]["pending"] is True
    assert fj["metricas"]["dato_por_completar"]["count"] is None


def test_failed_risk_query_marks_error_and_keeps_priority(client, db_url, institution, monkeypatch):
    _day(client, db_url, institution)

    def boom(*a, **k):
        raise RuntimeError("db caida")

    monkeypatch.setattr(ta.copilot_repo, "students_below_threshold", boom)
    day = _day(client, db_url, institution)
    assert day["errors"]["risk"] is True
    card = next(c for c in day["cards"] if c["id"] == "acompanar_grupo")
    assert card["stats"]["en_riesgo"] is None
    with ta_session(db_url) as db:
        from app.teacher_agent.models import TaTask

        assert db.query(TaTask).filter(
            TaTask.institution_id == institution,
            TaTask.task_type == "riesgo_academico",
            TaTask.status == "cerrada",
        ).count() == 0


def test_pending_rows_raise_errors_flag():
    class Boom:
        def begin_nested(self):
            raise RuntimeError("x")

    assert ta_pending.pending_rows(
        Boom(), iddocente=1, today=ta_ctx.local_today()) == []
    with pytest.raises(RuntimeError):
        ta_pending.pending_rows(
            Boom(), iddocente=1, today=ta_ctx.local_today(), raise_errors=True)


# ------------------------------ M12: reapertura ------------------------------

def _evidence(metric, ids):
    return {"metric": metric, "ids": ids, "items": []}


def test_dismissed_reopens_only_if_worse_by_identity(db_url, institution):
    with ta_session(db_url) as db:
        def upsert(metric, ids):
            return ta._upsert_task(
                db, institution_id=institution, iddocente=TEACHER,
                task_type="riesgo_academico", title="t", reason="r", status="sugerida",
                priority=80, due_date=None, impact="pedagogico", source_type="desempeno",
                source_ref="x", evidence=_evidence(metric, ids), steps=[], result={},
                dedup_key="native:riesgo_academico:all",
            )

        task = upsert(2, ["1", "2"])
        ta.task_action(db, task=task, action="no_corresponde", actor="t", note="no aplica")
        assert task.status == "descartada"
        # mismo conjunto -> sigue descartada
        assert upsert(2, ["1", "2"]).status == "descartada"
        # menos casos -> sigue descartada
        assert upsert(1, ["2"]).status == "descartada"
        # mismo conteo pero OTRO estudiante -> empeora, reabre
        reopened = upsert(2, ["1", "3"])
        assert reopened.status == "sugerida"
        assert reopened.result == {}


def test_closed_reopens_when_count_grows(db_url, institution):
    with ta_session(db_url) as db:
        def upsert(metric, ids):
            return ta._upsert_task(
                db, institution_id=institution, iddocente=TEACHER,
                task_type="registros_pendientes", title="t", reason="r",
                status="sugerida", priority=80, due_date=None, impact="pedagogico",
                source_type="planilla", source_ref="x",
                evidence=_evidence(metric, ids), steps=[], result={},
                dedup_key="native:registros_pendientes:all",
            )

        task = upsert(3, ["1"])
        ta.task_action(db, task=task, action="ya_lo_resolvi", actor="t", note="hecho")
        assert task.status == "cerrada"
        assert upsert(3, ["1"]).status == "cerrada"
        assert upsert(5, ["1"]).status == "sugerida"


def test_worsened_helper_legacy_without_ids():
    assert ta_prio.worsened({"metric": 4}, {"closed_metric": 3}) is True
    assert ta_prio.worsened({"metric": 3}, {"closed_metric": 3}) is False
    assert ta_prio.worsened({"metric": 3}, {}) is False


# ------------------------------ M11: alineación ------------------------------

def _draft(content):
    return SimpleNamespace(content=content, verification=None, status="borrador")


def _check(result, check_id):
    return next(c for c in result["checks"] if c["id"] == check_id)


def test_alignment_uses_hacer_descripcion_decir(db_url, institution):
    from app.teacher_agent.verification import verify_draft

    content = {
        "purpose": "Resolver sumas", "success_criteria": ["a"],
        "evaluation": {"instrument": "rúbrica", "criteria": ["x"]},
        "sequence": [
            {"momento": "inicio", "minutos": 10, "hacer": ["El docente modela"]},
            {"momento": "desarrollo", "minutos": 30, "decir": "Observen el ejemplo"},
            {"momento": "cierre", "minutos": 10, "descripcion": "Cierre"},
        ],
    }
    with ta_session(db_url) as db:
        res = verify_draft(db, draft=_draft(content), institution_id=institution)
    assert _check(res, "alineacion")["status"] == "ok"


def test_alignment_without_activities_is_warning_not_block(db_url, institution):
    from app.teacher_agent.verification import verify_draft

    content = {
        "purpose": "Resolver sumas", "success_criteria": ["a"],
        "evaluation": {"instrument": "rúbrica", "criteria": ["x"]},
        "sequence": [],
    }
    with ta_session(db_url) as db:
        res = verify_draft(db, draft=_draft(content), institution_id=institution)
    assert _check(res, "alineacion")["status"] == "warning"

    content["purpose"] = ""
    with ta_session(db_url) as db:
        res = verify_draft(db, draft=_draft(content), institution_id=institution)
    assert _check(res, "alineacion")["status"] == "block"


# ------------------------------ M18 / M4 ------------------------------

def test_proposed_slots_use_colombia_date():
    # 03:00 UTC del 11-dic = 22:00 del 10-dic en Colombia -> primer slot el 11-dic.
    now = datetime(2026, 12, 11, 3, 0, tzinfo=timezone.utc)
    assert ta._proposed_slots(now)[0].startswith("2026-12-11")


def test_local_date_of_naive_utc_reminder():
    assert ta._local_date(datetime(2026, 12, 11, 2, 0)).isoformat() == "2026-12-10"


def test_day_exposes_records_cut_and_due_kind(client, db_url, institution):
    day = _day(client, db_url, institution)
    assert "records_updated_at" in day and "records_updated_label" in day
    for p in day["priorities"]:
        assert "due_kind" in p
        if p["type"] in {"riesgo_academico", "notas_bajas", "cierre_periodo"}:
            assert p["due_kind"] == "period_end"
        if p["type"] == "registros_pendientes":
            assert p["due_kind"] in {"oldest_pending", "period_end"}
