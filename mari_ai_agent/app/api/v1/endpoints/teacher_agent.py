"""API del agente docente nuevo. Prefijo: /api/v1/teacher-agent.

Aislado del agente Mao: usa tablas ta_* y no modifica /chat/teacher.
"""
from __future__ import annotations

import asyncio
import base64
import logging
from typing import Any, Optional

from fastapi import APIRouter, HTTPException, Response

from app.copilot.permissions import (
    assert_can_read_teacher,
    assert_can_write,
    resolve_actor,
)
from app.teacher_agent import documents as ta_docs
from app.teacher_agent import schemas as ta_schemas
from app.teacher_agent import service as ta
from app.teacher_agent.audit import list_events, log_event
from app.teacher_agent.db import session as ta_session
from app.teacher_agent.models import (
    TaAgreement,
    TaAppointment,
    TaDocumentDelivery,
    TaDraft,
    TaEvidence,
    TaPlan,
    TaPoaTask,
    TaTask,
)

logger = logging.getLogger(__name__)
router = APIRouter()


def _actor(payload: Any):
    actor = resolve_actor(
        getattr(payload, "user_id", ""),
        getattr(payload, "role", None),
        getattr(payload, "institution_id", None),
    )
    return actor


def _inst(actor) -> str:
    return actor.institution_id


def _assert_teacher(actor, iddocente: int) -> None:
    assert_can_read_teacher(actor, iddocente)


def _log(db, actor, action, entity_type, entity_id=None, payload=None, result=None, iddocente=None):
    try:
        log_event(
            db, institution_id=_inst(actor), iddocente=iddocente,
            actor=actor.user_id, role=actor.role, action=action,
            entity_type=entity_type, entity_id=entity_id,
            payload=payload or {}, result=result or {},
        )
    except Exception:
        logger.exception("No se pudo registrar evento de auditoría")


@router.get("/health")
async def health():
    return {
        "status": "operational",
        "service": "MariAI Teacher Agent 2.0",
        "mode": "mi_dia+guided+drafts+evidence+agenda+poa",
        "isolated_tables": "ta_*",
    }


@router.post("/sessions")
async def create_session(payload: ta_schemas.SessionCreate):
    actor = _actor(payload)
    _assert_teacher(actor, payload.iddocente)
    assert_can_write(actor)
    with ta_session(payload.db_url) as db:
        return ta.create_session(
            db, iddocente=payload.iddocente,
            institution_id=_inst(actor), context=payload.context,
        )


@router.get("/sessions/{session_id}")
async def get_session(
    session_id: int, iddocente: int, db_url: str, user_id: str,
    role: str = "docente", institution_id: str = "default",
):
    actor = resolve_actor(user_id, role, institution_id)
    _assert_teacher(actor, iddocente)
    with ta_session(db_url) as db:
        try:
            return ta.session_state(
                db, session_id=session_id, institution_id=_inst(actor)
            )
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/day")
async def day(payload: ta_schemas.DayRequest):
    actor = _actor(payload)
    _assert_teacher(actor, payload.iddocente)

    def _run():
        with ta_session(payload.db_url) as db:
            return ta.build_day(
                db,
                iddocente=payload.iddocente,
                institution_id=_inst(actor),
                db_url=payload.db_url,
                period_id=payload.period_id,
                now=payload.now,
            )

    # build_day toca Postgres síncrono; no bloquear el event loop de uvicorn.
    return await asyncio.to_thread(_run)


@router.post("/tasks/{task_id}/actions")
async def task_action(task_id: int, payload: ta_schemas.TaskActionRequest):
    actor = _actor(payload)
    assert_can_write(actor)
    with ta_session(payload.db_url) as db:
        task = db.get(TaTask, task_id)
        if task is None or task.institution_id != _inst(actor):
            raise HTTPException(status_code=404, detail="Tarea no encontrada")
        _assert_teacher(actor, task.iddocente)
        cached = ta._idem_get(db, f"task:{task_id}", payload.idempotency_key)
        if cached:
            return cached.result
        try:
            result = ta.task_action(
                db, task=task, action=payload.action,
                actor=actor.user_id, note=payload.note,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        ta._idem_put(db, f"task:{task_id}", payload.idempotency_key, result)
        _log(db, actor, f"task.{payload.action}", "task", task_id,
             {"note": payload.note}, {"status": result["task"]["status"]},
             iddocente=task.iddocente)
        return result


@router.post("/guided/prepare-class")
async def guided_start(payload: ta_schemas.GuidedStartRequest):
    actor = _actor(payload)
    _assert_teacher(actor, payload.iddocente)
    assert_can_write(actor)
    with ta_session(payload.db_url) as db:
        cached = ta._idem_get(db, "guided:start", payload.idempotency_key)
        if cached:
            return cached.result
        result = ta.start_prepare_class(
            db, iddocente=payload.iddocente, institution_id=_inst(actor),
            context=payload.context,
        )
        ta._idem_put(db, "guided:start", payload.idempotency_key, result)
        _log(db, actor, "guided.start", "session", result["session_id"],
             {"context": payload.context}, {"step": result["step"]["step"]},
             iddocente=payload.iddocente)
        return result


@router.post("/guided/{session_id}/answer")
async def guided_answer(session_id: int, payload: ta_schemas.GuidedAnswerRequest):
    actor = _actor(payload)
    assert_can_write(actor)
    with ta_session(payload.db_url) as db:
        session = db.get(ta.TaSession, session_id)
        if session is None or session.institution_id != _inst(actor):
            raise HTTPException(status_code=404, detail="Sesión no encontrada")
        _assert_teacher(actor, session.iddocente)
        try:
            result = ta.answer_guided(
                db, session=session, answer=payload.answer,
                option_id=payload.option_id, note=payload.note,
                idempotency_key=payload.idempotency_key,
                context_update=payload.context,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        _log(db, actor, "guided.answer", "session", session_id,
             {"option": payload.option_id, "answer": payload.answer},
             {"completed": result.get("completed")}, iddocente=session.iddocente)
        return result


def _get_draft(db, draft_id: int, actor) -> TaDraft:
    draft = db.get(TaDraft, draft_id)
    if draft is None or draft.institution_id != _inst(actor):
        raise HTTPException(status_code=404, detail="Borrador no encontrado")
    assert_can_read_teacher(actor, draft.iddocente)
    return draft


@router.get("/drafts/{draft_id}")
async def get_draft(
    draft_id: int, iddocente: int, db_url: str, user_id: str,
    role: str = "docente", institution_id: str = "default",
    audience: str = "docente",
):
    actor = resolve_actor(user_id, role, institution_id)
    _assert_teacher(actor, iddocente)
    with ta_session(db_url) as db:
        draft = _get_draft(db, draft_id, actor)
        try:
            return ta.get_draft(db, draft_id, _inst(actor), audience=audience)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/drafts/{draft_id}/actions")
async def draft_action(draft_id: int, payload: ta_schemas.DraftActionRequest):
    actor = _actor(payload)
    assert_can_write(actor)

    def _run():
        with ta_session(payload.db_url) as db:
            draft = _get_draft(db, draft_id, actor)
            try:
                result = ta.draft_action(
                    db,
                    draft=draft,
                    action=payload.action,
                    payload=payload.payload,
                )
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            _log(
                db,
                actor,
                "draft.action",
                "draft",
                draft_id,
                {"action": payload.action, "payload": payload.payload},
                {"version": result["version"]},
                iddocente=draft.iddocente,
            )
            return result

    return await asyncio.to_thread(_run)


@router.post("/drafts/{draft_id}/apply")
async def apply_draft(draft_id: int, payload: ta_schemas.DraftApplyRequest):
    actor = _actor(payload)
    assert_can_write(actor)
    with ta_session(payload.db_url) as db:
        draft = _get_draft(db, draft_id, actor)
        result = ta.apply_draft(db, draft=draft, approve=payload.approve, note=payload.note)
        _log(db, actor, "draft.apply", "draft", draft_id,
             {"approve": payload.approve, "note": payload.note},
             {"status": result["status"]}, iddocente=draft.iddocente)
        return result


@router.post("/drafts/{draft_id}/execution")
async def draft_execution(draft_id: int, payload: ta_schemas.DraftApplyRequest):
    actor = _actor(payload)
    assert_can_write(actor)
    with ta_session(payload.db_url) as db:
        draft = _get_draft(db, draft_id, actor)
        try:
            result = ta.register_execution(db, draft=draft, note=payload.note)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        _log(db, actor, "draft.execution", "draft", draft_id,
             {"note": payload.note}, {"status": result["status"]},
             iddocente=draft.iddocente)
        return result


@router.get("/drafts/{draft_id}/download")
async def download_draft(
    draft_id: int, iddocente: int, db_url: str, user_id: str,
    role: str = "docente", institution_id: str = "default",
    audience: str = "docente", fmt: str = "docx",
):
    actor = resolve_actor(user_id, role, institution_id)
    _assert_teacher(actor, iddocente)
    with ta_session(db_url) as db:
        draft = _get_draft(db, draft_id, actor)
        exported = ta_docs.draft_export(
            draft.content or {}, audience=audience, fmt=fmt
        )
    return Response(
        content=exported["content"],
        media_type=(
            "application/pdf" if exported["format"] == "pdf"
            else "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        ),
        headers={"Content-Disposition": f'attachment; filename="{exported["filename"]}"'},
    )


@router.post("/evidence")
async def create_evidence(payload: ta_schemas.EvidenceCreate):
    actor = _actor(payload)
    _assert_teacher(actor, payload.iddocente)
    assert_can_write(actor)
    with ta_session(payload.db_url) as db:
        fields = payload.model_dump(exclude={
            "user_id", "role", "institution_id", "iddocente", "db_url",
        })
        result = ta.create_evidence(
            db, institution_id=_inst(actor), iddocente=payload.iddocente, **fields
        )
        _log(db, actor, "evidence.create", "evidence", result["id"],
             {"kind": result["kind"]}, {"status": result["status"]},
             iddocente=payload.iddocente)
        return result


@router.get("/evidence")
async def list_evidence(
    iddocente: int, db_url: str, user_id: str, role: str = "docente",
    institution_id: str = "default",
):
    actor = resolve_actor(user_id, role, institution_id)
    _assert_teacher(actor, iddocente)
    with ta_session(db_url) as db:
        return {"items": ta.list_evidence(
            db, institution_id=_inst(actor), iddocente=iddocente
        )}


@router.patch("/evidence/{evidence_id}")
async def update_evidence(evidence_id: int, payload: ta_schemas.EvidenceUpdate):
    actor = _actor(payload)
    assert_can_write(actor)
    with ta_session(payload.db_url) as db:
        row = db.get(TaEvidence, evidence_id)
        if row is None or row.institution_id != _inst(actor):
            raise HTTPException(status_code=404, detail="Evidencia no encontrada")
        _assert_teacher(actor, row.iddocente)
        try:
            result = ta.update_evidence(
                db, row=row, status=payload.status,
                observations=payload.observations, reviewer=payload.reviewer,
                observed_result=payload.observed_result, kind=payload.kind,
                competency_type=payload.competency_type,
                criterion_refs=payload.criterion_refs,
                evidence_date=payload.evidence_date, cut=payload.cut,
                plan_id=payload.plan_id,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        _log(db, actor, "evidence.update", "evidence", evidence_id,
             {"status": payload.status, "kind": payload.kind},
             {"status": result["status"]}, iddocente=row.iddocente)
        return result


@router.get("/evidence/export")
async def export_evidence(
    iddocente: int, db_url: str, user_id: str, role: str = "docente",
    institution_id: str = "default", fmt: str = "xlsx",
):
    actor = resolve_actor(user_id, role, institution_id)
    _assert_teacher(actor, iddocente)
    with ta_session(db_url) as db:
        rows = ta.list_evidence(db, institution_id=_inst(actor), iddocente=iddocente)
        exported = ta_docs.evidence_export(
            rows, fmt=fmt, title="Carpeta de evidencias docentes"
        )
    return {
        "filename": exported["filename"],
        "format": exported["format"],
        "content_base64": base64.b64encode(exported["content"]).decode("ascii"),
        "note": "Evidencia para revisión humana; no incluye puntaje ni clasificación automática.",
    }


@router.post("/appointments")
async def create_appointment(payload: ta_schemas.AppointmentCreate):
    actor = _actor(payload)
    _assert_teacher(actor, payload.iddocente)
    assert_can_write(actor)
    with ta_session(payload.db_url) as db:
        result = ta.create_appointment(
            db, institution_id=_inst(actor), iddocente=payload.iddocente,
            student_ref=payload.student_ref, guardian=payload.guardian,
            reason=payload.reason, duration_min=payload.duration_min,
            channel=payload.channel, guardian_authorized=payload.guardian_authorized,
        )
        _log(db, actor, "appointment.create", "appointment", result["id"],
             {"student_ref": payload.student_ref}, {"status": result["status"]},
             iddocente=payload.iddocente)
        return result


@router.get("/appointments")
async def list_appointments(
    iddocente: int, db_url: str, user_id: str, role: str = "docente",
    institution_id: str = "default",
):
    actor = resolve_actor(user_id, role, institution_id)
    _assert_teacher(actor, iddocente)
    with ta_session(db_url) as db:
        return {"items": ta.list_appointments(
            db, institution_id=_inst(actor), iddocente=iddocente
        )}


@router.post("/appointments/{appointment_id}/confirm")
async def confirm_appointment(appointment_id: int, payload: ta_schemas.AppointmentConfirm):
    actor = _actor(payload)
    assert_can_write(actor)
    with ta_session(payload.db_url) as db:
        row = db.get(TaAppointment, appointment_id)
        if row is None or row.institution_id != _inst(actor):
            raise HTTPException(status_code=404, detail="Cita no encontrada")
        _assert_teacher(actor, row.iddocente)
        try:
            result = ta.confirm_appointment(
                db, row=row, slot=payload.slot, approve=payload.approve,
                channel=payload.channel, message=payload.message,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        _log(db, actor, "appointment.confirm", "appointment", appointment_id,
             {"slot": payload.slot}, {"status": result["status"]},
             iddocente=row.iddocente)
        return result


@router.post("/appointments/{appointment_id}/reschedule")
async def reschedule_appointment(
    appointment_id: int, payload: ta_schemas.AppointmentReschedule
):
    actor = _actor(payload)
    assert_can_write(actor)
    with ta_session(payload.db_url) as db:
        row = db.get(TaAppointment, appointment_id)
        if row is None or row.institution_id != _inst(actor):
            raise HTTPException(status_code=404, detail="Cita no encontrada")
        _assert_teacher(actor, row.iddocente)
        result = ta.reschedule_appointment(
            db, row=row, slot=payload.slot, reason=payload.reason
        )
        _log(db, actor, "appointment.reschedule", "appointment", appointment_id,
             {"slot": payload.slot, "reason": payload.reason},
             {"status": result["status"]}, iddocente=row.iddocente)
        return result


@router.post("/agreements")
async def create_agreement(payload: ta_schemas.AgreementCreate):
    actor = _actor(payload)
    _assert_teacher(actor, payload.iddocente)
    assert_can_write(actor)
    with ta_session(payload.db_url) as db:
        result = ta.create_agreement(
            db, institution_id=_inst(actor), iddocente=payload.iddocente,
            appointment_id=payload.appointment_id, commitments=payload.commitments,
            responsible=payload.responsible, review_date=payload.review_date,
        )
        _log(db, actor, "agreement.create", "agreement", result["id"],
             {"appointment_id": payload.appointment_id}, {"status": result["status"]},
             iddocente=payload.iddocente)
        return result


@router.post("/agreements/{agreement_id}/verify")
async def verify_agreement(agreement_id: int, payload: ta_schemas.AgreementVerify):
    actor = _actor(payload)
    assert_can_write(actor)
    with ta_session(payload.db_url) as db:
        row = db.get(TaAgreement, agreement_id)
        if row is None or row.institution_id != _inst(actor):
            raise HTTPException(status_code=404, detail="Acta no encontrada")
        _assert_teacher(actor, row.iddocente)
        result = ta.verify_agreement(
            db, row=row, verified=payload.verified, note=payload.note
        )
        _log(db, actor, "agreement.verify", "agreement", agreement_id,
             {"verified": payload.verified}, {"status": result["status"]},
             iddocente=row.iddocente)
        return result


@router.post("/coexistence/route")
async def coexistence_route(payload: dict):
    facts = str((payload or {}).get("facts") or "")
    if not facts.strip():
        raise HTTPException(status_code=400, detail="Describe los hechos observables.")
    return ta.coexistence_route(facts)


@router.post("/poa")
async def create_poa(payload: ta_schemas.PoaTaskCreate):
    actor = _actor(payload)
    _assert_teacher(actor, payload.iddocente)
    assert_can_write(actor)
    with ta_session(payload.db_url) as db:
        fields = payload.model_dump(exclude={
            "user_id", "role", "institution_id", "iddocente", "db_url",
        })
        result = ta.create_poa_task(
            db, institution_id=_inst(actor), iddocente=payload.iddocente, **fields
        )
        _log(db, actor, "poa.create", "poa", result["id"],
             {"title": payload.title}, {"status": result["status"]},
             iddocente=payload.iddocente)
        return result


@router.get("/poa")
async def list_poa(
    iddocente: int, db_url: str, user_id: str, role: str = "docente",
    institution_id: str = "default",
):
    actor = resolve_actor(user_id, role, institution_id)
    _assert_teacher(actor, iddocente)
    with ta_session(db_url) as db:
        return {"items": ta.list_poa(
            db, institution_id=_inst(actor), iddocente=iddocente
        )}


@router.post("/poa/{poa_id}/actions")
async def poa_action(poa_id: int, payload: ta_schemas.PoaActionRequest):
    actor = _actor(payload)
    assert_can_write(actor)
    with ta_session(payload.db_url) as db:
        row = db.get(TaPoaTask, poa_id)
        if row is None or row.institution_id != _inst(actor):
            raise HTTPException(status_code=404, detail="Compromiso POA no encontrado")
        _assert_teacher(actor, row.iddocente)
        try:
            result = ta.poa_action(db, row=row, action=payload.action, payload=payload.payload)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        _log(db, actor, "poa.action", "poa", poa_id,
             {"action": payload.action}, {"status": result["poa"]["status"]},
             iddocente=row.iddocente)
        return result


@router.post("/deliveries/{delivery_id}/return")
async def return_delivery(delivery_id: int, payload: ta_schemas.DocumentSendRequest):
    actor = _actor(payload)
    assert_can_write(actor)
    with ta_session(payload.db_url) as db:
        row = db.get(TaDocumentDelivery, delivery_id)
        if row is None or row.institution_id != _inst(actor):
            raise HTTPException(status_code=404, detail="Entrega no encontrada")
        _assert_teacher(actor, row.iddocente)
        try:
            result = ta.return_delivery(
                db, row=row, observations=payload.observations or ""
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        _log(db, actor, "delivery.return", "delivery", delivery_id,
             {"observations": payload.observations}, {"status": result["status"]},
             iddocente=row.iddocente)
        return result


@router.post("/deliveries/{delivery_id}/send")
async def send_delivery(delivery_id: int, payload: ta_schemas.DocumentSendRequest):
    actor = _actor(payload)
    assert_can_write(actor)
    with ta_session(payload.db_url) as db:
        row = db.get(TaDocumentDelivery, delivery_id)
        if row is None or row.institution_id != _inst(actor):
            raise HTTPException(status_code=404, detail="Entrega no encontrada")
        _assert_teacher(actor, row.iddocente)
        try:
            result = ta.send_delivery(
                db, row=row, approve=payload.approve,
                verified_received=payload.verified_received,
                observations=payload.observations,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        _log(db, actor, "delivery.send", "delivery", delivery_id,
             {"approve": payload.approve, "verified_received": payload.verified_received},
             {"status": result["status"]}, iddocente=row.iddocente)
        return result


@router.post("/chat")
async def chat(payload: ta_schemas.ChatRequest):
    actor = _actor(payload)
    _assert_teacher(actor, payload.iddocente)
    try:
        return await ta.run_agent_chat(payload=payload, role=actor.role)
    except Exception as exc:  # pragma: no cover - upstream LLM/DB failure
        logger.exception("Teacher agent chat failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.post("/drafts/{draft_id}/verify")
async def verify_draft(draft_id: int, payload: ta_schemas.DraftApplyRequest):
    actor = _actor(payload)
    assert_can_write(actor)
    with ta_session(payload.db_url) as db:
        draft = _get_draft(db, draft_id, actor)
        result = ta.verify_draft(db, draft=draft, institution_id=_inst(actor))
        _log(db, actor, "draft.verify", "draft", draft_id,
             {"note": payload.note}, {"ready": result["ready"]},
             iddocente=draft.iddocente)
        return result


@router.get("/sources")
async def sources(
    iddocente: int, db_url: str, user_id: str, role: str = "docente",
    institution_id: str = "default",
):
    actor = resolve_actor(user_id, role, institution_id)
    _assert_teacher(actor, iddocente)
    with ta_session(db_url) as db:
        return ta.sources_context(db, institution_id=_inst(actor))


@router.get("/reminders")
async def reminders(
    iddocente: int, db_url: str, user_id: str, role: str = "docente",
    institution_id: str = "default", days: int = 3,
):
    actor = resolve_actor(user_id, role, institution_id)
    _assert_teacher(actor, iddocente)
    with ta_session(db_url) as db:
        return ta.build_reminders(
            db, institution_id=_inst(actor), iddocente=iddocente, days=days
        )


@router.get("/poa/summary")
async def poa_summary(
    iddocente: int, db_url: str, user_id: str, role: str = "docente",
    institution_id: str = "default",
):
    actor = resolve_actor(user_id, role, institution_id)
    _assert_teacher(actor, iddocente)
    with ta_session(db_url) as db:
        return ta.poa_summary(
            db, institution_id=_inst(actor), iddocente=iddocente
        )


@router.get("/evidence/matrix")
async def evidence_matrix(
    iddocente: int, db_url: str, user_id: str, role: str = "docente",
    institution_id: str = "default",
):
    actor = resolve_actor(user_id, role, institution_id)
    _assert_teacher(actor, iddocente)
    with ta_session(db_url) as db:
        return ta.evidence_matrix(
            db, institution_id=_inst(actor), iddocente=iddocente
        )


@router.get("/evidence/consolidated")
async def evidence_consolidated(
    iddocente: int, db_url: str, user_id: str, role: str = "docente",
    institution_id: str = "default", fmt: str = "docx",
):
    actor = resolve_actor(user_id, role, institution_id)
    _assert_teacher(actor, iddocente)
    with ta_session(db_url) as db:
        rows = ta.list_evidence(
            db, institution_id=_inst(actor), iddocente=iddocente
        )
        matrix = ta.evidence_matrix(
            db, institution_id=_inst(actor), iddocente=iddocente
        )
        exported = ta_docs.consolidated_export(
            rows, matrix, fmt=fmt,
            title="Consolidado de evaluación docente",
        )
    return {
        "filename": exported["filename"],
        "format": exported["format"],
        "content_base64": base64.b64encode(exported["content"]).decode("ascii"),
        "note": "Documento de revisión; no incluye puntaje ni decisión automática.",
    }


@router.post("/plans")
async def create_plan(payload: ta_schemas.PlanCreate):
    actor = _actor(payload)
    _assert_teacher(actor, payload.iddocente)
    assert_can_write(actor)
    with ta_session(payload.db_url) as db:
        fields = payload.model_dump(exclude={
            "user_id", "role", "institution_id", "iddocente", "db_url",
        })
        try:
            result = ta.create_plan(
                db, institution_id=_inst(actor), iddocente=payload.iddocente, **fields
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        _log(db, actor, "plan.create", "plan", result["id"],
             {"kind": payload.kind}, {"status": result["status"]},
             iddocente=payload.iddocente)
        return result


@router.get("/plans")
async def get_plans(
    iddocente: int, db_url: str, user_id: str, role: str = "docente",
    institution_id: str = "default", kind: Optional[str] = None,
):
    actor = resolve_actor(user_id, role, institution_id)
    _assert_teacher(actor, iddocente)
    with ta_session(db_url) as db:
        return {"items": ta.list_plans(
            db, institution_id=_inst(actor), iddocente=iddocente, kind=kind
        )}


@router.get("/plans/candidates")
async def plan_candidates(
    iddocente: int,
    db_url: str,
    user_id: str,
    role: str = "docente",
    institution_id: str = "default",
    period_id: Optional[int] = None,
    grupo: Optional[str] = None,
    limit: int = 40,
):
    actor = resolve_actor(user_id, role, institution_id)
    _assert_teacher(actor, iddocente)

    def _run():
        with ta_session(db_url) as db:
            return ta.list_plan_candidates(
                db,
                institution_id=_inst(actor),
                iddocente=iddocente,
                period_id=period_id,
                grupo=grupo,
                limit=max(1, min(int(limit or 40), 100)),
            )

    return await asyncio.to_thread(_run)


@router.get("/plans/context")
async def plan_context(
    iddocente: int,
    db_url: str,
    user_id: str,
    role: str = "docente",
    institution_id: str = "default",
    period_id: Optional[int] = None,
    grupo: Optional[str] = None,
    idestumatricula: Optional[int] = None,
):
    actor = resolve_actor(user_id, role, institution_id)
    _assert_teacher(actor, iddocente)

    def _run():
        with ta_session(db_url) as db:
            return ta.plan_selection_summary(
                db,
                institution_id=_inst(actor),
                iddocente=iddocente,
                period_id=period_id,
                grupo=grupo,
                idestumatricula=idestumatricula,
            )

    return await asyncio.to_thread(_run)


@router.post("/plans/prepare")
async def prepare_plan(payload: ta_schemas.PlanPrepare):
    actor = _actor(payload)
    _assert_teacher(actor, payload.iddocente)
    assert_can_write(actor)
    if not payload.student_ref and not payload.idestumatricula:
        raise HTTPException(
            status_code=400,
            detail="Indica student_ref o idestumatricula.",
        )

    def _run():
        with ta_session(payload.db_url) as db:
            try:
                result = ta.prepare_student_plan(
                    db,
                    institution_id=_inst(actor),
                    iddocente=payload.iddocente,
                    db_url=payload.db_url,
                    student_ref=payload.student_ref,
                    idestumatricula=payload.idestumatricula,
                    period_id=payload.period_id,
                    focus_activity_id=payload.focus_activity_id,
                    evaluation_example=payload.evaluation_example,
                )
            except Exception as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            _log(
                db,
                actor,
                "plan.prepare",
                "plan",
                (result.get("plan") or {}).get("id"),
                {
                    "student_ref": payload.student_ref,
                    "idestumatricula": payload.idestumatricula,
                },
                {"created": bool(result.get("plan"))},
                iddocente=payload.iddocente,
            )
            return result

    return await asyncio.to_thread(_run)


@router.get("/plans/{plan_id}/review-proposal")
async def plan_review_proposal(
    plan_id: int,
    iddocente: int,
    db_url: str,
    user_id: str,
    role: str = "docente",
    institution_id: str = "default",
):
    actor = resolve_actor(user_id, role, institution_id)
    with ta_session(db_url) as db:
        row = db.get(TaPlan, plan_id)
        if row is None or row.institution_id != _inst(actor):
            raise HTTPException(status_code=404, detail="Plan no encontrado")
        _assert_teacher(actor, row.iddocente)
        return ta.propose_plan_review(db, row=row)


@router.post("/plans/{plan_id}/share")
async def plan_share(plan_id: int, payload: ta_schemas.PlanShare):
    actor = _actor(payload)
    assert_can_write(actor)
    with ta_session(payload.db_url) as db:
        row = db.get(TaPlan, plan_id)
        if row is None or row.institution_id != _inst(actor):
            raise HTTPException(status_code=404, detail="Plan no encontrado")
        _assert_teacher(actor, row.iddocente)
        try:
            result = ta.share_plan(
                db,
                row=row,
                channel=payload.channel,
                recipient=payload.recipient,
                approve=payload.approve,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        _log(
            db, actor, "plan.share", "plan", plan_id,
            {"channel": payload.channel},
            {"notification_id": (result.get("draft") or {}).get("id")},
            iddocente=row.iddocente,
        )
        return result


@router.post("/plans/{plan_id}/review")
async def review_plan(plan_id: int, payload: ta_schemas.PlanReview):
    actor = _actor(payload)
    assert_can_write(actor)
    with ta_session(payload.db_url) as db:
        row = db.get(TaPlan, plan_id)
        if row is None or row.institution_id != _inst(actor):
            raise HTTPException(status_code=404, detail="Plan no encontrado")
        _assert_teacher(actor, row.iddocente)
        try:
            result = ta.review_plan(
                db, row=row, action=payload.action, note=payload.note,
                evidence_id=payload.evidence_id,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        _log(db, actor, "plan.review", "plan", plan_id,
             {"action": payload.action}, {"status": result["status"]},
             iddocente=row.iddocente)
        return result


@router.get("/audit")
async def audit(
    iddocente: int, db_url: str, user_id: str, role: str = "docente",
    institution_id: str = "default", limit: int = 100,
):
    actor = resolve_actor(user_id, role, institution_id)
    _assert_teacher(actor, iddocente)
    with ta_session(db_url) as db:
        return {"events": list_events(
            db, institution_id=_inst(actor), iddocente=iddocente, limit=limit
        )}
