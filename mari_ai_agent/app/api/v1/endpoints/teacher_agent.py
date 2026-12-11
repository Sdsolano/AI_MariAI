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
    assert_can_review,
    assert_can_write,
    resolve_actor,
)
from app.teacher_agent import assistant as ta_assistant
from app.teacher_agent import documents as ta_docs
from app.teacher_agent import evidence_panel as ta_evpanel
from app.teacher_agent import followup as ta_follow
from app.teacher_agent import prepare as ta_prepare
from app.teacher_agent import schemas as ta_schemas
from app.teacher_agent import service as ta
from app.teacher_agent.evidence_states import REVIEW_DECISIONS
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


def _scope(actor, name: str) -> str:
    """Las claves de idempotencia nunca se comparten entre instituciones ni usuarios."""
    raw = f"{actor.institution_id}|{actor.user_id}|{name}"
    if len(raw) > 150:
        import hashlib
        raw = hashlib.sha1(raw.encode("utf-8")).hexdigest() + "|" + name[:60]
    return raw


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

    def _run():
        with ta_session(payload.db_url) as db:
            return ta.create_session(
                db, iddocente=payload.iddocente,
                institution_id=_inst(actor), context=payload.context,
            )

    return await asyncio.to_thread(_run)


@router.get("/sessions/{session_id}")
async def get_session(
    session_id: int, iddocente: int, db_url: str, user_id: str,
    role: str = "docente", institution_id: str = "default",
):
    actor = resolve_actor(user_id, role, institution_id)
    _assert_teacher(actor, iddocente)

    def _run():
        with ta_session(db_url) as db:
            try:
                state = ta.session_state(
                    db, session_id=session_id, institution_id=_inst(actor)
                )
            except ValueError as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc
            owner = db.get(ta.TaSession, session_id)
            # El docente de la URL no basta: la sesión debe ser de quien consulta.
            _assert_teacher(actor, owner.iddocente)
            return state

    return await asyncio.to_thread(_run)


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

    def _run():
        with ta_session(payload.db_url) as db:
            task = db.get(TaTask, task_id)
            if task is None or task.institution_id != _inst(actor):
                raise HTTPException(status_code=404, detail="Tarea no encontrada")
            _assert_teacher(actor, task.iddocente)
            cached = ta._idem_get(db, _scope(actor, f"task:{task_id}"), payload.idempotency_key)
            if cached:
                return cached.result
            try:
                result = ta.task_action(
                    db, task=task, action=payload.action,
                    actor=actor.user_id, note=payload.note,
                )
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            ta._idem_put(db, _scope(actor, f"task:{task_id}"), payload.idempotency_key, result)
            _log(db, actor, f"task.{payload.action}", "task", task_id,
                 {"note": payload.note}, {"status": result["task"]["status"]},
                 iddocente=task.iddocente)
            return result

    return await asyncio.to_thread(_run)


@router.post("/guided/prepare-class")
async def guided_start(payload: ta_schemas.GuidedStartRequest):
    actor = _actor(payload)
    _assert_teacher(actor, payload.iddocente)
    assert_can_write(actor)

    def _run():
        with ta_session(payload.db_url) as db:
            cached = ta._idem_get(db, _scope(actor, "guided:start"), payload.idempotency_key)
            if cached:
                return cached.result
            result = ta.start_prepare_class(
                db, iddocente=payload.iddocente, institution_id=_inst(actor),
                context=payload.context,
            )
            ta._idem_put(db, _scope(actor, "guided:start"), payload.idempotency_key, result)
            _log(db, actor, "guided.start", "session", result["session_id"],
                 {"context": payload.context}, {"step": result["step"]["step"]},
                 iddocente=payload.iddocente)
            return result

    return await asyncio.to_thread(_run)


@router.post("/guided/{session_id}/answer")
async def guided_answer(session_id: int, payload: ta_schemas.GuidedAnswerRequest):
    actor = _actor(payload)
    assert_can_write(actor)

    def _run():
        with ta_session(payload.db_url) as db:
            session = db.get(ta.TaSession, session_id)
            if session is None or session.institution_id != _inst(actor):
                raise HTTPException(status_code=404, detail="Sesión no encontrada")
            _assert_teacher(actor, session.iddocente)
            cached = ta._idem_get(db, _scope(actor, f"guided:{session_id}:answer"), payload.idempotency_key)
            if cached:
                return cached.result
            try:
                result = ta.answer_guided(
                    db, session=session, answer=payload.answer,
                    option_id=payload.option_id, note=payload.note,
                    idempotency_key=payload.idempotency_key,
                    context_update=payload.context,
                    expected_step=payload.step,
                )
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            ta._idem_put(db, _scope(actor, f"guided:{session_id}:answer"), payload.idempotency_key, result)
            _log(db, actor, "guided.answer", "session", session_id,
                 {"option": payload.option_id, "answer": payload.answer},
                 {"completed": result.get("completed")}, iddocente=session.iddocente)
            return result

    return await asyncio.to_thread(_run)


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

    def _run():
        with ta_session(db_url) as db:
            _get_draft(db, draft_id, actor)
            try:
                return ta.get_draft(db, draft_id, _inst(actor), audience=audience)
            except ValueError as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc

    return await asyncio.to_thread(_run)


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

    def _run():
        with ta_session(payload.db_url) as db:
            draft = _get_draft(db, draft_id, actor)
            try:
                result = ta.apply_draft(db, draft=draft, approve=payload.approve, note=payload.note)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            _log(db, actor, "draft.apply", "draft", draft_id,
                 {"approve": payload.approve, "note": payload.note},
                 {"status": result["status"]}, iddocente=draft.iddocente)
            return result

    return await asyncio.to_thread(_run)


@router.post("/drafts/{draft_id}/execution")
async def draft_execution(draft_id: int, payload: ta_schemas.DraftApplyRequest):
    actor = _actor(payload)
    assert_can_write(actor)

    def _run():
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

    return await asyncio.to_thread(_run)


@router.get("/drafts/{draft_id}/download")
async def download_draft(
    draft_id: int, iddocente: int, db_url: str, user_id: str,
    role: str = "docente", institution_id: str = "default",
    audience: str = "docente", fmt: str = "docx",
):
    actor = resolve_actor(user_id, role, institution_id)
    _assert_teacher(actor, iddocente)

    def _run():
        with ta_session(db_url) as db:
            draft = _get_draft(db, draft_id, actor)
            return ta_docs.draft_export(
                draft.content or {}, audience=audience, fmt=fmt
            )

    exported = await asyncio.to_thread(_run)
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

    def _run():
        with ta_session(payload.db_url) as db:
            fields = payload.model_dump(exclude={
                "user_id", "role", "institution_id", "iddocente", "db_url", "idempotency_key",
            })
            cached = ta._idem_get(db, _scope(actor, "evidence:create"), payload.idempotency_key)
            if cached:
                return cached.result
            result = ta.create_evidence(
                db, institution_id=_inst(actor), iddocente=payload.iddocente, **fields
            )
            ta._idem_put(db, _scope(actor, "evidence:create"), payload.idempotency_key, result)
            _log(db, actor, "evidence.create", "evidence", result["id"],
                 {"kind": result["kind"]}, {"status": result["status"]},
                 iddocente=payload.iddocente)
            return result

    return await asyncio.to_thread(_run)


@router.get("/evidence")
async def list_evidence(
    iddocente: int, db_url: str, user_id: str, role: str = "docente",
    institution_id: str = "default",
):
    actor = resolve_actor(user_id, role, institution_id)
    _assert_teacher(actor, iddocente)

    def _run():
        with ta_session(db_url) as db:
            return {"items": ta.list_evidence(
                db, institution_id=_inst(actor), iddocente=iddocente
            )}

    return await asyncio.to_thread(_run)


@router.patch("/evidence/{evidence_id}")
async def update_evidence(evidence_id: int, payload: ta_schemas.EvidenceUpdate):
    actor = _actor(payload)
    new_status = (payload.status or "").strip().lower()

    def _run():
        with ta_session(payload.db_url) as db:
            row = db.get(TaEvidence, evidence_id)
            if row is None or row.institution_id != _inst(actor):
                raise HTTPException(status_code=404, detail="Evidencia no encontrada")
            _assert_teacher(actor, row.iddocente)
            # Validar/devolver es decisión de la persona evaluadora, no del docente dueño.
            # Descartar una sugerencia propia (sugerida -> devuelta) no es una revisión.
            discards_suggestion = new_status == "devuelta" and row.status == "sugerida"
            if new_status in REVIEW_DECISIONS and not discards_suggestion:
                assert_can_review(actor)
            else:
                assert_can_write(actor)
            try:
                result = ta.update_evidence(
                    db, row=row, status=payload.status,
                    observations=payload.observations,
                    # El revisor es la identidad autenticada, no texto libre del cliente.
                    reviewer=(
                        str(actor.user_id)[:80]
                        if new_status in REVIEW_DECISIONS else None
                    ),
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

    return await asyncio.to_thread(_run)


@router.get("/evidence/export")
async def export_evidence(
    iddocente: int, db_url: str, user_id: str, role: str = "docente",
    institution_id: str = "default", fmt: str = "xlsx",
):
    actor = resolve_actor(user_id, role, institution_id)
    _assert_teacher(actor, iddocente)

    def _run():
        with ta_session(db_url) as db:
            rows = ta.list_evidence(db, institution_id=_inst(actor), iddocente=iddocente)
        return ta_docs.evidence_export(
            rows, fmt=fmt, title="Carpeta de evidencias docentes"
        )

    exported = await asyncio.to_thread(_run)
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

    def _run():
        with ta_session(payload.db_url) as db:
            cached = ta._idem_get(db, _scope(actor, "appointment:create"), payload.idempotency_key)
            if cached:
                return cached.result
            result = ta.create_appointment(
                db, institution_id=_inst(actor), iddocente=payload.iddocente,
                student_ref=payload.student_ref, guardian=payload.guardian,
                reason=payload.reason, duration_min=payload.duration_min,
                channel=payload.channel, guardian_authorized=payload.guardian_authorized,
            )
            ta._idem_put(db, _scope(actor, "appointment:create"), payload.idempotency_key, result)
            _log(db, actor, "appointment.create", "appointment", result["id"],
                 {"student_ref": payload.student_ref}, {"status": result["status"]},
                 iddocente=payload.iddocente)
            return result

    return await asyncio.to_thread(_run)


@router.get("/appointments")
async def list_appointments(
    iddocente: int, db_url: str, user_id: str, role: str = "docente",
    institution_id: str = "default",
):
    actor = resolve_actor(user_id, role, institution_id)
    _assert_teacher(actor, iddocente)

    def _run():
        with ta_session(db_url) as db:
            return {"items": ta.list_appointments(
                db, institution_id=_inst(actor), iddocente=iddocente
            )}

    return await asyncio.to_thread(_run)


@router.post("/appointments/{appointment_id}/confirm")
async def confirm_appointment(appointment_id: int, payload: ta_schemas.AppointmentConfirm):
    actor = _actor(payload)
    assert_can_write(actor)

    def _run():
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

    return await asyncio.to_thread(_run)


@router.post("/appointments/{appointment_id}/reschedule")
async def reschedule_appointment(
    appointment_id: int, payload: ta_schemas.AppointmentReschedule
):
    actor = _actor(payload)
    assert_can_write(actor)

    def _run():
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

    return await asyncio.to_thread(_run)


@router.post("/agreements")
async def create_agreement(payload: ta_schemas.AgreementCreate):
    actor = _actor(payload)
    _assert_teacher(actor, payload.iddocente)
    assert_can_write(actor)

    def _run():
        with ta_session(payload.db_url) as db:
            cached = ta._idem_get(db, _scope(actor, "agreement:create"), payload.idempotency_key)
            if cached:
                return cached.result
            result = ta.create_agreement(
                db, institution_id=_inst(actor), iddocente=payload.iddocente,
                appointment_id=payload.appointment_id, commitments=payload.commitments,
                responsible=payload.responsible, review_date=payload.review_date,
            )
            ta._idem_put(db, _scope(actor, "agreement:create"), payload.idempotency_key, result)
            _log(db, actor, "agreement.create", "agreement", result["id"],
                 {"appointment_id": payload.appointment_id}, {"status": result["status"]},
                 iddocente=payload.iddocente)
            return result

    return await asyncio.to_thread(_run)


@router.post("/agreements/{agreement_id}/verify")
async def verify_agreement(agreement_id: int, payload: ta_schemas.AgreementVerify):
    actor = _actor(payload)
    assert_can_write(actor)

    def _run():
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

    return await asyncio.to_thread(_run)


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

    def _run():
        with ta_session(payload.db_url) as db:
            fields = payload.model_dump(exclude={
                "user_id", "role", "institution_id", "iddocente", "db_url", "idempotency_key",
            })
            cached = ta._idem_get(db, _scope(actor, "poa:create"), payload.idempotency_key)
            if cached:
                return cached.result
            result = ta.create_poa_task(
                db, institution_id=_inst(actor), iddocente=payload.iddocente, **fields
            )
            ta._idem_put(db, _scope(actor, "poa:create"), payload.idempotency_key, result)
            _log(db, actor, "poa.create", "poa", result["id"],
                 {"title": payload.title}, {"status": result["status"]},
                 iddocente=payload.iddocente)
            return result

    return await asyncio.to_thread(_run)


@router.get("/poa")
async def list_poa(
    iddocente: int, db_url: str, user_id: str, role: str = "docente",
    institution_id: str = "default",
):
    actor = resolve_actor(user_id, role, institution_id)
    _assert_teacher(actor, iddocente)

    def _run():
        with ta_session(db_url) as db:
            return {"items": ta.list_poa(
                db, institution_id=_inst(actor), iddocente=iddocente
            )}

    return await asyncio.to_thread(_run)


@router.post("/poa/{poa_id}/actions")
async def poa_action(poa_id: int, payload: ta_schemas.PoaActionRequest):
    actor = _actor(payload)
    assert_can_write(actor)

    def _run():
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

    return await asyncio.to_thread(_run)


@router.post("/deliveries/{delivery_id}/return")
async def return_delivery(delivery_id: int, payload: ta_schemas.DocumentSendRequest):
    actor = _actor(payload)
    assert_can_write(actor)

    def _run():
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

    return await asyncio.to_thread(_run)


@router.post("/deliveries/{delivery_id}/send")
async def send_delivery(delivery_id: int, payload: ta_schemas.DocumentSendRequest):
    actor = _actor(payload)
    assert_can_write(actor)

    def _run():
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

    return await asyncio.to_thread(_run)


@router.post("/chat")
async def chat(payload: ta_schemas.ChatRequest):
    actor = _actor(payload)
    _assert_teacher(actor, payload.iddocente)
    assert_can_write(actor)
    conversation_id = payload.conversation_id or f"agent:{payload.iddocente}:{_inst(actor)}"
    view = (payload.view or "dia").strip().lower()
    degraded = False
    try:
        result = await ta.run_agent_chat(payload=payload, role=actor.role)
        answer = str(result.get("response") or "")
        used = ta_assistant.info_used_from_turn(result)
    except Exception as exc:  # noqa: BLE001 - sin red/clave: se degrada con datos
        logger.warning("Chat degradado (%s): %s", type(exc).__name__, exc)
        degraded = True

        def _fallback():
            with ta_session(payload.db_url) as db:
                sug = ta_assistant.suggestions(
                    db, institution_id=_inst(actor), iddocente=payload.iddocente,
                    view=view if view in ta_assistant.VIEWS else "dia",
                )
            return sug

        sug = await asyncio.to_thread(_fallback)
        answer = ta_assistant.fallback_answer(sug["welcome"])
        used = sug["usa_informacion"]
        result = {"response": answer, "options": [
            {"id": x["id"], "label": x["label"]} for x in sug["sugerencias"]
        ], "function_calls_made": [], "evidence": []}

    def _persist():
        with ta_session(payload.db_url) as db:
            logged = ta_assistant.log_turn(
                db, institution_id=_inst(actor), iddocente=payload.iddocente,
                conversation_id=conversation_id, view=view,
                user_message=payload.message, assistant_message=answer,
                info_used=used, degraded=degraded,
            )
            _log(db, actor, "chat.turn", "conversation", conversation_id,
                 {"view": view, "chars": len(payload.message or "")},
                 {"degraded": degraded, "info_used": [u["fuente"] for u in used]},
                 iddocente=payload.iddocente)
            return logged

    logged = await asyncio.to_thread(_persist)
    return {**result, "conversation_id": conversation_id, "info_used": used,
            "degraded": degraded, "messages": [logged["user_message"], logged["assistant_message"]]}


@router.get("/chat/history")
async def chat_history(
    iddocente: int, db_url: str, user_id: str, role: str = "docente",
    institution_id: str = "default", conversation_id: Optional[str] = None,
    limit: int = 50,
):
    actor = resolve_actor(user_id, role, institution_id)
    _assert_teacher(actor, iddocente)
    cid = conversation_id or f"agent:{iddocente}:{_inst(actor)}"

    def _run():
        with ta_session(db_url) as db:
            return ta_assistant.chat_history(
                db, institution_id=_inst(actor), iddocente=iddocente,
                conversation_id=cid, limit=limit,
            )

    return await asyncio.to_thread(_run)


@router.get("/assistant/suggestions")
async def assistant_suggestions(
    iddocente: int, db_url: str, user_id: str, view: str = "dia",
    role: str = "docente", institution_id: str = "default",
):
    actor = resolve_actor(user_id, role, institution_id)
    _assert_teacher(actor, iddocente)

    def _run():
        with ta_session(db_url) as db:
            try:
                return ta_assistant.suggestions(
                    db, institution_id=_inst(actor), iddocente=iddocente, view=view,
                )
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

    return await asyncio.to_thread(_run)


@router.get("/followup")
async def followup(
    iddocente: int, db_url: str, user_id: str, role: str = "docente",
    institution_id: str = "default", period_id: Optional[int] = None,
    id_grado_grupo: Optional[int] = None, idasignatura: Optional[int] = None,
    idestumatricula: Optional[int] = None, q: Optional[str] = None, limit: int = 30,
):
    actor = resolve_actor(user_id, role, institution_id)
    _assert_teacher(actor, iddocente)

    def _run():
        with ta_session(db_url) as db:
            return ta_follow.build_followup(
                db, institution_id=_inst(actor), iddocente=iddocente,
                period_id=period_id, grupo_id=id_grado_grupo,
                asignatura_id=idasignatura, idestumatricula=idestumatricula,
                q=q, limit=limit,
            )

    result = await asyncio.to_thread(_run)
    if result.get("error"):
        raise HTTPException(status_code=int(result.get("status") or 400),
                            detail=result["error"])
    return result


@router.get("/prepare/context")
async def prepare_context(
    iddocente: int, db_url: str, user_id: str, role: str = "docente",
    institution_id: str = "default", period_id: Optional[int] = None,
):
    actor = resolve_actor(user_id, role, institution_id)
    _assert_teacher(actor, iddocente)

    def _run():
        with ta_session(db_url) as db:
            return ta_prepare.prepare_context(
                db, institution_id=_inst(actor), iddocente=iddocente, period_id=period_id,
            )

    return await asyncio.to_thread(_run)


@router.get("/drafts/{draft_id}/preview")
async def draft_preview(
    draft_id: int, iddocente: int, db_url: str, user_id: str,
    role: str = "docente", institution_id: str = "default",
):
    actor = resolve_actor(user_id, role, institution_id)

    def _run():
        with ta_session(db_url) as db:
            draft = _get_draft(db, draft_id, actor)
            return ta_prepare.draft_preview(db, draft=draft, institution_id=_inst(actor))

    return await asyncio.to_thread(_run)


@router.post("/drafts/{draft_id}/adjust")
async def draft_adjust(draft_id: int, payload: ta_schemas.AdjustRequest):
    actor = _actor(payload)
    assert_can_write(actor)

    def _run():
        with ta_session(payload.db_url) as db:
            draft = _get_draft(db, draft_id, actor)
            cached = ta._idem_get(db, _scope(actor, f"draft:{draft_id}:adjust"), payload.idempotency_key)
            if cached:
                return cached.result
            try:
                result = ta_prepare.apply_adjustment(
                    db, draft=draft, adjustment=payload.adjustment,
                    institution_id=_inst(actor),
                )
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            ta._idem_put(db, _scope(actor, f"draft:{draft_id}:adjust"), payload.idempotency_key, result)
            _log(db, actor, "draft.adjust", "draft", draft_id,
                 {"adjustment": payload.adjustment},
                 {"applied": result.get("applied"), "version": draft.version},
                 iddocente=draft.iddocente)
            return result

    return await asyncio.to_thread(_run)


@router.get("/evidence/panel")
async def evidence_panel(
    iddocente: int, db_url: str, user_id: str, role: str = "docente",
    institution_id: str = "default", anio: Optional[int] = None,
):
    actor = resolve_actor(user_id, role, institution_id)
    _assert_teacher(actor, iddocente)

    def _run():
        with ta_session(db_url) as db:
            return ta_evpanel.build_panel(
                db, institution_id=_inst(actor), iddocente=iddocente, anio=anio,
            )

    return await asyncio.to_thread(_run)


@router.get("/evidence/criteria")
async def evidence_criteria(
    iddocente: int, db_url: str, user_id: str, role: str = "docente",
    institution_id: str = "default",
):
    actor = resolve_actor(user_id, role, institution_id)
    _assert_teacher(actor, iddocente)

    def _run():
        with ta_session(db_url) as db:
            return ta_evpanel.evidence_criteria(db, _inst(actor))

    return await asyncio.to_thread(_run)


@router.post("/evidence/link")
async def link_evidence(payload: ta_schemas.EvidenceLink):
    actor = _actor(payload)
    _assert_teacher(actor, payload.iddocente)
    assert_can_write(actor)

    def _run():
        with ta_session(payload.db_url) as db:
            cached = ta._idem_get(db, _scope(actor, "evidence:link"), payload.idempotency_key)
            if cached:
                return cached.result
            try:
                result = ta_evpanel.link_evidence(
                    db, institution_id=_inst(actor), iddocente=payload.iddocente,
                    support_type=payload.support_type, competence=payload.competence,
                    contribution=payload.contribution, criterion=payload.criterion,
                    description=payload.description, source_activity=payload.source_activity,
                    file_ref=payload.file_ref, observed_result=payload.observed_result,
                    evidence_id=payload.evidence_id, draft_id=payload.draft_id,
                    competency_type=payload.competency_type,
                )
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            ta._idem_put(db, _scope(actor, "evidence:link"), payload.idempotency_key, result)
            _log(db, actor, "evidence.link", "evidence", result["evidence"]["id"],
                 {"support_type": payload.support_type, "draft_id": payload.draft_id},
                 {"created": result["created"], "status": result["evidence"]["status"]},
                 iddocente=payload.iddocente)
            return result

    return await asyncio.to_thread(_run)


@router.post("/drafts/{draft_id}/verify")
async def verify_draft(draft_id: int, payload: ta_schemas.DraftApplyRequest):
    actor = _actor(payload)
    assert_can_write(actor)

    def _run():
        with ta_session(payload.db_url) as db:
            draft = _get_draft(db, draft_id, actor)
            result = ta.verify_draft(db, draft=draft, institution_id=_inst(actor))
            _log(db, actor, "draft.verify", "draft", draft_id,
                 {"note": payload.note}, {"ready": result["ready"]},
                 iddocente=draft.iddocente)
            return result

    return await asyncio.to_thread(_run)


@router.get("/sources")
async def sources(
    iddocente: int, db_url: str, user_id: str, role: str = "docente",
    institution_id: str = "default",
):
    actor = resolve_actor(user_id, role, institution_id)
    _assert_teacher(actor, iddocente)

    def _run():
        with ta_session(db_url) as db:
            return ta.sources_context(db, institution_id=_inst(actor))

    return await asyncio.to_thread(_run)


@router.get("/reminders")
async def reminders(
    iddocente: int, db_url: str, user_id: str, role: str = "docente",
    institution_id: str = "default", days: int = 3,
):
    actor = resolve_actor(user_id, role, institution_id)
    _assert_teacher(actor, iddocente)

    def _run():
        with ta_session(db_url) as db:
            return ta.build_reminders(
                db, institution_id=_inst(actor), iddocente=iddocente, days=days
            )

    return await asyncio.to_thread(_run)


@router.get("/poa/summary")
async def poa_summary(
    iddocente: int, db_url: str, user_id: str, role: str = "docente",
    institution_id: str = "default",
):
    actor = resolve_actor(user_id, role, institution_id)
    _assert_teacher(actor, iddocente)

    def _run():
        with ta_session(db_url) as db:
            return ta.poa_summary(
                db, institution_id=_inst(actor), iddocente=iddocente
            )

    return await asyncio.to_thread(_run)


@router.get("/evidence/matrix")
async def evidence_matrix(
    iddocente: int, db_url: str, user_id: str, role: str = "docente",
    institution_id: str = "default",
):
    actor = resolve_actor(user_id, role, institution_id)
    _assert_teacher(actor, iddocente)

    def _run():
        with ta_session(db_url) as db:
            return ta.evidence_matrix(
                db, institution_id=_inst(actor), iddocente=iddocente
            )

    return await asyncio.to_thread(_run)


@router.get("/evidence/consolidated")
async def evidence_consolidated(
    iddocente: int, db_url: str, user_id: str, role: str = "docente",
    institution_id: str = "default", fmt: str = "docx",
):
    actor = resolve_actor(user_id, role, institution_id)
    _assert_teacher(actor, iddocente)

    def _run():
        with ta_session(db_url) as db:
            rows = ta.list_evidence(
                db, institution_id=_inst(actor), iddocente=iddocente
            )
            matrix = ta.evidence_matrix(
                db, institution_id=_inst(actor), iddocente=iddocente
            )
        return ta_docs.consolidated_export(
            rows, matrix, fmt=fmt,
            title="Consolidado de evaluación docente",
        )

    exported = await asyncio.to_thread(_run)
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

    def _run():
        with ta_session(payload.db_url) as db:
            fields = payload.model_dump(exclude={
                "user_id", "role", "institution_id", "iddocente", "db_url", "idempotency_key",
            })
            try:
                cached = ta._idem_get(db, _scope(actor, "plan:create"), payload.idempotency_key)
                if cached:
                    return cached.result
                result = ta.create_plan(
                    db, institution_id=_inst(actor), iddocente=payload.iddocente, **fields
                )
                ta._idem_put(db, _scope(actor, "plan:create"), payload.idempotency_key, result)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            _log(db, actor, "plan.create", "plan", result["id"],
                 {"kind": payload.kind}, {"status": result["status"]},
                 iddocente=payload.iddocente)
            return result

    return await asyncio.to_thread(_run)


@router.get("/plans")
async def get_plans(
    iddocente: int, db_url: str, user_id: str, role: str = "docente",
    institution_id: str = "default", kind: Optional[str] = None,
):
    actor = resolve_actor(user_id, role, institution_id)
    _assert_teacher(actor, iddocente)

    def _run():
        with ta_session(db_url) as db:
            return {"items": ta.list_plans(
                db, institution_id=_inst(actor), iddocente=iddocente, kind=kind
            )}

    return await asyncio.to_thread(_run)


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
            cached = ta._idem_get(db, _scope(actor, "plan:prepare"), payload.idempotency_key)
            if cached:
                return cached.result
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
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            except Exception as exc:  # no exponer SQL/hosts al cliente
                logger.exception("plans/prepare falló: %s", exc)
                raise HTTPException(
                    status_code=500,
                    detail="No pude preparar el plan de apoyo en este momento. Inténtalo de nuevo.",
                ) from exc
            ta._idem_put(db, _scope(actor, "plan:prepare"), payload.idempotency_key, result)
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

    def _run():
        with ta_session(db_url) as db:
            row = db.get(TaPlan, plan_id)
            if row is None or row.institution_id != _inst(actor):
                raise HTTPException(status_code=404, detail="Plan no encontrado")
            _assert_teacher(actor, row.iddocente)
            return ta.propose_plan_review(db, row=row)

    return await asyncio.to_thread(_run)


@router.post("/plans/{plan_id}/share")
async def plan_share(plan_id: int, payload: ta_schemas.PlanShare):
    actor = _actor(payload)
    assert_can_write(actor)

    def _run():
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

    return await asyncio.to_thread(_run)


@router.post("/plans/{plan_id}/review")
async def review_plan(plan_id: int, payload: ta_schemas.PlanReview):
    actor = _actor(payload)
    assert_can_write(actor)

    def _run():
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

    return await asyncio.to_thread(_run)


@router.get("/audit")
async def audit(
    iddocente: int, db_url: str, user_id: str, role: str = "docente",
    institution_id: str = "default", limit: int = 100,
):
    actor = resolve_actor(user_id, role, institution_id)
    _assert_teacher(actor, iddocente)

    def _run():
        with ta_session(db_url) as db:
            return {"events": list_events(
                db, institution_id=_inst(actor), iddocente=iddocente, limit=limit
            )}

    return await asyncio.to_thread(_run)
