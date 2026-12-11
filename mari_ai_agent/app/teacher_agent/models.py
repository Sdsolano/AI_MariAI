"""Modelos del nuevo agente docente (tablas ta_*, aisladas del agente Mao)."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Optional

from sqlalchemy import (
    Boolean,
    Date,
    DateTime,
    Integer,
    JSON,
    LargeBinary,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class TeacherAgentBase(DeclarativeBase):
    pass


def _now() -> datetime:
    return datetime.now(timezone.utc)


class TaSession(TeacherAgentBase):
    __tablename__ = "ta_sessions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    institution_id: Mapped[str] = mapped_column(String(120), default="default", index=True)
    iddocente: Mapped[int] = mapped_column(Integer, index=True)
    context: Mapped[Optional[dict]] = mapped_column(JSON, default=dict)
    state: Mapped[Optional[dict]] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_now)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=_now, onupdate=_now)


class TaTask(TeacherAgentBase):
    """Prioridad de Mi día / alerta / compromiso."""

    __tablename__ = "ta_tasks"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    institution_id: Mapped[str] = mapped_column(String(120), default="default", index=True)
    iddocente: Mapped[int] = mapped_column(Integer, index=True)
    task_type: Mapped[str] = mapped_column(String(80), index=True)
    title: Mapped[str] = mapped_column(String(240))
    reason: Mapped[str] = mapped_column(Text, default="")
    status: Mapped[str] = mapped_column(String(40), default="sugerida", index=True)
    priority: Mapped[int] = mapped_column(Integer, default=50)
    due_date: Mapped[Optional[Date]] = mapped_column(Date, nullable=True)
    impact: Mapped[str] = mapped_column(String(40), default="pedagogico")
    source_type: Mapped[str] = mapped_column(String(80), default="regla")
    source_ref: Mapped[Optional[str]] = mapped_column(String(240), nullable=True)
    evidence: Mapped[Optional[dict]] = mapped_column(JSON, default=dict)
    steps: Mapped[Optional[dict]] = mapped_column(JSON, default=list)
    result: Mapped[Optional[dict]] = mapped_column(JSON, default=dict)
    remind_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    resolution_note: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    dedup_key: Mapped[str] = mapped_column(String(240), index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_now)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=_now, onupdate=_now)

    __table_args__ = (
        UniqueConstraint("institution_id", "iddocente", "dedup_key", name="uq_ta_task_dedup"),
    )


class TaMessage(TeacherAgentBase):
    __tablename__ = "ta_messages"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[int] = mapped_column(Integer, index=True)
    role: Mapped[str] = mapped_column(String(20))
    content: Mapped[str] = mapped_column(Text)
    options: Mapped[Optional[dict]] = mapped_column(JSON, default=list)
    evidence: Mapped[Optional[dict]] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_now)


class TaDraft(TeacherAgentBase):
    __tablename__ = "ta_drafts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    institution_id: Mapped[str] = mapped_column(String(120), default="default", index=True)
    iddocente: Mapped[int] = mapped_column(Integer, index=True)
    task_id: Mapped[Optional[int]] = mapped_column(Integer, nullable=True, index=True)
    kind: Mapped[str] = mapped_column(String(60), default="secuencia")
    title: Mapped[str] = mapped_column(String(240))
    content: Mapped[Optional[dict]] = mapped_column(JSON, default=dict)
    source_refs: Mapped[Optional[dict]] = mapped_column(JSON, default=list)
    version: Mapped[int] = mapped_column(Integer, default=1)
    audience: Mapped[str] = mapped_column(String(30), default="docente")
    status: Mapped[str] = mapped_column(String(30), default="borrador", index=True)
    verification: Mapped[Optional[dict]] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_now)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=_now, onupdate=_now)


class TaEvidence(TeacherAgentBase):
    __tablename__ = "ta_evidence"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    institution_id: Mapped[str] = mapped_column(String(120), default="default", index=True)
    iddocente: Mapped[int] = mapped_column(Integer, index=True)
    task_id: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    competence: Mapped[str] = mapped_column(String(240), default="")
    contribution: Mapped[str] = mapped_column(String(240), default="")
    criterion: Mapped[str] = mapped_column(String(240), default="")
    description: Mapped[str] = mapped_column(Text, default="")
    source_activity: Mapped[Optional[str]] = mapped_column(String(240), nullable=True)
    file_ref: Mapped[Optional[str]] = mapped_column(String(240), nullable=True)
    author: Mapped[Optional[str]] = mapped_column(String(80), nullable=True)
    version: Mapped[int] = mapped_column(Integer, default=1)
    access_level: Mapped[str] = mapped_column(String(40), default="privado")
    observed_result: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    kind: Mapped[str] = mapped_column(String(30), default="trabajada", index=True)
    competency_type: Mapped[str] = mapped_column(String(30), default="funcional")
    criterion_refs: Mapped[Optional[dict]] = mapped_column(JSON, default=list)
    evidence_date: Mapped[Optional[Date]] = mapped_column(Date, nullable=True)
    cut: Mapped[Optional[str]] = mapped_column(String(40), nullable=True)
    plan_id: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    status: Mapped[str] = mapped_column(String(30), default="sugerida", index=True)
    reviewer: Mapped[Optional[str]] = mapped_column(String(80), nullable=True)
    observations: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    support_type: Mapped[Optional[str]] = mapped_column(String(40), nullable=True)
    source_ref: Mapped[Optional[str]] = mapped_column(String(120), nullable=True)
    reviewed_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_now)


class TaAppointment(TeacherAgentBase):
    __tablename__ = "ta_appointments"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    institution_id: Mapped[str] = mapped_column(String(120), default="default", index=True)
    iddocente: Mapped[int] = mapped_column(Integer, index=True)
    student_ref: Mapped[str] = mapped_column(String(120), default="")
    guardian: Mapped[Optional[str]] = mapped_column(String(160), nullable=True)
    reason: Mapped[str] = mapped_column(Text, default="")
    duration_min: Mapped[int] = mapped_column(Integer, default=20)
    proposed_slots: Mapped[Optional[dict]] = mapped_column(JSON, default=list)
    selected_slot: Mapped[Optional[str]] = mapped_column(String(80), nullable=True)
    status: Mapped[str] = mapped_column(String(30), default="borrador", index=True)
    channel: Mapped[Optional[str]] = mapped_column(String(40), nullable=True)
    message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    approved_by: Mapped[Optional[str]] = mapped_column(String(80), nullable=True)
    guardian_authorized: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_now)


class TaAgreement(TeacherAgentBase):
    __tablename__ = "ta_agreements"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    institution_id: Mapped[str] = mapped_column(String(120), default="default", index=True)
    appointment_id: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    iddocente: Mapped[int] = mapped_column(Integer, index=True)
    commitments: Mapped[Optional[dict]] = mapped_column(JSON, default=list)
    responsible: Mapped[Optional[str]] = mapped_column(String(120), nullable=True)
    review_date: Mapped[Optional[Date]] = mapped_column(Date, nullable=True)
    status: Mapped[str] = mapped_column(String(30), default="borrador", index=True)
    verified: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_now)


class TaPoaTask(TeacherAgentBase):
    __tablename__ = "ta_poa_tasks"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    institution_id: Mapped[str] = mapped_column(String(120), default="default", index=True)
    iddocente: Mapped[int] = mapped_column(Integer, index=True)
    title: Mapped[str] = mapped_column(String(240))
    goal: Mapped[str] = mapped_column(Text, default="")
    steps: Mapped[Optional[dict]] = mapped_column(JSON, default=list)
    responsible: Mapped[Optional[str]] = mapped_column(String(120), nullable=True)
    due_date: Mapped[Optional[Date]] = mapped_column(Date, nullable=True)
    status: Mapped[str] = mapped_column(String(30), default="pendiente", index=True)
    evidence: Mapped[Optional[dict]] = mapped_column(JSON, default=dict)
    approval_required: Mapped[bool] = mapped_column(Boolean, default=True)
    result: Mapped[Optional[dict]] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_now)


class TaDocumentDelivery(TeacherAgentBase):
    __tablename__ = "ta_document_deliveries"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    institution_id: Mapped[str] = mapped_column(String(120), default="default", index=True)
    iddocente: Mapped[int] = mapped_column(Integer, index=True)
    template_id: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    filename: Mapped[str] = mapped_column(String(240), default="")
    content: Mapped[Optional[bytes]] = mapped_column(LargeBinary, nullable=True)
    fields: Mapped[Optional[dict]] = mapped_column(JSON, default=dict)
    status: Mapped[str] = mapped_column(String(30), default="borrador", index=True)
    verified_received: Mapped[bool] = mapped_column(Boolean, default=False)
    observations: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_now)


class TaIdempotency(TeacherAgentBase):
    __tablename__ = "ta_idempotency"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    scope: Mapped[str] = mapped_column(String(160))
    idem_key: Mapped[str] = mapped_column(String(240))
    result: Mapped[Optional[dict]] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_now)

    __table_args__ = (
        UniqueConstraint("scope", "idem_key", name="uq_ta_idempotency"),
    )


class TaPlan(TeacherAgentBase):
    """Plan de mejoramiento del estudiante, desarrollo docente o institucional."""

    __tablename__ = "ta_plans"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    institution_id: Mapped[str] = mapped_column(String(120), default="default", index=True)
    iddocente: Mapped[int] = mapped_column(Integer, index=True)
    kind: Mapped[str] = mapped_column(String(30), default="pdm", index=True)
    student_ref: Mapped[Optional[str]] = mapped_column(String(160), nullable=True)
    title: Mapped[str] = mapped_column(String(240), default="")
    learning: Mapped[str] = mapped_column(Text, default="")
    starting_point: Mapped[str] = mapped_column(Text, default="")
    goal: Mapped[str] = mapped_column(Text, default="")
    activity: Mapped[str] = mapped_column(Text, default="")
    support: Mapped[str] = mapped_column(Text, default="")
    responsible: Mapped[Optional[str]] = mapped_column(String(160), nullable=True)
    review_date: Mapped[Optional[Date]] = mapped_column(Date, nullable=True)
    expected_evidence: Mapped[str] = mapped_column(Text, default="")
    status: Mapped[str] = mapped_column(String(30), default="borrador", index=True)
    result: Mapped[Optional[dict]] = mapped_column(JSON, default=dict)
    source: Mapped[Optional[dict]] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_now)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=_now, onupdate=_now)


class TaEvent(TeacherAgentBase):
    """Bitácora de auditoría: quién pidió, qué operación, datos y decisión."""

    __tablename__ = "ta_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    institution_id: Mapped[str] = mapped_column(String(120), default="default", index=True)
    iddocente: Mapped[Optional[int]] = mapped_column(Integer, nullable=True, index=True)
    actor: Mapped[Optional[str]] = mapped_column(String(80), nullable=True)
    role: Mapped[Optional[str]] = mapped_column(String(40), nullable=True)
    action: Mapped[str] = mapped_column(String(120), index=True)
    entity_type: Mapped[str] = mapped_column(String(80), default="")
    entity_id: Mapped[Optional[str]] = mapped_column(String(80), nullable=True)
    payload: Mapped[Optional[dict]] = mapped_column(JSON, default=dict)
    result: Mapped[Optional[dict]] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_now)
