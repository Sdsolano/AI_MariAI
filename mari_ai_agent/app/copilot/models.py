"""SQLAlchemy models for the MariAI copilot layer.

These tables are additive and use the ``copilot_`` prefix so they can live in
the same Postgres database as the legacy academic schema without collisions.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Optional

from sqlalchemy import (
    Boolean,
    Float,
    Date,
    DateTime,
    Integer,
    JSON,
    LargeBinary,
    String,
    Text,
    UniqueConstraint,
    Index,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class CopilotBase(DeclarativeBase):
    pass


def _now() -> datetime:
    return datetime.utcnow()


class InstitutionalDocument(CopilotBase):
    __tablename__ = "copilot_institutional_documents"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    institution_id: Mapped[str] = mapped_column(String(120), default="default", index=True)
    doc_type: Mapped[str] = mapped_column(String(40), index=True)
    name: Mapped[str] = mapped_column(String(240))
    version: Mapped[int] = mapped_column(Integer, default=1)
    content: Mapped[str] = mapped_column(Text, default="")
    meta: Mapped[Optional[dict]] = mapped_column(JSON, default=dict)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, index=True)
    created_by: Mapped[Optional[str]] = mapped_column(String(80), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_now)

    __table_args__ = (
        Index(
            "ix_copilot_doc_active",
            "institution_id",
            "doc_type",
            "name",
            "is_active",
        ),
    )


class SieRule(CopilotBase):
    __tablename__ = "copilot_sie_rules"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    institution_id: Mapped[str] = mapped_column(String(120), default="default", index=True)
    code: Mapped[str] = mapped_column(String(80))
    name: Mapped[str] = mapped_column(String(240))
    scope: Mapped[str] = mapped_column(String(60), default="grades", index=True)
    condition: Mapped[dict] = mapped_column(JSON, default=dict)
    exceptions: Mapped[Optional[dict]] = mapped_column(JSON, default=dict)
    severity: Mapped[str] = mapped_column(String(30), default="media")
    requires_evidence: Mapped[bool] = mapped_column(Boolean, default=True)
    version: Mapped[int] = mapped_column(Integer, default=1)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, index=True)
    source_document_id: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_now)

    __table_args__ = (
        UniqueConstraint(
            "institution_id", "code", "version", name="uq_copilot_rule_code_version"
        ),
    )


class CopilotRecommendation(CopilotBase):
    __tablename__ = "copilot_recommendations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    institution_id: Mapped[str] = mapped_column(String(120), default="default", index=True)
    iddocente: Mapped[int] = mapped_column(Integer, index=True)
    kind: Mapped[str] = mapped_column(String(60), index=True)
    title: Mapped[str] = mapped_column(String(240))
    reason: Mapped[str] = mapped_column(Text, default="")
    priority: Mapped[int] = mapped_column(Integer, default=50)
    source: Mapped[str] = mapped_column(String(80), default="regla")
    source_version: Mapped[Optional[str]] = mapped_column(String(80), nullable=True)
    evidence: Mapped[Optional[dict]] = mapped_column(JSON, default=dict)
    deadline: Mapped[Optional[Date]] = mapped_column(Date, nullable=True)
    action_suggested: Mapped[Optional[str]] = mapped_column(String(80), nullable=True)
    status: Mapped[str] = mapped_column(String(30), default="nueva", index=True)
    dedup_key: Mapped[str] = mapped_column(String(240), index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_now)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=_now, onupdate=_now)

    __table_args__ = (
        UniqueConstraint(
            "institution_id", "iddocente", "dedup_key",
            name="uq_copilot_reco_dedup",
        ),
    )


class RecommendationEvent(CopilotBase):
    __tablename__ = "copilot_recommendation_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    recommendation_id: Mapped[int] = mapped_column(Integer, index=True)
    from_status: Mapped[Optional[str]] = mapped_column(String(30), nullable=True)
    to_status: Mapped[str] = mapped_column(String(30))
    actor: Mapped[Optional[str]] = mapped_column(String(80), nullable=True)
    note: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_now)


class InstitutionalTemplate(CopilotBase):
    __tablename__ = "copilot_templates"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    institution_id: Mapped[str] = mapped_column(String(120), default="default", index=True)
    doc_type: Mapped[str] = mapped_column(String(60), default="documento")
    name: Mapped[str] = mapped_column(String(240))
    version: Mapped[int] = mapped_column(Integer, default=1)
    filename: Mapped[str] = mapped_column(String(240))
    content: Mapped[bytes] = mapped_column(LargeBinary)
    is_institutional: Mapped[bool] = mapped_column(Boolean, default=False, index=True)
    owner_id: Mapped[Optional[str]] = mapped_column(String(80), nullable=True)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_now)

    __table_args__ = (
        UniqueConstraint(
            "institution_id", "name", "version", name="uq_copilot_template_version"
        ),
    )


class GeneratedDocument(CopilotBase):
    __tablename__ = "copilot_generated_documents"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    template_id: Mapped[Optional[int]] = mapped_column(Integer, nullable=True, index=True)
    institution_id: Mapped[str] = mapped_column(String(120), default="default", index=True)
    owner_id: Mapped[Optional[str]] = mapped_column(String(80), nullable=True)
    filename: Mapped[str] = mapped_column(String(240))
    content: Mapped[bytes] = mapped_column(LargeBinary)
    fields: Mapped[Optional[dict]] = mapped_column(JSON, default=dict)
    status: Mapped[str] = mapped_column(String(30), default="borrador")
    source_version: Mapped[Optional[str]] = mapped_column(String(80), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_now)


class PdmPlan(CopilotBase):
    __tablename__ = "copilot_pdm"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    institution_id: Mapped[str] = mapped_column(String(120), default="default", index=True)
    iddocente: Mapped[int] = mapped_column(Integer, index=True)
    student_ref: Mapped[str] = mapped_column(String(120), default="")
    competencia: Mapped[str] = mapped_column(String(240), default="")
    objective: Mapped[str] = mapped_column(Text, default="")
    activities: Mapped[Optional[dict]] = mapped_column(JSON, default=list)
    evidence_expected: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    status: Mapped[str] = mapped_column(String(30), default="pendiente", index=True)
    approved_by: Mapped[Optional[str]] = mapped_column(String(80), nullable=True)
    reviewed_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_now)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=_now, onupdate=_now)


class ActivityPlan(CopilotBase):
    __tablename__ = "copilot_activity_plans"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    institution_id: Mapped[str] = mapped_column(String(120), default="default", index=True)
    iddocente: Mapped[int] = mapped_column(Integer, index=True)
    asignatura: Mapped[str] = mapped_column(String(160), default="")
    grado: Mapped[str] = mapped_column(String(60), default="")
    competencia: Mapped[str] = mapped_column(String(240), default="")
    tema: Mapped[str] = mapped_column(String(240), default="")
    duration_min: Mapped[int] = mapped_column(Integer, default=45)
    instrument: Mapped[str] = mapped_column(String(120), default="prueba escrita")
    description: Mapped[str] = mapped_column(Text, default="")
    rubric: Mapped[Optional[dict]] = mapped_column(JSON, default=list)
    status: Mapped[str] = mapped_column(String(30), default="borrador", index=True)
    approved_by: Mapped[Optional[str]] = mapped_column(String(80), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_now)
    approved_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)


class IdempotencyRecord(CopilotBase):
    __tablename__ = "copilot_idempotency"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    scope: Mapped[str] = mapped_column(String(120))
    idem_key: Mapped[str] = mapped_column(String(240))
    result: Mapped[Optional[dict]] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_now)

    __table_args__ = (
        UniqueConstraint("scope", "idem_key", name="uq_copilot_idempotency"),
    )


class CurriculumEvidence(CopilotBase):
    __tablename__ = "copilot_curriculum_evidence"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    institution_id: Mapped[str] = mapped_column(String(120), default="default", index=True)
    iddocente: Mapped[int] = mapped_column(Integer, index=True)
    topic: Mapped[str] = mapped_column(String(240), index=True)
    competencia: Mapped[str] = mapped_column(String(240), default="")
    stage: Mapped[str] = mapped_column(String(30), default="trabajado")
    evidence: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    confirmed_by: Mapped[Optional[str]] = mapped_column(String(80), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_now)

    __table_args__ = (
        UniqueConstraint(
            "institution_id", "iddocente", "topic", "stage",
            name="uq_copilot_curriculum_stage",
        ),
    )


class ActivityClassification(CopilotBase):
    __tablename__ = "copilot_activity_classification"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    institution_id: Mapped[str] = mapped_column(String(120), default="default", index=True)
    iddocente: Mapped[int] = mapped_column(Integer, index=True)
    idactividad: Mapped[int] = mapped_column(Integer, index=True)
    strategy: Mapped[str] = mapped_column(String(80), default="prueba escrita")
    instrument: Mapped[str] = mapped_column(String(80), default="prueba escrita")
    competencia: Mapped[str] = mapped_column(String(240), default="")
    weight: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    confirmed_by: Mapped[Optional[str]] = mapped_column(String(80), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_now)

    __table_args__ = (
        UniqueConstraint(
            "institution_id", "iddocente", "idactividad",
            name="uq_copilot_activity_class",
        ),
    )


class PendingAction(CopilotBase):
    __tablename__ = "copilot_pending_actions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    institution_id: Mapped[str] = mapped_column(String(120), default="default", index=True)
    iddocente: Mapped[int] = mapped_column(Integer, index=True)
    conversation_id: Mapped[str] = mapped_column(String(240), index=True)
    tool: Mapped[str] = mapped_column(String(80))
    args: Mapped[Optional[dict]] = mapped_column(JSON, default=dict)
    status: Mapped[str] = mapped_column(String(30), default="pending", index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_now)
    executed_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)


class ReportSnapshot(CopilotBase):
    __tablename__ = "copilot_report_snapshots"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    institution_id: Mapped[str] = mapped_column(String(120), default="default", index=True)
    iddocente: Mapped[int] = mapped_column(Integer, index=True)
    period_id: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    report_type: Mapped[str] = mapped_column(String(80), default="gestion")
    payload: Mapped[dict] = mapped_column(JSON)
    created_by: Mapped[Optional[str]] = mapped_column(String(80), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_now)


class NotificationDraft(CopilotBase):
    __tablename__ = "copilot_notification_drafts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    institution_id: Mapped[str] = mapped_column(String(120), default="default", index=True)
    iddocente: Mapped[int] = mapped_column(Integer, index=True)
    channel: Mapped[str] = mapped_column(String(40), default="correo")
    recipients: Mapped[Optional[dict]] = mapped_column(JSON, default=list)
    body: Mapped[str] = mapped_column(Text, default="")
    status: Mapped[str] = mapped_column(String(30), default="borrador", index=True)
    approved_by: Mapped[Optional[str]] = mapped_column(String(80), nullable=True)
    verified_sent: Mapped[bool] = mapped_column(Boolean, default=False)
    evidence: Mapped[Optional[dict]] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_now)


class ReportRadicado(CopilotBase):
    __tablename__ = "copilot_report_radicados"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    institution_id: Mapped[str] = mapped_column(String(120), default="default", index=True)
    report_type: Mapped[str] = mapped_column(String(80), default="secretaria")
    period_label: Mapped[Optional[str]] = mapped_column(String(120), nullable=True)
    filename: Mapped[str] = mapped_column(String(240), default="")
    radicado_number: Mapped[Optional[str]] = mapped_column(String(120), nullable=True)
    evidence: Mapped[Optional[dict]] = mapped_column(JSON, default=dict)
    status: Mapped[str] = mapped_column(String(40), default="preparado")
    created_by: Mapped[Optional[str]] = mapped_column(String(80), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_now)
