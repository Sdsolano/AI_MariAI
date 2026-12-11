"""Esquemas del agente docente nuevo."""
from __future__ import annotations

from datetime import date
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class ActorFields(BaseModel):
    user_id: str = ""
    role: Optional[str] = "docente"
    institution_id: Optional[str] = "default"
    db_url: str = ""


class SessionCreate(ActorFields):
    iddocente: int
    db_url: str
    context: Dict[str, Any] = Field(default_factory=dict)


class DayRequest(ActorFields):
    iddocente: int
    db_url: str
    period_id: Optional[int] = None
    now: Optional[date] = None


class TaskActionRequest(ActorFields):
    action: str
    note: Optional[str] = None
    idempotency_key: Optional[str] = None


class GuidedStartRequest(ActorFields):
    iddocente: int
    db_url: str
    context: Dict[str, Any] = Field(default_factory=dict)
    idempotency_key: Optional[str] = None


class GuidedAnswerRequest(ActorFields):
    step: Optional[int] = None  # paso que el docente está respondiendo (anti doble clic)
    answer: str = ""
    option_id: Optional[str] = None
    note: Optional[str] = None
    context: Optional[Dict[str, Any]] = None
    idempotency_key: Optional[str] = None


class DraftActionRequest(ActorFields):
    action: str
    payload: Dict[str, Any] = Field(default_factory=dict)


class DraftApplyRequest(ActorFields):
    approve: bool = False
    note: Optional[str] = None


class EvidenceCreate(ActorFields):
    iddocente: int
    competence: str
    contribution: str = ""
    criterion: str = ""
    description: str = ""
    source_activity: Optional[str] = None
    file_ref: Optional[str] = None
    observed_result: Optional[str] = None
    access_level: str = "privado"
    task_id: Optional[int] = None
    kind: str = "trabajada"
    competency_type: str = "funcional"
    criterion_refs: List[Dict[str, Any]] = Field(default_factory=list)
    evidence_date: Optional[date] = None
    cut: Optional[str] = None
    plan_id: Optional[int] = None
    idempotency_key: Optional[str] = None


class EvidenceUpdate(ActorFields):
    status: str
    observations: Optional[str] = None
    reviewer: Optional[str] = None
    observed_result: Optional[str] = None
    kind: Optional[str] = None
    competency_type: Optional[str] = None
    criterion_refs: Optional[List[Dict[str, Any]]] = None
    evidence_date: Optional[date] = None
    cut: Optional[str] = None
    plan_id: Optional[int] = None


class AppointmentCreate(ActorFields):
    iddocente: int
    student_ref: str
    guardian: Optional[str] = None
    reason: str = ""
    duration_min: int = 20
    channel: str = "correo"
    guardian_authorized: bool = False
    idempotency_key: Optional[str] = None


class AppointmentConfirm(ActorFields):
    slot: str
    approve: bool = False
    channel: Optional[str] = None
    message: Optional[str] = None


class AppointmentReschedule(ActorFields):
    slot: str
    reason: Optional[str] = None


class AgreementCreate(ActorFields):
    iddocente: int
    appointment_id: Optional[int] = None
    commitments: List[Dict[str, Any]] = Field(default_factory=list)
    responsible: Optional[str] = None
    review_date: Optional[date] = None
    idempotency_key: Optional[str] = None


class AgreementVerify(ActorFields):
    verified: bool = True
    note: Optional[str] = None


class PoaTaskCreate(ActorFields):
    iddocente: int
    title: str
    goal: str = ""
    steps: List[Dict[str, Any]] = Field(default_factory=list)
    responsible: Optional[str] = None
    due_date: Optional[date] = None
    idempotency_key: Optional[str] = None


class PoaActionRequest(ActorFields):
    action: str
    payload: Dict[str, Any] = Field(default_factory=dict)


class DocumentDeliverRequest(ActorFields):
    iddocente: int
    template_id: int
    values: Dict[str, Any] = Field(default_factory=dict)


class DocumentSendRequest(ActorFields):
    approve: bool = False
    verified_received: bool = False
    observations: Optional[str] = None


class PlanCreate(ActorFields):
    iddocente: int
    kind: str = "pdm"
    student_ref: Optional[str] = None
    title: str = ""
    learning: str = ""
    starting_point: str = ""
    goal: str = ""
    activity: str = ""
    support: str = ""
    responsible: Optional[str] = None
    review_date: Optional[date] = None
    expected_evidence: str = ""
    source: Dict[str, Any] = Field(default_factory=dict)
    idempotency_key: Optional[str] = None


class PlanPrepare(ActorFields):
    iddocente: int
    db_url: str
    student_ref: Optional[str] = None
    idestumatricula: Optional[int] = None
    period_id: Optional[int] = None
    focus_activity_id: Optional[int] = None
    evaluation_example: Optional[str] = None
    idempotency_key: Optional[str] = None


class PlanReview(ActorFields):
    action: str
    note: Optional[str] = None
    evidence_id: Optional[int] = None


class PlanShare(ActorFields):
    channel: str = "familia"
    recipient: Optional[str] = None
    approve: bool = False


class AdjustRequest(ActorFields):
    adjustment: str
    idempotency_key: Optional[str] = None


class EvidenceLink(ActorFields):
    iddocente: int
    support_type: str
    competence: Optional[str] = None
    contribution: str = ""
    criterion: str = ""
    description: str = ""
    source_activity: Optional[str] = None
    file_ref: Optional[str] = None
    observed_result: Optional[str] = None
    evidence_id: Optional[int] = None
    draft_id: Optional[int] = None
    competency_type: str = "funcional"
    idempotency_key: Optional[str] = None


class ChatRequest(ActorFields):
    iddocente: int
    db_url: str
    message: str
    view: Optional[str] = None
    conversation_id: Optional[str] = None
    conversation_history: List[Dict[str, str]] = Field(default_factory=list)
    period_id: Optional[int] = None
