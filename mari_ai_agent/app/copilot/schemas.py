"""Request/response schemas for the copilot endpoints."""
from __future__ import annotations

from datetime import date
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class ActorFields(BaseModel):
    user_id: str = ""
    role: Optional[str] = "docente"
    institution_id: Optional[str] = "default"


# ----------------------------- institutional -----------------------------

class InstitutionalDocumentCreate(ActorFields):
    db_url: str
    doc_type: str
    name: str
    content: str = ""
    version: Optional[int] = None
    meta: Dict[str, Any] = Field(default_factory=dict)
    created_by: Optional[str] = None


class RuleCreate(ActorFields):
    code: str
    name: str
    scope: str = "grades"
    condition: Dict[str, Any]
    exceptions: Dict[str, Any] = Field(default_factory=dict)
    severity: str = "media"
    requires_evidence: bool = True
    version: Optional[int] = None
    source_document_id: Optional[int] = None


class RuleVerifyRequest(ActorFields):
    scope: str = "grades"
    payload: Dict[str, Any] = Field(default_factory=dict)
    include_inactive: bool = False


# ----------------------------- proactive -----------------------------

class AgentStartRequest(ActorFields):
    iddocente: int
    db_url: str
    period_id: Optional[int] = None


class AgentChatRequest(ActorFields):
    iddocente: int
    db_url: str
    message: str
    period_id: Optional[int] = None
    conversation_id: Optional[str] = None
    conversation_history: List[Dict[str, str]] = Field(default_factory=list)
    refresh_recommendations: bool = False


class ProactiveRequest(ActorFields):
    iddocente: int
    db_url: str
    period_id: Optional[int] = None
    corte_label: Optional[str] = None
    now: Optional[date] = None


class RecommendationUpdate(ActorFields):
    status: str
    note: Optional[str] = None


class AnalysisRequest(ActorFields):
    iddocente: int
    db_url: str
    actividad: str
    asignatura: Optional[str] = None
    period_id: Optional[int] = None
    low_threshold: float = 3.0


class PeriodAnalysisRequest(ActorFields):
    iddocente: int
    db_url: str
    period_id: Optional[int] = None
    low_threshold: float = 3.0


class CurriculumRequest(ActorFields):
    iddocente: int
    db_url: str
    period_id: Optional[int] = None


class PdmCreate(ActorFields):
    iddocente: int
    student_ref: str = ""
    competencia: str = ""
    objective: str = ""
    activities: List[Dict[str, Any]] = Field(default_factory=list)
    evidence_expected: Optional[str] = None
    approve: bool = False
    idempotency_key: Optional[str] = None


class PdmUpdate(ActorFields):
    status: str
    approve: bool = False
    note: Optional[str] = None


class ActivityPlanCreate(ActorFields):
    iddocente: int
    asignatura: str = ""
    grado: str = ""
    competencia: str = ""
    tema: str = ""
    duration_min: int = 45
    instrument: str = "prueba escrita"
    description: str = ""
    rubric: List[Dict[str, Any]] = Field(default_factory=list)
    approve: bool = False
    idempotency_key: Optional[str] = None


# ----------------------------- templates -----------------------------

class TemplateFillRequest(ActorFields):
    values: Dict[str, Any] = Field(default_factory=dict)
    output_name: Optional[str] = None
    kind: str = "docx"
    store: bool = True
    status: str = "revisado"


class PeiAlignmentRequest(ActorFields):
    activity_text: str


class CurriculumConfirmRequest(ActorFields):
    iddocente: int
    topic: str
    competencia: str = ""
    stage: str = "trabajado"
    evidence: Optional[str] = None


class CurriculumClassifyRequest(ActorFields):
    iddocente: int
    idactividad: int
    strategy: str
    instrument: str = "prueba escrita"
    competencia: str = ""
    weight: Optional[float] = None


class FeedbackRequest(ActorFields):
    iddocente: int
    db_url: str
    actividad: str
    asignatura: Optional[str] = None
    period_id: Optional[int] = None
    low_threshold: float = 3.0


class GeneratedDocumentSave(ActorFields):
    status: str = "revisado"


# ----------------------------- reporting -----------------------------

class IndicatorsRequest(ActorFields):
    iddocente: Optional[int] = None
    db_url: str
    period_id: Optional[int] = None
    grade: Optional[str] = None
    low_threshold: float = 3.0
    passing_threshold: float = 3.0


class AccessibilityRequest(ActorFields):
    student_ref: str = ""
    supports: List[Any] = Field(default_factory=list)


class ReportPackageRequest(ActorFields):
    db_url: str
    iddocente: Optional[int] = None
    period_id: Optional[int] = None
    period_label: Optional[str] = None
    report_type: str = "secretaria"
    snapshot_id: Optional[int] = None


class RadicadoCreate(ActorFields):
    report_type: str = "secretaria"
    period_label: Optional[str] = None
    radicado_number: str
    filename: str = ""
    evidence: Dict[str, Any] = Field(default_factory=dict)


class NotificationDraftCreate(ActorFields):
    iddocente: int
    channel: str = "correo"
    recipients: List[Dict[str, Any]] = Field(default_factory=list)
    body: str = ""


class NotificationDraftUpdate(ActorFields):
    approve: bool = False
    verified_sent: bool = False
    evidence: Dict[str, Any] = Field(default_factory=dict)
