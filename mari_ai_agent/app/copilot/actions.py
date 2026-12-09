"""Pending actions: the agent proposes, the human confirms, then it executes.

This is the concrete-approval contract from the functional design: creating a
PDM, an activity, saving a document or changing an alert state requires the
teacher to approve the *specific* preview, not just say "yes" in the abstract.
"""
from __future__ import annotations

import re
from datetime import datetime
from typing import Any, Dict, Optional

from sqlalchemy.orm import Session

from app.copilot.models import (
    CopilotRecommendation,
    InstitutionalTemplate,
    PendingAction,
)

CANCEL_RE = re.compile(
    r"\b(cancela|cancelar|olv[ií]dalo|d[eé]jalo|no,?\s*gracias|por ahora no|"
    r"despu[eé]s|luego)\b",
    re.IGNORECASE,
)


def is_cancellation(message: str) -> bool:
    return bool(message and CANCEL_RE.search(message))


def save_pending(
    db: Session,
    *,
    institution_id: str,
    iddocente: int,
    conversation_id: str,
    tool: str,
    args: Dict[str, Any],
) -> PendingAction:
    db.query(PendingAction).filter(
        PendingAction.institution_id == institution_id,
        PendingAction.iddocente == iddocente,
        PendingAction.conversation_id == conversation_id,
        PendingAction.status == "pending",
    ).update({PendingAction.status: "superseded"})
    row = PendingAction(
        institution_id=institution_id,
        iddocente=iddocente,
        conversation_id=conversation_id,
        tool=tool,
        args=args or {},
        status="pending",
    )
    db.add(row)
    db.flush()
    return row


def get_pending(
    db: Session, *, institution_id: str, iddocente: int, conversation_id: str
) -> Optional[PendingAction]:
    return (
        db.query(PendingAction)
        .filter(
            PendingAction.institution_id == institution_id,
            PendingAction.iddocente == iddocente,
            PendingAction.conversation_id == conversation_id,
            PendingAction.status == "pending",
        )
        .order_by(PendingAction.created_at.desc())
        .first()
    )


def cancel_pending(db: Session, row: PendingAction) -> None:
    row.status = "cancelled"
    db.flush()


def execute_pending(
    db: Session, row: PendingAction, *, actor: str
) -> Dict[str, Any]:
    """Execute a previously previewed action. Only called after confirmation."""
    from app.copilot.differentiation import create_pdm
    from app.copilot.planning import create_activity_plan
    from app.copilot.proactive import recommendation_to_dict, update_status
    from app.copilot.templates import fill_template, store_generated

    tool = row.tool
    args = row.args or {}
    result: Dict[str, Any]
    if tool == "prepare_activity_plan":
        result = create_activity_plan(
            db,
            iddocente=row.iddocente,
            institution_id=row.institution_id,
            asignatura=str(args.get("asignatura", "")),
            grado=str(args.get("grado", "")),
            competencia=str(args.get("competencia", "")),
            tema=str(args.get("tema", "")),
            duration_min=int(args.get("duration_min", 45) or 45),
            instrument=str(args.get("instrument", "prueba escrita")),
            description=str(args.get("description", "")),
            rubric=args.get("rubric") or [],
            approve=True,
            actor=actor,
        )
    elif tool in ("prepare_pdm", "prepare_student_pdm"):
        result = create_pdm(
            db,
            iddocente=row.iddocente,
            institution_id=row.institution_id,
            student_ref=str(args.get("student_ref", "")),
            competencia=str(args.get("competencia", "")),
            objective=str(args.get("objective", "")),
            activities=args.get("activities") or [],
            evidence_expected=args.get("evidence_expected"),
            approve=True,
            actor=actor,
        )
    elif tool == "fill_template_draft":
        tpl = db.get(InstitutionalTemplate, int(args.get("template_id", 0)))
        if tpl is None or tpl.institution_id != row.institution_id:
            result = {"error": "Plantilla no encontrada"}
        else:
            filled = fill_template(
                db, template=tpl, values=args.get("values") or {},
                output_name=args.get("output_name"),
            )
            stored = store_generated(
                db, template_id=tpl.id, institution_id=row.institution_id,
                owner_id=actor, filename=filled["filename"],
                content=filled["content"], fields=args.get("values") or {},
                status="revisado", source_version=f"{tpl.name} v{tpl.version}",
            )
            result = {
                "filename": filled["filename"],
                "stored": stored,
                "warnings": filled["warnings"],
                "fields_applied": filled["fields_applied"],
            }
    elif tool == "update_recommendation_status":
        rec = db.get(CopilotRecommendation, int(args.get("recommendation_id", 0)))
        if rec is None or rec.institution_id != row.institution_id:
            result = {"error": "Recomendación no encontrada"}
        else:
            update_status(
                db, rec=rec, new_status=str(args.get("status", "")),
                actor=actor, note=args.get("note"),
            )
            result = recommendation_to_dict(rec)
    else:
        result = {"error": f"Acción pendiente desconocida: {tool}"}

    row.status = "executed"
    row.executed_at = datetime.utcnow()
    db.flush()
    return result
