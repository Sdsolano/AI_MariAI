"""Differentiated support / PDM lifecycle (F04)."""
from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional

from sqlalchemy.orm import Session

from app.copilot import repo
from app.copilot.models import PdmPlan

VALID_PDM_STATUS = {
    "pendiente",
    "en_ejecucion",
    "evidencia_recibida",
    "evaluado",
    "superado",
    "requiere_nueva_intervencion",
}
# Status the agent may set without a human validating a concrete result.
AGENT_ALLOWED_STATUS = {"pendiente", "en_ejecucion", "evidencia_recibida"}


def _preview(
    *,
    student_ref: str,
    competencia: str,
    objective: str,
    activities: List[Dict[str, Any]],
    evidence_expected: Optional[str],
) -> Dict[str, Any]:
    return {
        "preview": True,
        "persisted": False,
        "student_ref": student_ref,
        "competencia": competencia,
        "objective": objective,
        "activities": activities,
        "evidence_expected": evidence_expected,
        "required_fields": [
            "student_ref",
            "competencia",
            "objective",
            "activities",
            "evidence_expected",
            "fecha",
            "responsable",
            "proxima_revision",
        ],
        "status": "borrador",
        "message": (
            "Vista previa editable. El PDM se crea solo tras aprobación del "
            "docente sobre este resultado concreto."
        ),
    }


def create_pdm(
    db: Session,
    *,
    iddocente: int,
    institution_id: str,
    student_ref: str,
    competencia: str,
    objective: str,
    activities: List[Dict[str, Any]],
    evidence_expected: Optional[str],
    approve: bool,
    idempotency_key: Optional[str] = None,
    actor: str = "",
) -> Dict[str, Any]:
    preview = _preview(
        student_ref=student_ref,
        competencia=competencia,
        objective=objective,
        activities=activities,
        evidence_expected=evidence_expected,
    )
    if not approve:
        return preview

    cached = repo.idempotent_get(db, f"pdm_create:{institution_id}:{iddocente}", idempotency_key)
    if cached and cached.result:
        return {**cached.result, "idempotent_replay": True}

    missing = [
        name
        for name, value in {
            "student_ref": student_ref,
            "competencia": competencia,
            "objective": objective,
            "activities": activities,
        }.items()
        if not value
    ]
    if missing:
        raise ValueError(f"Faltan campos obligatorios del PDM: {', '.join(missing)}")

    row = PdmPlan(
        institution_id=institution_id,
        iddocente=iddocente,
        student_ref=student_ref,
        competencia=competencia,
        objective=objective,
        activities=activities,
        evidence_expected=evidence_expected,
        status="pendiente",
        approved_by=actor or None,
    )
    db.add(row)
    db.flush()
    result = {
        "preview": False,
        "persisted": True,
        "id": row.id,
        "status": row.status,
        "student_ref": row.student_ref,
        "competencia": row.competencia,
        "objective": row.objective,
        "activities": row.activities,
        "evidence_expected": row.evidence_expected,
        "approved_by": row.approved_by,
        "created_at": row.created_at.isoformat() if row.created_at else None,
    }
    repo.idempotent_put(db, f"pdm_create:{institution_id}:{iddocente}", idempotency_key, result)
    return result


def list_pdm(
    db: Session, *, iddocente: int, institution_id: str
) -> List[Dict[str, Any]]:
    rows = (
        db.query(PdmPlan)
        .filter(
            PdmPlan.institution_id == institution_id,
            PdmPlan.iddocente == iddocente,
        )
        .order_by(PdmPlan.created_at.desc())
        .all()
    )
    return [
        {
            "id": r.id,
            "student_ref": r.student_ref,
            "competencia": r.competencia,
            "objective": r.objective,
            "status": r.status,
            "evidence_expected": r.evidence_expected,
            "created_at": r.created_at.isoformat() if r.created_at else None,
        }
        for r in rows
    ]


def update_pdm_status(
    db: Session,
    *,
    pdm: PdmPlan,
    status: str,
    approve: bool,
    note: Optional[str],
    actor: str,
) -> Dict[str, Any]:
    status = (status or "").strip().lower()
    if status not in VALID_PDM_STATUS:
        raise ValueError(f"Estado inválido. Usa: {sorted(VALID_PDM_STATUS)}")
    if status == "superado":
        if not approve:
            raise ValueError(
                "La superación requiere registro evaluativo y validación docente (approve=true)."
            )
        if not (note or "").strip():
            raise ValueError("La superación requiere evidencia evaluativa (note).")
        pdm.reviewed_at = datetime.utcnow()
        pdm.approved_by = actor or pdm.approved_by
    pdm.status = status
    db.flush()
    return {
        "id": pdm.id,
        "status": pdm.status,
        "approved_by": pdm.approved_by,
        "reviewed_at": pdm.reviewed_at.isoformat() if pdm.reviewed_at else None,
    }
