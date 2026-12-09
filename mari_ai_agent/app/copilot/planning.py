"""Activity planning drafts (F06) requiring explicit approval to persist."""
from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional

from sqlalchemy.orm import Session

from app.copilot import repo
from app.copilot.models import ActivityPlan

LEVELS = ("Bajo", "Básico", "Alto", "Superior")


def build_rubric(competencia: str, tema: str) -> List[Dict[str, Any]]:
    return [
        {
            "criterio": f"Comprensión de {tema or 'el tema'}",
            "niveles": {
                LEVELS[0]: "No evidencia los aprendizajes mínimos.",
                LEVELS[1]: "Evidencia lo básico con apoyo.",
                LEVELS[2]: "Aplica de forma autónoma.",
                LEVELS[3]: "Explica y transfiere a nuevos contextos.",
            },
        },
        {
            "criterio": f"Uso de la competencia: {competencia or 'por definir'}",
            "niveles": {
                LEVELS[0]: "No la demuestra.",
                LEVELS[1]: "La demuestra parcialmente.",
                LEVELS[2]: "La demuestra con claridad.",
                LEVELS[3]: "La demuestra y justifica sus decisiones.",
            },
        },
    ]


def _draft(
    *,
    asignatura: str,
    grado: str,
    competencia: str,
    tema: str,
    duration_min: int,
    instrument: str,
    description: str,
    rubric: List[Dict[str, Any]],
) -> Dict[str, Any]:
    return {
        "preview": True,
        "persisted": False,
        "asignatura": asignatura,
        "grado": grado,
        "competencia": competencia,
        "tema": tema,
        "duration_min": duration_min,
        "instrument": instrument,
        "description": description,
        "rubric": rubric,
        "evidence": "Procedimiento y explicación del estudiante.",
        "status": "borrador",
        "message": (
            "Borrador editable. La actividad solo se crea tras aprobación "
            "del docente sobre esta vista previa."
        ),
        "date_rule": (
            "La fecha se ajusta a las sesiones disponibles y deja tiempo para "
            "retroalimentar antes del preinforme."
        ),
    }


def create_activity_plan(
    db: Session,
    *,
    iddocente: int,
    institution_id: str,
    asignatura: str,
    grado: str,
    competencia: str,
    tema: str,
    duration_min: int,
    instrument: str,
    description: str,
    rubric: Optional[List[Dict[str, Any]]],
    approve: bool,
    idempotency_key: Optional[str] = None,
    actor: str = "",
) -> Dict[str, Any]:
    rubric = rubric or build_rubric(competencia, tema)
    description = description or (
        f"Resuelve un caso aplicado de {tema or 'el tema'} en {duration_min} minutos. "
        "Explica el procedimiento y justifica la respuesta."
    )
    draft = _draft(
        asignatura=asignatura,
        grado=grado,
        competencia=competencia,
        tema=tema,
        duration_min=duration_min,
        instrument=instrument,
        description=description,
        rubric=rubric,
    )
    if not approve:
        return draft

    cached = repo.idempotent_get(db, f"activity_plan_create:{institution_id}:{iddocente}", idempotency_key)
    if cached and cached.result:
        return {**cached.result, "idempotent_replay": True}

    row = ActivityPlan(
        institution_id=institution_id,
        iddocente=iddocente,
        asignatura=asignatura,
        grado=grado,
        competencia=competencia,
        tema=tema,
        duration_min=duration_min,
        instrument=instrument,
        description=description,
        rubric=rubric,
        status="aprobada",
        approved_by=actor or None,
        approved_at=datetime.utcnow(),
    )
    db.add(row)
    db.flush()
    result = {**draft, "preview": False, "persisted": True, "id": row.id,
              "status": "aprobada",
              "approved_at": row.approved_at.isoformat() if row.approved_at else None}
    repo.idempotent_put(db, f"activity_plan_create:{institution_id}:{iddocente}", idempotency_key, result)
    return result


def list_plans(db: Session, *, iddocente: int, institution_id: str) -> List[Dict[str, Any]]:
    rows = (
        db.query(ActivityPlan)
        .filter(
            ActivityPlan.institution_id == institution_id,
            ActivityPlan.iddocente == iddocente,
        )
        .order_by(ActivityPlan.created_at.desc())
        .all()
    )
    return [
        {
            "id": r.id,
            "asignatura": r.asignatura,
            "grado": r.grado,
            "competencia": r.competencia,
            "tema": r.tema,
            "status": r.status,
            "duration_min": r.duration_min,
            "instrument": r.instrument,
            "created_at": r.created_at.isoformat() if r.created_at else None,
        }
        for r in rows
    ]
