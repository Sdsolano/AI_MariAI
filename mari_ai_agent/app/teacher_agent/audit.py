"""Bitácora simple de operaciones del agente docente."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from sqlalchemy.orm import Session

from app.teacher_agent.models import TaEvent


def log_event(
    db: Session,
    *,
    institution_id: str,
    iddocente: Optional[int],
    actor: Optional[str],
    role: Optional[str],
    action: str,
    entity_type: str,
    entity_id: Any = None,
    payload: Optional[Dict[str, Any]] = None,
    result: Optional[Dict[str, Any]] = None,
) -> TaEvent:
    row = TaEvent(
        institution_id=institution_id,
        iddocente=iddocente,
        actor=actor,
        role=role,
        action=action,
        entity_type=entity_type,
        entity_id=str(entity_id) if entity_id is not None else None,
        payload=payload or {},
        result=result or {},
    )
    db.add(row)
    db.flush()
    return row


def list_events(
    db: Session, *, institution_id: str, iddocente: Optional[int] = None,
    limit: int = 100,
) -> List[Dict[str, Any]]:
    q = db.query(TaEvent).filter(TaEvent.institution_id == institution_id)
    if iddocente is not None:
        q = q.filter(TaEvent.iddocente == iddocente)
    rows = q.order_by(TaEvent.id.desc()).limit(max(1, min(limit, 500))).all()
    return [
        {
            "id": r.id,
            "action": r.action,
            "entity": {"type": r.entity_type, "id": r.entity_id},
            "actor": r.actor,
            "role": r.role,
            "payload": r.payload,
            "result": r.result,
            "created_at": r.created_at.isoformat() if r.created_at else None,
        }
        for r in rows
    ]
