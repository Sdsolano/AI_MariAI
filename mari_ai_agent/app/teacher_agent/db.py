"""Infraestructura de BD del agente nuevo (tablas ta_*)."""
from __future__ import annotations

import logging
import threading
from contextlib import contextmanager
from typing import Generator

from sqlalchemy import text
from sqlalchemy.orm import Session

from app.db.connection import db_manager
from app.teacher_agent.models import TeacherAgentBase

logger = logging.getLogger(__name__)

_ready: set[str] = set()
_lock = threading.Lock()


def get_engine(db_url: str):
    if not db_url:
        raise ValueError("db_url es requerido")
    db_manager._get_or_create_engine_for_url(db_url)  # noqa: SLF001
    return db_manager.engines[db_url]


def ensure_schema(db_url: str) -> None:
    if db_url in _ready:
        return
    with _lock:
        if db_url in _ready:
            return
        engine = get_engine(db_url)
        TeacherAgentBase.metadata.create_all(engine)
        _migrate(engine)
        _ready.add(db_url)
        logger.info("Teacher-agent schema ready for %s", db_url.split("@")[-1])


_MIGRATIONS = [
    "ALTER TABLE ta_evidence ADD COLUMN IF NOT EXISTS kind VARCHAR(30) DEFAULT 'trabajada'",
    "ALTER TABLE ta_evidence ADD COLUMN IF NOT EXISTS competency_type VARCHAR(30) DEFAULT 'funcional'",
    "ALTER TABLE ta_evidence ADD COLUMN IF NOT EXISTS criterion_refs JSON DEFAULT '[]'",
    "ALTER TABLE ta_evidence ADD COLUMN IF NOT EXISTS evidence_date DATE",
    "ALTER TABLE ta_evidence ADD COLUMN IF NOT EXISTS cut VARCHAR(40)",
    "ALTER TABLE ta_evidence ADD COLUMN IF NOT EXISTS plan_id INTEGER",
    "ALTER TABLE ta_appointments ADD COLUMN IF NOT EXISTS guardian_authorized BOOLEAN DEFAULT FALSE",
    "ALTER TABLE ta_drafts ADD COLUMN IF NOT EXISTS verification JSON DEFAULT '{}'",
    "ALTER TABLE ta_evidence ADD COLUMN IF NOT EXISTS support_type VARCHAR(40)",
    "ALTER TABLE ta_evidence ADD COLUMN IF NOT EXISTS source_ref VARCHAR(120)",
    "ALTER TABLE ta_evidence ADD COLUMN IF NOT EXISTS reviewed_at TIMESTAMP",
]


def _migrate(engine) -> None:
    """Añade columnas nuevas a tablas ta_* ya creadas (piloto local)."""
    if engine.dialect.name != "postgresql":
        return
    with engine.begin() as conn:
        for statement in _MIGRATIONS:
            conn.execute(text(statement))


@contextmanager
def session(db_url: str) -> Generator[Session, None, None]:
    ensure_schema(db_url)
    with db_manager.get_session_for_url(db_url) as sess:
        yield sess
