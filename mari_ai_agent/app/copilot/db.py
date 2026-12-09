"""Database plumbing for the copilot layer."""
from __future__ import annotations

import logging
import threading
from contextlib import contextmanager
from typing import Generator

from sqlalchemy.orm import Session

from app.copilot.models import CopilotBase
from app.db.connection import db_manager

logger = logging.getLogger(__name__)

_schema_ready: set[str] = set()
_lock = threading.Lock()


def get_engine(db_url: str):
    if not db_url:
        raise ValueError("db_url es requerido")
    db_manager._get_or_create_engine_for_url(db_url)  # noqa: SLF001 (shared pool)
    return db_manager.engines[db_url]


def ensure_schema(db_url: str) -> None:
    """Create the additive copilot tables once per database URL."""
    if db_url in _schema_ready:
        return
    with _lock:
        if db_url in _schema_ready:
            return
        engine = get_engine(db_url)
        CopilotBase.metadata.create_all(engine)
        # Lightweight, idempotent migrations for additive columns.
        with engine.begin() as conn:
            from sqlalchemy import text

            conn.execute(
                text(
                    "ALTER TABLE copilot_notification_drafts "
                    "ADD COLUMN IF NOT EXISTS evidence JSONB"
                )
            )
        _schema_ready.add(db_url)
        logger.info("Copilot schema ready for %s", db_url.split("@")[-1])


@contextmanager
def session(db_url: str) -> Generator[Session, None, None]:
    ensure_schema(db_url)
    with db_manager.get_session_for_url(db_url) as sess:
        yield sess


@contextmanager
def academic_session(db_url: str) -> Generator[Session, None, None]:
    """Read-only oriented session over the academic schema."""
    with db_manager.get_session_for_url(db_url) as sess:
        yield sess
