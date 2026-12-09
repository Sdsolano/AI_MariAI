"""Shared pytest fixtures for the MariAI agent test suite.

The suite runs against a real PostgreSQL instance because the copilot reads the
legacy academic schema and performs real SQL. If no database is reachable on
``TEST_DATABASE_URL`` (default: local ``aca_2``), the fixture starts an embedded
PostgreSQL cluster from the ``pgserver`` binaries bundled in the venv and
restores the repository dump once.
"""
from __future__ import annotations

import os
import subprocess
import sys
import uuid
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = ROOT.parent.parent
DB_URL = os.environ.get(
    "TEST_DATABASE_URL", "postgresql://postgres@127.0.0.1:5432/aca_2"
)


def _load_env() -> None:
    env_path = ROOT / ".env"
    if not env_path.exists():
        return
    try:
        from dotenv import dotenv_values

        for key, value in dotenv_values(env_path).items():
            if value is not None and key not in os.environ:
                os.environ[key] = value
    except Exception:
        pass
    os.environ.setdefault("API_KEY", os.environ.get("OPENAI_API_KEY", ""))


_load_env()


def _can_connect(url: str) -> bool:
    try:
        from sqlalchemy import create_engine, text

        engine = create_engine(url, pool_pre_ping=True)
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        engine.dispose()
        return True
    except Exception:
        return False


def _pg_bin_dir() -> Path:
    import pgserver

    return Path(pgserver.__file__).parent / "pginstall" / "bin"


def _start_embedded_postgres() -> None:
    bin_dir = _pg_bin_dir()
    pgdata = Path("/tmp/opencode/pytest_pgdata")
    sock = Path("/tmp/opencode/pytest_pgsock")
    sock.mkdir(parents=True, exist_ok=True)
    initdb = bin_dir / "initdb"
    pg_ctl = bin_dir / "pg_ctl"
    if not (pgdata / "PG_VERSION").exists():
        subprocess.run(
            [str(initdb), "-D", str(pgdata), "-U", "postgres", "--auth=trust",
             "--encoding=utf8"],
            check=True, capture_output=True,
        )
    subprocess.run(
        [str(pg_ctl), "-D", str(pgdata), "-o",
         f"-h 127.0.0.1 -p 5432 -k {sock}", "-l", "/tmp/opencode/pytest_pg.log",
         "start"],
        check=False, capture_output=True,
    )
    if not _can_connect("postgresql://postgres@127.0.0.1:5432/postgres"):
        raise RuntimeError("No se pudo iniciar PostgreSQL embebido para las pruebas.")


def _database_has_academic_tables() -> bool:
    from sqlalchemy import create_engine, text

    engine = create_engine(DB_URL)
    try:
        with engine.connect() as conn:
            row = conn.execute(
                text("SELECT to_regclass('public.acad_actividades')")
            ).first()
            return bool(row and row[0])
    finally:
        engine.dispose()


def _restore_dump_if_needed() -> None:
    if _database_has_academic_tables():
        return
    dump = REPO_ROOT / "aca_2.backup"
    if not dump.exists():
        return
    bin_dir = _pg_bin_dir()
    subprocess.run(
        [str(bin_dir / "createdb"), "-h", "127.0.0.1", "-p", "5432",
         "-U", "postgres", "aca_2"],
        check=False, capture_output=True,
    )
    subprocess.run(
        [str(bin_dir / "pg_restore"), "-h", "127.0.0.1", "-p", "5432",
         "-U", "postgres", "-d", "aca_2", "--no-owner", "--no-privileges",
         str(dump)],
        check=False, capture_output=True,
    )


@pytest.fixture(scope="session", autouse=True)
def database():
    if not _can_connect(DB_URL):
        _start_embedded_postgres()
    _restore_dump_if_needed()
    if not _can_connect(DB_URL):
        pytest.skip(f"PostgreSQL no disponible en {DB_URL}")
    from app.copilot.db import ensure_schema

    ensure_schema(DB_URL)
    yield DB_URL


@pytest.fixture(scope="session")
def db_url(database):
    return database


@pytest.fixture(scope="session")
def client(database):
    from fastapi.testclient import TestClient

    from app.main import app

    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture()
def institution():
    """Unique tenant id per test so parallel/repeated runs stay isolated."""
    inst = f"pytest_{uuid.uuid4().hex[:10]}"
    yield inst
    _cleanup_institution(inst)


def _cleanup_institution(inst: str) -> None:
    from sqlalchemy import text

    from app.copilot.db import get_engine
    from app.teacher_agent.db import ensure_schema

    ensure_schema(DB_URL)
    engine = get_engine(DB_URL)
    tables = [
        "copilot_recommendation_events",
        "copilot_recommendations",
        "copilot_curriculum_evidence",
        "copilot_activity_classification",
        "copilot_pdm",
        "copilot_activity_plans",
        "copilot_templates",
        "copilot_generated_documents",
        "copilot_sie_rules",
        "copilot_institutional_documents",
        "copilot_notification_drafts",
        "copilot_report_radicados",
        "copilot_report_snapshots",
        "copilot_pending_actions",
        "ta_drafts",
        "ta_evidence",
        "ta_appointments",
        "ta_agreements",
        "ta_poa_tasks",
        "ta_document_deliveries",
        "ta_plans",
        "ta_events",
        "ta_tasks",
        "ta_sessions",
    ]
    with engine.begin() as conn:
        # recommendation events have no institution column; delete by linked ids.
        conn.execute(
            text(
                "DELETE FROM copilot_recommendation_events WHERE recommendation_id IN "
                "(SELECT id FROM copilot_recommendations WHERE institution_id = :inst)"
            ),
            {"inst": inst},
        )
        for table in tables:
            if table == "copilot_recommendation_events":
                continue
            conn.execute(
                text(f"DELETE FROM {table} WHERE institution_id = :inst"),
                {"inst": inst},
            )
        conn.execute(
            text("DELETE FROM copilot_idempotency WHERE scope LIKE :like"),
            {"like": f"%{inst}%"},
        )
        conn.execute(
            text(
                "DELETE FROM ta_messages WHERE session_id IN "
                "(SELECT id FROM ta_sessions WHERE institution_id = :inst)"
            ),
            {"inst": inst},
        )
        conn.execute(text("DELETE FROM ta_idempotency"))
