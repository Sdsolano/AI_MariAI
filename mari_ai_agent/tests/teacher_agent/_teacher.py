"""Selección dinámica del docente de prueba.

Orden: ``TEST_TEACHER_ID`` (env) -> 37 si tiene cargas en la BD de pruebas
-> el docente con más cargas académicas activas. Si la BD no responde se
devuelve 37 (las pruebas se saltan por su cuenta).
"""
from __future__ import annotations

import os

_DEFAULT = 37


def resolve_teacher_id() -> int:
    forced = os.environ.get("TEST_TEACHER_ID", "").strip()
    if forced.isdigit():
        return int(forced)
    url = os.environ.get(
        "TEST_DATABASE_URL", "postgresql://postgres@127.0.0.1:5432/aca_2"
    )
    try:
        from sqlalchemy import create_engine, text

        engine = create_engine(url, pool_pre_ping=True)
        try:
            with engine.connect() as conn:
                rows = conn.execute(text(
                    "SELECT iddocente, COUNT(*) AS n FROM acad_gradosasignaturas "
                    "WHERE iddocente IS NOT NULL AND COALESCE(estado,'on')='on' "
                    "GROUP BY iddocente ORDER BY n DESC, iddocente"
                )).all()
        finally:
            engine.dispose()
    except Exception:  # noqa: BLE001
        return _DEFAULT
    if not rows:
        return _DEFAULT
    loads = {int(r[0]): int(r[1]) for r in rows}
    if _DEFAULT in loads:
        return _DEFAULT
    return int(rows[0][0])


TEACHER = resolve_teacher_id()
USER = str(TEACHER)
