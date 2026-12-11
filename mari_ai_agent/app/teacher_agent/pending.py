"""Registros de notas pendientes: UNA sola definición canónica.

Antes «Seguimiento» (``followup``) y los planes/candidatos (``service``)
calculaban lo mismo con SQL distinto. Aquí vive la consulta única para que los
conteos de Mi día, Seguimiento y los PDM coincidan. Una nota vacía es un dato
pendiente, no un cero.
"""
from __future__ import annotations

import logging
from datetime import date, datetime
from typing import Any, Dict, List, Optional

from sqlalchemy import text
from sqlalchemy.orm import Session

from app.teacher_agent import context as ta_ctx

logger = logging.getLogger(__name__)

_NAME_SQL = (
    "TRIM(COALESCE(e.primer_nombre,'') || ' ' || COALESCE(e.segundo_nombre,'') || ' ' || "
    "COALESCE(e.primer_apellido,'') || ' ' || COALESCE(e.segundo_apellido,''))"
)


def _scope(grupo_id: Optional[int], asig_id: Optional[int]) -> tuple[str, Dict[str, Any]]:
    sql, params = "", {}
    if grupo_id is not None:
        sql += " AND ga.idgrados_grupos = :gid"
        params["gid"] = int(grupo_id)
    if asig_id is not None:
        sql += " AND ga.idasignatura = :aid"
        params["aid"] = int(asig_id)
    return sql, params


def pending_rows(
    db: Session,
    *,
    iddocente: int,
    today: date,
    period_id: Optional[int] = None,
    idestumatricula: Optional[int] = None,
    grupo_id: Optional[int] = None,
    asig_id: Optional[int] = None,
    raise_errors: bool = False,
) -> List[Dict[str, Any]]:
    """Actividades vencidas sin nota (o con nota NULL), una fila por estudiante-actividad.

    Con ``raise_errors=True`` un fallo de la consulta se propaga: así el llamador
    distingue «0 pendientes» de «la consulta falló» (nunca un 0 falso).
    """
    scope, sp = _scope(grupo_id, asig_id)
    sql = f"""
        SELECT em.id AS sid, {_NAME_SQL} AS sname, g.nombre AS grado, gg.nombre AS grupo,
               act.id AS idactividad, act.descripcion AS actividad,
               a.nombre AS asignatura, act.fechafin_actividad AS fecha
        FROM acad_gradosasignaturas ga
        JOIN acad_actividades act ON act.idgrados_asignatura = ga.id
        JOIN acad_asignaturas a ON a.id = ga.idasignatura
        JOIN acad_gradosgrupos gg ON gg.id = ga.idgrados_grupos
        JOIN acad_grados g ON g.id = gg.idgrado
        JOIN acad_estumatricula em ON em.idgrados_grupos = ga.idgrados_grupos
                                  AND COALESCE(em.estado,'on') = 'on'
        JOIN estu_estudiantes e ON e.id = em.idestudiante
        JOIN acad_matricula_academica ma ON ma.idestumatricula = em.id
                                        AND ma.idgrados_asignatura = ga.id
                                        AND ma.idperiodo = act.idperiodo
        LEFT JOIN acad_actividades_notas an ON an.idactividad = act.id AND an.idmatricula = ma.id
        WHERE ga.iddocente = :d AND COALESCE(ga.estado,'on') = 'on'
          AND COALESCE(act.estado,'on') = 'on'
          AND act.fechafin_actividad IS NOT NULL AND act.fechafin_actividad <= :today
          AND (an.id IS NULL OR an.nota IS NULL)
          {scope}
    """
    params: Dict[str, Any] = {"d": iddocente, "today": today, **sp}
    if idestumatricula is not None:
        sql += " AND em.id = :sid"
        params["sid"] = int(idestumatricula)
    if period_id is not None:
        sql += " AND act.idperiodo = :pid"
        params["pid"] = int(period_id)
    sql += " ORDER BY em.id, act.fechafin_actividad DESC NULLS LAST, act.id"
    try:
        with db.begin_nested():
            rows = db.execute(text(sql), params).mappings().all()
    except Exception as exc:  # noqa: BLE001
        logger.warning("pending_rows failed: %s", exc)
        if raise_errors:
            raise
        return []
    return [dict(r) for r in rows]


def _as_date(value: Any) -> Optional[date]:
    if isinstance(value, datetime):
        return value.date()
    return value if isinstance(value, date) else None


def by_activity(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Adaptador por actividad de las filas canónicas (estudiante-actividad).

    Misma fuente que Seguimiento y el detalle del estudiante: el conteo por
    actividad es el número de estudiantes con la nota vacía en ESA definición.
    """
    out: Dict[Any, Dict[str, Any]] = {}
    for row in rows:
        key = row.get("idactividad")
        entry = out.get(key)
        if entry is None:
            entry = out[key] = {
                "idactividad": key,
                "descripcion": (row.get("actividad") or "").strip(),
                "grado": row.get("grado"),
                "grupo": row.get("grupo"),
                "asignatura": row.get("asignatura"),
                "fecha": _as_date(row.get("fecha")),
                "pendientes": 0,
                "sids": [],
            }
        entry["pendientes"] += 1
        entry["sids"].append(int(row["sid"]))
    return sorted(
        out.values(),
        key=lambda e: (-e["pendientes"], e["fecha"] or date.max, str(e["idactividad"])),
    )


def count_for_student(rows: List[Dict[str, Any]], sid: int) -> int:
    return sum(1 for r in rows if int(r["sid"]) == int(sid))


def per_student(rows: List[Dict[str, Any]]) -> Dict[int, Dict[str, Any]]:
    """Agrupa las filas por estudiante con su conteo y la primera actividad."""
    out: Dict[int, Dict[str, Any]] = {}
    for row in rows:
        sid = int(row["sid"])
        entry = out.get(sid)
        if entry is None:
            entry = out[sid] = {
                "idestumatricula": sid,
                "nombre": ta_ctx.pretty_name(row["sname"]),
                "curso": f"{row['grado'] or ''} {row['grupo'] or ''}".strip(),
                "pendientes": 0,
                "primera_actividad": None,
            }
        entry["pendientes"] += 1
        actividad = (row.get("actividad") or "").strip() or None
        if actividad and (
            entry["primera_actividad"] is None
            or actividad < entry["primera_actividad"]
        ):
            entry["primera_actividad"] = actividad
    return out


def for_student(rows: List[Dict[str, Any]], *, limit: int = 12) -> List[Dict[str, Any]]:
    """Detalle por estudiante con la forma que consumen seguimiento y planes."""
    out: List[Dict[str, Any]] = []
    for row in rows[: max(0, int(limit))]:
        fecha = row.get("fecha")
        out.append({
            "idactividad": row["idactividad"],
            "actividad": (row.get("actividad") or "").strip() or "Actividad sin descripción",
            "asignatura": row.get("asignatura"),
            "fecha": fecha.isoformat() if hasattr(fecha, "isoformat") else fecha,
            "status": "pendiente",
            "interpretation": "dato_pendiente",
        })
    return out
