"""Contexto compartido de las pantallas del agente docente.

Perfil del docente, selectores reales (año lectivo, jornada, curso, asignatura,
periodo), estado de los documentos institucionales y utilidades de hora local
(es-CO, UTC-5 sin horario de verano). Todo sale de la BD; lo que no exista se
devuelve como ``sin_informacion`` en lugar de inventarse.
"""
from __future__ import annotations

import logging
import unicodedata
from datetime import date, datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

from sqlalchemy import text
from sqlalchemy.orm import Session

from app.copilot import repo as copilot_repo

logger = logging.getLogger(__name__)

CO_TZ = timezone(timedelta(hours=-5))
WEEKDAYS_ES = ["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"]
MONTHS_ES = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio",
             "agosto", "septiembre", "octubre", "noviembre", "diciembre"]


def fold(value: Any) -> str:
    """Minúsculas, sin tildes y con espacios colapsados (para comparar texto)."""
    raw = unicodedata.normalize("NFKD", str(value or "")).lower()
    plain = "".join(c for c in raw if not unicodedata.combining(c))
    return " ".join(plain.split())


def local_today() -> date:
    """Fecha de hoy en hora de Colombia (UTC-5), no en UTC.

    ``datetime.utcnow().date()`` adelanta el día después de las 19:00 CO y
    desalinea «hoy» con la agenda, el cierre de periodo y los pendientes.
    """
    return datetime.now(CO_TZ).date()


def pretty_name(value: Any) -> str:
    """«CARLOS ANDRES AVILA» -> «Carlos Andres Avila» (solo si viene en mayúsculas)."""
    raw = " ".join(str(value or "").split())
    return raw.title() if raw and raw == raw.upper() else raw


def utc_iso(dt: Optional[datetime]) -> Optional[str]:
    """Fecha guardada en UTC (naive) -> ISO con zona explícita."""
    if dt is None:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.isoformat()


def local_time_label(dt: Optional[datetime]) -> Optional[str]:
    """«10:24 a. m.» en hora de Colombia."""
    if dt is None:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    local = dt.astimezone(CO_TZ)
    hour12 = local.hour % 12 or 12
    suffix = "a. m." if local.hour < 12 else "p. m."
    return f"{hour12}:{local.minute:02d} {suffix}"


def clock_label(hhmm: str) -> str:
    """«07:00» -> «7:00 a. m.»."""
    try:
        h, m = [int(x) for x in str(hhmm).strip().split(":")[:2]]
    except (ValueError, TypeError):
        return str(hhmm)
    hour12 = h % 12 or 12
    return f"{hour12}:{m:02d} {'a. m.' if h < 12 else 'p. m.'}"


def date_label(d: date) -> str:
    return f"{WEEKDAYS_ES[d.weekday()]}, {d.day} de {MONTHS_ES[d.month - 1]} de {d.year}"


def _name(*parts: Any) -> str:
    return " ".join(" ".join(str(p or "") for p in parts).split())


def teacher_profile(db: Session, iddocente: int) -> Dict[str, Any]:
    try:
        row = db.execute(
            text(
                "SELECT primer_nombre, segundo_nombre, primer_apellido, segundo_apellido "
                "FROM doce_docentes WHERE id = :d"
            ),
            {"d": iddocente},
        ).mappings().first()
    except Exception as exc:  # noqa: BLE001
        logger.warning("teacher_profile failed: %s", exc)
        row = None
    if not row:
        return {
            "id": iddocente, "estado": "sin_informacion",
            "primer_nombre": None, "nombre_completo": None,
            "saludo": "Hola, aquí tienes un resumen de tu día y tus prioridades.",
        }
    first = (row["primer_nombre"] or "").strip()
    full = _name(row["primer_nombre"], row["segundo_nombre"],
                 row["primer_apellido"], row["segundo_apellido"])
    return {
        "id": iddocente, "estado": "con_datos",
        "primer_nombre": first or None,
        "nombre_completo": full or None,
        "saludo": (
            f"Hola, {first}. Aquí tienes un resumen de tu día y tus prioridades."
            if first else "Hola. Aquí tienes un resumen de tu día y tus prioridades."
        ),
    }


def teacher_loads(db: Session, iddocente: int) -> List[Dict[str, Any]]:
    """Cargas activas con año lectivo y jornada reales."""
    try:
        rows = db.execute(
            text(
                """
                SELECT ga.id AS id_grado_asignatura, ga.idasignatura,
                       a.nombre AS asignatura,
                       ga.idgrados_grupos AS id_grado_grupo,
                       g.nombre AS grado, gg.nombre AS grupo,
                       gg.idanio_lectivo AS anio_id, al.nombre AS anio,
                       al.idjornada AS jornada_id, j.nombre AS jornada
                FROM acad_gradosasignaturas ga
                JOIN acad_asignaturas a ON a.id = ga.idasignatura
                JOIN acad_gradosgrupos gg ON gg.id = ga.idgrados_grupos
                JOIN acad_grados g ON g.id = gg.idgrado
                LEFT JOIN acad_aniolectivo al ON al.id = gg.idanio_lectivo
                LEFT JOIN acad_jornada j ON j.id = al.idjornada
                WHERE ga.iddocente = :d AND COALESCE(ga.estado, 'on') = 'on'
                ORDER BY g.nombre, gg.nombre, a.nombre
                """
            ),
            {"d": iddocente},
        ).mappings().all()
    except Exception as exc:  # noqa: BLE001
        logger.warning("teacher_loads failed: %s", exc)
        return []
    return [dict(r) for r in rows]


def build_selectors(
    db: Session, *, iddocente: int, today: date, selected_period_id: Optional[int],
    loads: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Opciones reales para año lectivo, jornada, curso, asignatura y periodo."""
    loads = loads if loads is not None else teacher_loads(db, iddocente)
    if not loads:
        return {
            "estado": "sin_informacion",
            "mensaje": "No hay cargas académicas activas para este docente.",
            "anios_lectivos": [], "jornadas": [], "cursos": [],
            "asignaturas": [], "periodos": [], "seleccion": {},
        }
    anios: Dict[int, Dict[str, Any]] = {}
    jornadas: Dict[Any, Dict[str, Any]] = {}
    cursos: Dict[int, Dict[str, Any]] = {}
    asignaturas: List[Dict[str, Any]] = []
    seen_subject = set()
    for r in loads:
        if r["anio_id"] is not None:
            anios.setdefault(int(r["anio_id"]), {
                "id": int(r["anio_id"]), "nombre": r["anio"],
                "jornada_id": r["jornada_id"], "jornada": r["jornada"],
            })
        if r["jornada_id"] is not None:
            jornadas.setdefault(int(r["jornada_id"]), {
                "id": int(r["jornada_id"]), "nombre": r["jornada"],
            })
        gid = int(r["id_grado_grupo"])
        curso_label = f"{r['grado']} {r['grupo']}".strip()
        cursos.setdefault(gid, {
            "id_grado_grupo": gid, "label": curso_label,
            "grado": r["grado"], "grupo": r["grupo"],
            "anio_lectivo_id": r["anio_id"], "jornada": r["jornada"],
        })
        key = (int(r["id_grado_asignatura"]))
        if key in seen_subject:
            continue
        seen_subject.add(key)
        asignaturas.append({
            "id_grado_asignatura": int(r["id_grado_asignatura"]),
            "idasignatura": r["idasignatura"], "nombre": r["asignatura"],
            "id_grado_grupo": gid, "curso": curso_label,
            "label": f"{r['asignatura']} · {curso_label}",
        })
    periodos: List[Dict[str, Any]] = []
    try:
        rows = db.execute(
            text(
                "SELECT id, nombre, fecha_inicio, fecha_fin, definitivo, idanio_lectivo "
                "FROM acad_periodos WHERE COALESCE(estado,'on')='on' "
                "AND idanio_lectivo = ANY(:anios) ORDER BY idanio_lectivo, fecha_inicio, id"
            ),
            {"anios": list(anios) or [-1]},
        ).mappings().all()
        for p in rows:
            fi, ff = p["fecha_inicio"], p["fecha_fin"]
            periodos.append({
                "id": int(p["id"]), "nombre": p["nombre"],
                "fecha_inicio": fi.isoformat() if fi else None,
                "fecha_fin": ff.isoformat() if ff else None,
                "definitivo": bool(p["definitivo"]),
                "anio_lectivo_id": p["idanio_lectivo"],
                "actual": bool(fi and ff and fi <= today <= ff and not p["definitivo"]),
                "seleccionado": selected_period_id is not None and int(p["id"]) == int(selected_period_id),
            })
    except Exception as exc:  # noqa: BLE001
        logger.warning("build_selectors periods failed: %s", exc)
    sel_period = next((p for p in periodos if p["seleccionado"]), None)
    sel_anio = (sel_period or {}).get("anio_lectivo_id") or (next(iter(anios), None))
    anio_obj = anios.get(sel_anio) if sel_anio is not None else None
    return {
        "estado": "con_datos",
        "anios_lectivos": list(anios.values()),
        "jornadas": list(jornadas.values()),
        "cursos": list(cursos.values()),
        "asignaturas": asignaturas,
        "periodos": periodos,
        "seleccion": {
            "anio_lectivo_id": sel_anio,
            "anio_lectivo": (anio_obj or {}).get("nombre"),
            "jornada": (anio_obj or {}).get("jornada"),
            "periodo_id": sel_period["id"] if sel_period else selected_period_id,
            "periodo": (sel_period or {}).get("nombre"),
        },
    }


# --------------------------- documentos institucionales ---------------------------

DOC_ALIASES = {
    "malla": {"malla", "malla curricular"},
    "plan_area": {"plan_area", "plan de area", "plan area", "plan de áreas"},
    "sie": {"sie", "siee", "sistema institucional de evaluacion"},
    "pei": {"pei", "proyecto educativo institucional"},
    "poa": {"poa", "plan operativo", "plan operativo anual"},
    "calendario": {"calendario", "cronograma", "cortes"},
    "manual_convivencia": {"manual_convivencia", "manual de convivencia", "manual"},
    "protocolo_evaluacion": {
        "protocolo", "protocolo_evaluacion", "protocolo de evaluacion",
        "protocolo_evaluacion_docente", "evaluacion_docente",
    },
}
DOC_LABELS = {
    "malla": "Malla curricular", "plan_area": "Plan de área", "sie": "SIE",
    "pei": "PEI", "poa": "POA", "calendario": "Calendario",
    "manual_convivencia": "Manual de convivencia",
    "protocolo_evaluacion": "Protocolo de evaluación docente",
}


def document_status(
    db: Session, institution_id: str, kinds: List[str],
) -> List[Dict[str, Any]]:
    """Disponibilidad y vigencia reales de documentos institucionales."""
    docs = copilot_repo.list_active_docs(db, institution_id)
    out: List[Dict[str, Any]] = []
    for kind in kinds:
        aliases = {fold(a) for a in DOC_ALIASES.get(kind, {kind})}
        hit = next((d for d in docs if fold(d.doc_type) in aliases), None)
        label = DOC_LABELS.get(kind, kind)
        if hit is None:
            out.append({
                "id": kind, "label": label, "available": False,
                "status": "pendiente", "name": None, "version": None,
                "approved_at": None, "validity": None,
                "note": (
                    "Pendiente de contrastar con la malla institucional."
                    if kind == "malla"
                    else f"{label} no está cargado: pídelo al responsable institucional."
                ),
            })
            continue
        meta = hit.meta or {}
        validity = meta.get("vigencia") or meta.get("validity") or meta.get("vigente")
        approved = meta.get("approved_at") or meta.get("fecha_aprobacion")
        expired = validity is False or fold(validity) in {"vencido", "vencida", "no vigente"}
        status = "vencido" if expired else ("vigente" if (validity or approved) else "cargado")
        out.append({
            "id": kind, "label": label, "available": True, "status": status,
            "doc_id": hit.id, "name": hit.name, "version": hit.version,
            "meta": meta,
            "approved_at": str(approved) if approved else None,
            "validity": validity if isinstance(validity, (str, bool)) else None,
            "note": (
                None if status in {"vigente"}
                else "Cargado sin vigencia declarada: confirma con el responsable institucional."
                if status == "cargado" else "Documento vencido: pide la versión vigente."
            ),
        })
    return out
