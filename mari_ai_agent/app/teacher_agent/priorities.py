"""Prioridades de «Mi día» generadas desde datos reales del docente.

Cada candidato nace de un registro verificable (notas, planilla, POA, citas,
evidencias, calendario del periodo) y conserva su origen para responder
«¿Por qué aparece?». No se inventan cifras: si el dato de origen no existe, la
prioridad simplemente no se genera.

Orden (diseño funcional §1): vencimiento, impacto pedagógico y compromiso
institucional.
"""
from __future__ import annotations

import logging
from datetime import date
from typing import Any, Dict, List, Optional

from sqlalchemy import text
from sqlalchemy.orm import Session

from app.teacher_agent import context as ta_ctx

logger = logging.getLogger(__name__)

# Más alto = se muestra antes cuando el vencimiento empata.
IMPACT_RANK = {"pedagogico": 3, "institucional": 2, "administrativo": 1}

# Destino sugerido para «Hacer ahora» (el FE decide cómo navegar).
NEXT_BY_TYPE: Dict[str, Dict[str, str]] = {
    "riesgo_academico": {"screen": "seguimiento", "flow": "support_plan",
                         "prompt": "¿Qué estudiantes necesitan apoyo?"},
    "registros_pendientes": {"screen": "seguimiento", "flow": "review_records",
                             "prompt": "Muéstrame los registros de notas por completar"},
    "notas_bajas": {"screen": "seguimiento", "flow": "review_low_notes",
                    "prompt": "¿En qué actividades hay más notas bajas?"},
    "poa": {"screen": "poa", "flow": "poa", "prompt": "Muéstrame mis compromisos del POA"},
    "citas_por_confirmar": {"screen": "agenda", "flow": "appointments",
                            "prompt": "Muéstrame las citas por confirmar"},
    "evidencias_por_revisar": {"screen": "evidencias", "flow": "evidence_review",
                               "prompt": "Muéstrame mis evidencias por revisar"},
    "cierre_periodo": {"screen": "seguimiento", "flow": "review_records",
                       "prompt": "¿Qué me falta antes del cierre del periodo?"},
}
DEFAULT_NEXT = {"screen": "preparar", "flow": "prepare_class",
                "prompt": "Ayúdame a preparar mi clase"}

NATIVE_KINDS = (
    "riesgo_academico", "registros_pendientes", "notas_bajas",
    "cierre_periodo", "citas_por_confirmar", "evidencias_por_revisar",
)
# Tipos de recomendación del copilot que ahora se calculan de forma nativa.
SUPERSEDED_ALERT_KINDS = {
    "estudiantes_bajo_umbral", "registros_pendientes", "notas_bajas_individuales",
}


def next_target(task_type: str) -> Dict[str, str]:
    return dict(NEXT_BY_TYPE.get(task_type) or DEFAULT_NEXT)


def period_row(db: Session, period_id: Optional[int]) -> Optional[Dict[str, Any]]:
    if period_id is None:
        return None
    try:
        row = db.execute(
            text(
                "SELECT id, nombre, fecha_inicio, fecha_fin, definitivo, idanio_lectivo "
                "FROM acad_periodos WHERE id = :pid"
            ),
            {"pid": int(period_id)},
        ).mappings().first()
        return dict(row) if row else None
    except Exception as exc:  # noqa: BLE001
        logger.warning("period_row failed: %s", exc)
        return None


def low_notes_by_activity(
    db: Session, iddocente: int, period_id: Optional[int], threshold: float,
    limit: int = 200, raise_errors: bool = False,
) -> List[Dict[str, Any]]:
    """Actividades con notas por debajo del umbral (solo cursos del docente)."""
    sql = """
        SELECT act.id AS idactividad,
               act.descripcion AS actividad,
               g.nombre AS grado, gg.nombre AS grupo, a.nombre AS asignatura,
               COUNT(an.nota) AS validas,
               COUNT(*) FILTER (WHERE an.nota < :thr) AS bajas
        FROM acad_actividades act
        JOIN acad_gradosasignaturas ga ON ga.id = act.idgrados_asignatura
        JOIN acad_asignaturas a ON a.id = ga.idasignatura
        JOIN acad_gradosgrupos gg ON gg.id = ga.idgrados_grupos
        JOIN acad_grados g ON g.id = gg.idgrado
        JOIN acad_actividades_notas an ON an.idactividad = act.id
        WHERE ga.iddocente = :iddocente
          AND COALESCE(ga.estado, 'on') = 'on'
          AND COALESCE(act.estado, 'on') = 'on'
          AND an.nota IS NOT NULL
    """
    params: Dict[str, Any] = {"iddocente": iddocente, "thr": threshold, "lim": limit}
    if period_id is not None:
        sql += " AND act.idperiodo = :pid"
        params["pid"] = int(period_id)
    sql += """
        GROUP BY act.id, act.descripcion, g.nombre, gg.nombre, a.nombre
        HAVING COUNT(*) FILTER (WHERE an.nota < :thr) > 0
        ORDER BY bajas DESC, act.id
        LIMIT :lim
    """
    try:
        with db.begin_nested():
            rows = db.execute(text(sql), params).mappings().all()
    except Exception as exc:  # noqa: BLE001
        logger.warning("low_notes_by_activity failed: %s", exc)
        if raise_errors:
            raise
        return []
    return [
        {
            "idactividad": r["idactividad"],
            "actividad": (r["actividad"] or "").strip() or "Actividad sin descripción",
            "curso": f"{r['grado']} {r['grupo']}".strip(),
            "asignatura": r["asignatura"],
            "notas_bajas": int(r["bajas"]),
            "notas_registradas": int(r["validas"]),
        }
        for r in rows
    ]


def _num(value: float) -> str:
    """3.0 -> «3,0» (es-CO)."""
    return f"{float(value):.1f}".replace(".", ",")


def _plural(n: int, one: str, many: str) -> str:
    return one if n == 1 else many


MAX_IDS = 500


def _ids(values) -> List[str]:
    """Identidades estables (ordenadas, acotadas) para detectar si «empeora»."""
    uniq = sorted({str(v) for v in values if v is not None})
    return uniq[:MAX_IDS]


def _cand(
    *, kind: str, title: str, reason: str, priority: int, impact: str,
    source_type: str, source_ref: str, evidence: Dict[str, Any],
    due: Optional[date] = None, dedup_key: str, steps: Optional[list] = None,
    due_kind: Optional[str] = None,
) -> Dict[str, Any]:
    # ``due_kind`` aclara qué significa ``due_date``: «period_end» = corte del
    # periodo (no un vencimiento propio de la tarea); «oldest_pending» = fecha
    # de la actividad pendiente más antigua; «commitment» = compromiso con fecha.
    if due_kind:
        evidence = {**evidence, "due_kind": due_kind}
    return {
        "task_type": kind, "title": title[:240], "reason": reason,
        "priority": priority, "impact": impact, "due_date": due,
        "source_type": source_type, "source_ref": source_ref[:240],
        "evidence": evidence, "steps": steps or [], "dedup_key": dedup_key,
    }


def compute_native_candidates(
    *,
    today: date,
    period: Optional[Dict[str, Any]],
    threshold: float,
    threshold_source: str,
    at_risk: List[Dict[str, Any]],
    pending_rows: List[Dict[str, Any]],
    low_activities: List[Dict[str, Any]],
    appointments_pending: List[Dict[str, Any]],
    evidence_pending: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Candidatos nativos a partir de datos ya consultados (sin tocar la BD)."""
    out: List[Dict[str, Any]] = []
    pid = int(period["id"]) if period else None
    pname = (period or {}).get("nombre") or "el periodo"
    pend = (period or {}).get("fecha_fin")
    key_p = pid if pid is not None else "all"
    period_due = pend if isinstance(pend, date) else None

    # 1. Riesgo académico (promedio bajo el umbral del SIE vigente).
    if at_risk:
        n = len(at_risk)
        out.append(_cand(
            kind="riesgo_academico",
            title=f"{n} {_plural(n, 'estudiante', 'estudiantes')} con promedio por debajo de {_num(threshold)}",
            reason=(
                f"En {pname}, {n} {_plural(n, 'estudiante tiene', 'estudiantes tienen')} un "
                f"promedio inferior a {_num(threshold)} ({threshold_source}). Conviene preparar un "
                "apoyo y revisar su avance antes del cierre. No es una decisión de promoción."
            ),
            priority=85, impact="pedagogico", source_type="desempeno",
            source_ref=f"Notas de {pname} · umbral {_num(threshold)}",
            evidence={
                "metric": n, "period_id": pid, "period": pname, "umbral": threshold,
                "umbral_fuente": threshold_source,
                "ids": _ids(s.get("idmatricula") for s in at_risk),
                "items": [
                    {"estudiante": ta_ctx.pretty_name(s.get("nombre")),
                     "curso": f"{s.get('grado') or ''} {s.get('grupo') or ''}".strip(),
                     "promedio": round(float(s["promedio"]), 2) if s.get("promedio") is not None else None}
                    for s in at_risk[:8]
                ],
            },
            due=period_due, due_kind="period_end",
            dedup_key=f"native:riesgo_academico:{key_p}",
            steps=["Revisar los estudiantes", "Preparar plan de apoyo", "Fijar fecha de revisión"],
        ))

    # 2. Registros de notas por completar.
    pend_total = sum(int(r.get("pendientes") or 0) for r in pending_rows)
    if pend_total > 0:
        k = len(pending_rows)
        top = sorted(pending_rows, key=lambda r: int(r.get("pendientes") or 0), reverse=True)[:6]
        oldest = min(
            (r["fecha"] for r in pending_rows if isinstance(r.get("fecha"), date)),
            default=None,
        )
        all_sids = [sid for r in pending_rows for sid in (r.get("sids") or [])]
        out.append(_cand(
            kind="registros_pendientes",
            title=f"{pend_total} {_plural(pend_total, 'registro', 'registros')} de notas por completar",
            reason=(
                f"{k} {_plural(k, 'actividad', 'actividades')} ya cumplió su fecha y tiene "
                "estudiantes sin nota. Una nota vacía es un dato pendiente, no un cero: "
                "revisa la planilla antes de concluir."
            ),
            priority=80, impact="pedagogico", source_type="planilla",
            source_ref="Planilla de notas · actividades con fecha cumplida",
            evidence={
                "metric": pend_total, "period_id": pid, "period": pname,
                "actividades": k, "ids": _ids(all_sids),
                "items": [
                    {"actividad": (r.get("descripcion") or "").strip(),
                     "curso": f"{r.get('grado') or ''} {r.get('grupo') or ''}".strip(),
                     "asignatura": r.get("asignatura"),
                     "pendientes": int(r.get("pendientes") or 0),
                     **({"esperados": int(r["esperados"])}
                        if r.get("esperados") is not None else {})}
                    for r in top
                ],
            },
            due=oldest or period_due,
            due_kind="oldest_pending" if oldest else "period_end",
            dedup_key=f"native:registros_pendientes:{key_p}",
            steps=["Abrir la planilla", "Registrar o corregir las notas vacías"],
        ))

    # 3. Notas bajas concentradas por actividad.
    low_total = sum(a["notas_bajas"] for a in low_activities)
    if low_total > 0:
        k = len(low_activities)
        top = low_activities[:6]
        first = top[0]
        out.append(_cand(
            kind="notas_bajas",
            title=f"{low_total} {_plural(low_total, 'nota baja', 'notas bajas')} en {k} {_plural(k, 'actividad', 'actividades')}",
            reason=(
                f"La actividad «{first['actividad']}» ({first['curso']}) concentra "
                f"{first['notas_bajas']} {_plural(first['notas_bajas'], 'nota baja', 'notas bajas')}. "
                f"Una nota individual baja (menor de {_num(threshold)}) no equivale a un estudiante "
                "en riesgo: revísala caso a caso."
            ),
            priority=60, impact="pedagogico", source_type="desempeno",
            source_ref=f"Notas por actividad de {pname}",
            evidence={
                "metric": low_total, "period_id": pid, "period": pname,
                "umbral": threshold, "actividades": k, "items": top,
                "ids": _ids(a.get("idactividad") for a in low_activities),
            },
            due=period_due, due_kind="period_end",
            dedup_key=f"native:notas_bajas:{key_p}",
            steps=["Revisar la actividad", "Decidir refuerzo o ajuste de la evaluación"],
        ))

    # 4. Cierre de periodo próximo (compromiso institucional).
    if isinstance(pend, date) and period and not period.get("definitivo"):
        days = (pend - today).days
        if 0 <= days <= 7:
            out.append(_cand(
                kind="cierre_periodo",
                title=f"{pname} cierra {'hoy' if days == 0 else f'en {days} ' + _plural(days, 'día', 'días')}",
                reason=(
                    f"El calendario del periodo registra el cierre de {pname} el "
                    f"{pend.isoformat()}. Revisa notas pendientes antes del corte."
                ),
                priority=90 if days <= 2 else 75, impact="institucional",
                source_type="calendario", source_ref=f"Calendario de {pname}",
                evidence={"metric": days, "period_id": pid, "period": pname,
                          "fecha_fin": pend.isoformat(), "days_left": days},
                due=pend, due_kind="period_end",
                dedup_key=f"native:cierre_periodo:{key_p}",
                steps=["Revisar notas pendientes", "Confirmar registros"],
            ))

    # 5. Citas con familias por confirmar (no están reservadas hasta confirmar).
    if appointments_pending:
        n = len(appointments_pending)
        out.append(_cand(
            kind="citas_por_confirmar",
            title=f"{n} {_plural(n, 'cita', 'citas')} con familias por confirmar",
            reason=(
                "Hay horarios sugeridos que todavía no están reservados: se confirman "
                "solo cuando la familia responde y tú apruebas el envío."
            ),
            priority=65, impact="institucional", source_type="agenda",
            source_ref="Agenda y familias · citas en borrador o propuestas",
            evidence={"metric": n, "period_id": None, "items": appointments_pending[:6],
                      "ids": _ids(a.get("cita") for a in appointments_pending)},
            dedup_key="native:citas_por_confirmar:all",
            steps=["Revisar destinatario y horario", "Aprobar el envío"],
        ))

    # 6. Evidencias docentes por revisar.
    if evidence_pending:
        n = len(evidence_pending)
        out.append(_cand(
            kind="evidencias_por_revisar",
            title=f"{n} {_plural(n, 'evidencia', 'evidencias')} docentes por revisar",
            reason=(
                "Tu carpeta tiene soportes sugeridos, vinculados o por revisar. "
                "El avance documental no equivale a una calificación."
            ),
            priority=55, impact="institucional", source_type="evidencias",
            source_ref="Carpeta de evidencias docentes",
            evidence={"metric": n, "period_id": None, "items": evidence_pending[:6],
                      "ids": _ids(e.get("evidencia") for e in evidence_pending)},
            dedup_key="native:evidencias_por_revisar:all",
            steps=["Abrir la carpeta", "Validar o devolver cada soporte"],
        ))
    return out


def retire_stale_native(
    db: Session, *, tasks_model, institution_id: str, iddocente: int,
    period_id: Optional[int], active_keys: set,
    skip_kinds: Optional[set] = None,
) -> int:
    """Cierra (con motivo) las prioridades nativas cuya condición ya no se cumple.

    ``skip_kinds`` omite el retiro de los tipos cuya consulta de origen falló:
    no se puede afirmar que la condición dejó de cumplirse.
    """
    key_p = period_id if period_id is not None else "all"
    expected = {f"native:{k}:{key_p}" for k in NATIVE_KINDS[:4]} | {
        "native:citas_por_confirmar:all", "native:evidencias_por_revisar:all",
    }
    skip_keys = {f"native:{k}:{key_p}" for k in (skip_kinds or set())}
    stale = sorted((expected - active_keys) - skip_keys)
    if not stale:
        return 0
    n = 0
    rows = (
        db.query(tasks_model)
        .filter(
            tasks_model.institution_id == institution_id,
            tasks_model.iddocente == iddocente,
            tasks_model.dedup_key.in_(stale),
            tasks_model.status.notin_(["cerrada", "descartada"]),
        )
        .all()
    )
    for row in rows:
        row.status = "cerrada"
        row.resolution_note = "Ya no aplica: el registro de origen cambió y la condición dejó de cumplirse."
        row.result = {**(row.result or {}), "auto_closed": True,
                      "closed_metric": (row.evidence or {}).get("metric"),
                      "closed_ids": (row.evidence or {}).get("ids")}
        n += 1
    if n:
        db.flush()
    return n


def retire_superseded_alerts(
    db: Session, *, tasks_model, institution_id: str, iddocente: int,
    period_id: Optional[int], kinds: set,
) -> int:
    """Retira las alertas antiguas que ya calcula una prioridad nativa.

    Sin esto, tras actualizar quedan duplicadas en Mi día (alerta vieja +
    prioridad nativa) porque las alertas reemplazadas se omiten al recalcular.
    """
    key_p = period_id if period_id is not None else "all"
    keys = [f"alert:{k}:{key_p}" for k in kinds]
    if not keys:
        return 0
    rows = (
        db.query(tasks_model)
        .filter(
            tasks_model.institution_id == institution_id,
            tasks_model.iddocente == iddocente,
            tasks_model.dedup_key.in_(keys),
            tasks_model.status.notin_(["cerrada", "descartada"]),
        )
        .all()
    )
    for row in rows:
        row.status = "cerrada"
        row.resolution_note = "Reemplazada por la prioridad nativa equivalente de Mi día."
        row.result = {**(row.result or {}), "superseded": True,
                      "closed_metric": (row.evidence or {}).get("metric")}
    if rows:
        db.flush()
    return len(rows)


def worsened(evidence_now: Dict[str, Any], result: Dict[str, Any]) -> bool:
    """¿La situación empeoró desde que el docente cerró/descartó la prioridad?

    Compara la identidad (no solo el conteo): si hay estudiantes/actividades/
    citas que no estaban cuando se cerró, empeoró aunque el total sea igual o
    menor. Sin identidades guardadas (cierres antiguos) se cae al conteo.
    """
    closed = result.get("closed_metric")
    metric = evidence_now.get("metric")
    if closed is not None and metric is not None and float(metric) > float(closed):
        return True
    now_ids, closed_ids = evidence_now.get("ids"), result.get("closed_ids")
    if isinstance(now_ids, list) and isinstance(closed_ids, list):
        return bool(set(map(str, now_ids)) - set(map(str, closed_ids)))
    return False


def due_info(due: Optional[date], today: date) -> Dict[str, Any]:
    if due is None:
        return {"overdue": False, "days_to_due": None}
    days = (due - today).days
    return {"overdue": days < 0, "days_to_due": days}


def sort_key(task, today: date):
    """Vencimiento (antes primero), impacto pedagógico, compromiso, prioridad."""
    due = task.due_date or date.max
    return (due, -IMPACT_RANK.get(task.impact or "", 0), -int(task.priority or 0), task.id or 0)
