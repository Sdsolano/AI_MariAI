"""Pantalla «Seguimiento y apoyo académico» (diseño funcional §4, maqueta 3).

Reglas del diseño que este módulo hace cumplir:
- Una nota vacía es un dato pendiente, no un cero (salvo regla SIE explícita).
- El umbral sale del SIE vigente; si no hay regla se rotula como referencia local.
- Nunca se decide promoción ni se asigna nota: son propuestas para el docente.
- Solo estudiantes de los cursos del propio docente.
"""
from __future__ import annotations

import logging
from datetime import date, datetime, timedelta
from typing import Any, Dict, List, Optional

from sqlalchemy import text
from sqlalchemy.orm import Session

from app.teacher_agent import context as ta_ctx
from app.teacher_agent.models import TaPlan

logger = logging.getLogger(__name__)

STATE_LABELS = {
    "requiere_apoyo": "Requiere apoyo",
    "en_seguimiento": "En seguimiento",
    "verificar_datos": "Verificar datos",
}
NEXT_ACTIONS = {
    "requiere_apoyo": {"id": "preparar_plan", "label": "Preparar plan"},
    "en_seguimiento": {"id": "revisar_avance", "label": "Revisar avance"},
    "verificar_datos": {"id": "revisar_registro", "label": "Revisar registro"},
}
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


def _short(name: str) -> str:
    """«Valeria Gómez Pérez» -> «Valeria G.» (para tablas compactas)."""
    parts = (name or "").split()
    if len(parts) >= 3:
        return f"{parts[0]} {parts[-2][0]}."
    if len(parts) == 2:
        return f"{parts[0]} {parts[1][0]}."
    return name


def _student_stats(
    db: Session, *, iddocente: int, period_id: Optional[int], threshold: float,
    grupo_id: Optional[int], asig_id: Optional[int], raise_errors: bool = False,
) -> Dict[int, Dict[str, Any]]:
    scope, sp = _scope(grupo_id, asig_id)
    sql = f"""
        SELECT em.id AS sid, {_NAME_SQL} AS sname, g.nombre AS grado, gg.nombre AS grupo,
               AVG(an.nota) AS prom, COUNT(an.nota) AS n,
               COUNT(*) FILTER (WHERE an.nota < :thr) AS bajas
        FROM acad_actividades_notas an
        JOIN acad_actividades act ON act.id = an.idactividad
        JOIN acad_gradosasignaturas ga ON ga.id = act.idgrados_asignatura
        JOIN acad_gradosgrupos gg ON gg.id = ga.idgrados_grupos
        JOIN acad_grados g ON g.id = gg.idgrado
        JOIN acad_matricula_academica ma ON ma.id = an.idmatricula
        JOIN acad_estumatricula em ON em.id = ma.idestumatricula
        JOIN estu_estudiantes e ON e.id = em.idestudiante
        WHERE ga.iddocente = :d AND an.nota IS NOT NULL
          AND COALESCE(ga.estado,'on') = 'on' AND COALESCE(act.estado,'on') = 'on'
          AND COALESCE(em.estado,'on') = 'on'
          {scope}
    """
    params: Dict[str, Any] = {"d": iddocente, "thr": threshold, **sp}
    if period_id is not None:
        sql += " AND act.idperiodo = :pid"
        params["pid"] = int(period_id)
    sql += " GROUP BY em.id, sname, g.nombre, gg.nombre"
    out: Dict[int, Dict[str, Any]] = {}
    try:
        with db.begin_nested():
            for r in db.execute(text(sql), params).mappings():
                out[int(r["sid"])] = {
                    "idestumatricula": int(r["sid"]),
                    "nombre": ta_ctx.pretty_name(r["sname"]),
                    "curso": f"{r['grado']} {r['grupo']}".strip(),
                    "promedio": round(float(r["prom"]), 2) if r["prom"] is not None else None,
                    "notas": int(r["n"]), "notas_bajas": int(r["bajas"]),
                }
    except Exception as exc:  # noqa: BLE001
        logger.warning("followup _student_stats failed: %s", exc)
        if raise_errors:
            raise
    return out


def _pending_per_student(
    db: Session, *, iddocente: int, period_id: Optional[int], today: date,
    grupo_id: Optional[int], asig_id: Optional[int], raise_errors: bool = False,
) -> Dict[int, Dict[str, Any]]:
    from app.teacher_agent.pending import pending_rows, per_student

    rows = pending_rows(
        db, iddocente=iddocente, today=today, period_id=period_id,
        grupo_id=grupo_id, asig_id=asig_id, raise_errors=raise_errors,
    )
    return per_student(rows)


def pending_students_count(
    db: Session, *, iddocente: int, period_id: Optional[int], today: date,
) -> Optional[int]:
    """Estudiantes con al menos un registro pendiente (para la tarjeta de Mi día)."""
    from app.teacher_agent.pending import pending_rows

    try:
        rows = pending_rows(
            db, iddocente=iddocente, today=today, period_id=period_id,
            grupo_id=None, asig_id=None, raise_errors=True,
        )
        return len({int(r["sid"]) for r in rows})
    except Exception:  # noqa: BLE001
        return None


def _weakest_activities(
    db: Session, *, iddocente: int, period_id: Optional[int], threshold: float,
    sids: List[int], grupo_id: Optional[int], asig_id: Optional[int],
) -> Dict[int, Dict[str, Any]]:
    if not sids:
        return {}
    scope, sp = _scope(grupo_id, asig_id)
    sql = f"""
        SELECT DISTINCT ON (em.id) em.id AS sid, act.id AS idact,
               act.descripcion AS actividad, a.nombre AS asignatura, an.nota AS nota
        FROM acad_actividades_notas an
        JOIN acad_actividades act ON act.id = an.idactividad
        JOIN acad_gradosasignaturas ga ON ga.id = act.idgrados_asignatura
        JOIN acad_asignaturas a ON a.id = ga.idasignatura
        JOIN acad_matricula_academica ma ON ma.id = an.idmatricula
        JOIN acad_estumatricula em ON em.id = ma.idestumatricula
        WHERE ga.iddocente = :d AND an.nota IS NOT NULL AND an.nota < :thr
          AND COALESCE(em.estado,'on') = 'on'
          AND em.id = ANY(:sids) {scope}
    """
    params: Dict[str, Any] = {"d": iddocente, "thr": threshold, "sids": sids, **sp}
    if period_id is not None:
        sql += " AND act.idperiodo = :pid"
        params["pid"] = int(period_id)
    sql += " ORDER BY em.id, an.nota ASC, act.id"
    out: Dict[int, Dict[str, Any]] = {}
    try:
        with db.begin_nested():
            for r in db.execute(text(sql), params).mappings():
                out[int(r["sid"])] = {
                    "idactividad": r["idact"],
                    "actividad": (r["actividad"] or "").strip() or "Actividad sin descripción",
                    "asignatura": r["asignatura"], "nota": round(float(r["nota"]), 2),
                }
    except Exception as exc:  # noqa: BLE001
        logger.warning("followup _weakest_activities failed: %s", exc)
    return out


def _last_update(
    db: Session, *, iddocente: int, period_id: Optional[int],
    grupo_id: Optional[int], asig_id: Optional[int],
) -> Optional[datetime]:
    scope, sp = _scope(grupo_id, asig_id)
    sql = f"""
        SELECT MAX(an.fecha_creacion) AS ultima
        FROM acad_actividades_notas an
        JOIN acad_actividades act ON act.id = an.idactividad
        JOIN acad_gradosasignaturas ga ON ga.id = act.idgrados_asignatura
        WHERE ga.iddocente = :d {scope}
    """
    params: Dict[str, Any] = {"d": iddocente, **sp}
    if period_id is not None:
        sql += " AND act.idperiodo = :pid"
        params["pid"] = int(period_id)
    try:
        with db.begin_nested():
            row = db.execute(text(sql), params).first()
        return row[0] if row else None
    except Exception as exc:  # noqa: BLE001
        logger.warning("followup _last_update failed: %s", exc)
        return None


def _open_plans(db: Session, institution_id: str, iddocente: int) -> List[TaPlan]:
    return (
        db.query(TaPlan)
        .filter(
            TaPlan.institution_id == institution_id, TaPlan.iddocente == iddocente,
            TaPlan.kind == "pdm", TaPlan.status.notin_(["cerrado", "descartado"]),
        )
        .order_by(TaPlan.id.desc()).all()
    )


def _plan_for(plans: List[TaPlan], sid: int, name: str) -> Optional[TaPlan]:
    for p in plans:
        psid = (p.source or {}).get("idestumatricula")
        if psid is not None and int(psid) == sid:
            return p
    folded = ta_ctx.fold(name)
    for p in plans:
        if (p.source or {}).get("idestumatricula") is None and ta_ctx.fold(p.student_ref) == folded:
            return p
    return None


def _plan_out(p: TaPlan) -> Dict[str, Any]:
    return {
        "id": p.id, "estado": p.status, "titulo": p.title,
        "aprendizaje_por_fortalecer": p.learning,
        "punto_de_partida": p.starting_point, "meta": p.goal,
        "ejercicio_guiado": p.activity, "apoyo": p.support,
        "responsable": p.responsible,
        "fecha_revision": p.review_date.isoformat() if p.review_date else None,
        "evidencia_esperada": p.expected_evidence,
        "es_propuesta": False,
    }


def _proposed_plan(
    name: str, weak: Optional[Dict[str, Any]], today: date,
) -> Dict[str, Any]:
    if weak:
        focus = f"«{weak['actividad']}» ({weak['asignatura']}, nota {weak['nota']})"
        goal = f"Mejorar el desempeño de {name} en {focus}."
        activity = (f"Retomar «{weak['actividad']}» con un ejercicio guiado del mismo tipo "
                    "y verificar el procedimiento paso a paso.")
        learning = f"{weak['asignatura']}: {weak['actividad']}"
    else:
        goal, activity, learning = None, None, None
    return {
        "id": None, "estado": "propuesta", "titulo": f"Plan de apoyo · {name}",
        "aprendizaje_por_fortalecer": learning, "punto_de_partida": None,
        "meta": goal, "ejercicio_guiado": activity, "apoyo": None,
        "responsable": None,
        "fecha_revision": (today + timedelta(days=7)).isoformat(),
        "evidencia_esperada": None, "es_propuesta": True,
        "nota": ("Propuesta no guardada: el docente la revisa y la edita. "
                 "La fecha de revisión es una sugerencia a 7 días."),
    }


def build_followup(
    db: Session, *, institution_id: str, iddocente: int,
    period_id: Optional[int] = None, grupo_id: Optional[int] = None,
    asignatura_id: Optional[int] = None, idestumatricula: Optional[int] = None,
    q: Optional[str] = None, limit: int = 30, today: Optional[date] = None,
) -> Dict[str, Any]:
    from app.copilot import agent as copilot_agent
    from app.teacher_agent.service import resolve_sie_policy

    today = today or ta_ctx.local_today()
    limit = max(1, min(int(limit or 30), 100))
    policy = resolve_sie_policy(db, institution_id)
    thr = float(policy["threshold"])
    period = copilot_agent.resolve_teacher_period(db, iddocente, period_id)
    pid = int(period["id"]) if period else period_id

    loads = ta_ctx.teacher_loads(db, iddocente)
    selectors = ta_ctx.build_selectors(
        db, iddocente=iddocente, today=today, selected_period_id=pid, loads=loads,
    )
    sel = dict(selectors.get("seleccion") or {})
    sel["id_grado_grupo"] = grupo_id
    sel["idasignatura"] = asignatura_id
    selectors["seleccion"] = sel
    if grupo_id is not None and grupo_id not in {int(l["id_grado_grupo"]) for l in loads}:
        return {"error": "Ese curso no está en tu carga académica.", "status": 403}

    # Un fallo de consulta no se presenta como «0»: se marca en ``errors``.
    errors = {"risk": False, "pending": False}
    try:
        stats = _student_stats(db, iddocente=iddocente, period_id=pid, threshold=thr,
                               grupo_id=grupo_id, asig_id=asignatura_id, raise_errors=True)
    except Exception:  # noqa: BLE001
        stats, errors["risk"] = {}, True
    try:
        pend = _pending_per_student(db, iddocente=iddocente, period_id=pid, today=today,
                                    grupo_id=grupo_id, asig_id=asignatura_id,
                                    raise_errors=True)
    except Exception:  # noqa: BLE001
        pend, errors["pending"] = {}, True
    plans = _open_plans(db, institution_id, iddocente)
    at_risk_ids = [sid for sid, s in stats.items()
                   if s["promedio"] is not None and s["promedio"] < thr]
    weak = _weakest_activities(
        db, iddocente=iddocente, period_id=pid, threshold=thr, sids=at_risk_ids,
        grupo_id=grupo_id, asig_id=asignatura_id,
    )

    rows: List[Dict[str, Any]] = []
    plan_students = 0
    for sid in set(stats) | set(pend):
        base = stats.get(sid) or {}
        pinfo = pend.get(sid) or {}
        name = base.get("nombre") or pinfo.get("nombre") or f"Estudiante {sid}"
        plan = _plan_for(plans, sid, name)
        at_risk = sid in at_risk_ids
        if plan is not None:
            state = "en_seguimiento"
        elif at_risk:
            state = "requiere_apoyo"
        elif pinfo.get("pendientes"):
            state = "verificar_datos"
        else:
            continue
        if plan is not None:
            plan_students += 1
            learning = plan.learning
        elif at_risk and sid in weak:
            learning = f"{weak[sid]['asignatura']}: {weak[sid]['actividad']}"
        elif state == "verificar_datos":
            learning = f"Registro pendiente: {pinfo.get('primera_actividad') or 'actividad sin descripción'}"
        else:
            learning = "Por definir con el docente"
        rows.append({
            "idestumatricula": sid, "nombre": name, "nombre_corto": _short(name),
            "curso": base.get("curso") or pinfo.get("curso"),
            "aprendizaje_por_fortalecer": learning,
            "estado": state, "estado_label": STATE_LABELS[state],
            "proxima_accion": dict(NEXT_ACTIONS[state]),
            "promedio": base.get("promedio"),
            "registros_pendientes": int(pinfo.get("pendientes") or 0),
            "plan_id": plan.id if plan else None,
        })
    order = {"requiere_apoyo": 0, "en_seguimiento": 1, "verificar_datos": 2}
    rows.sort(key=lambda r: (order[r["estado"]],
                             r["promedio"] if r["promedio"] is not None else 99,
                             -r["registros_pendientes"], r["nombre"]))
    if q:
        needle = ta_ctx.fold(q)
        rows = [r for r in rows if needle in ta_ctx.fold(r["nombre"])]
    totals = {k: sum(1 for r in rows if r["estado"] == k) for k in STATE_LABELS}
    total_rows = len(rows)
    shown = rows[:limit]
    if idestumatricula and all(r["idestumatricula"] != int(idestumatricula) for r in shown):
        extra = next((r for r in rows if r["idestumatricula"] == int(idestumatricula)), None)
        if extra:
            shown = shown + [extra]
    selected_id = int(idestumatricula) if idestumatricula else (
        shown[0]["idestumatricula"] if shown else None
    )
    selected_row = next((r for r in shown if r["idestumatricula"] == selected_id), None)

    detail: Optional[Dict[str, Any]] = None
    if selected_row:
        from app.teacher_agent.service import _pending_grades_with_count

        sid = selected_row["idestumatricula"]
        plan = next((p for p in plans if p.id == selected_row["plan_id"]), None)
        # Detalle truncado a 10 filas (UI); el conteo canónico sale de ``pend``.
        pending_records = _pending_grades_with_count(
            db, iddocente=iddocente, idestumatricula=sid, period_id=pid, limit=10,
        )["items"]
        pending_total = (None if errors["pending"]
                         else int((pend.get(sid) or {}).get("pendientes") or 0))
        wk = weak.get(sid) or _weakest_activities(
            db, iddocente=iddocente, period_id=pid, threshold=thr, sids=[sid],
            grupo_id=grupo_id, asig_id=asignatura_id,
        ).get(sid)
        plan_view = _plan_out(plan) if plan else (
            _proposed_plan(selected_row["nombre"], wk, today)
            if selected_row["estado"] == "requiere_apoyo" else None
        )
        curso = selected_row["curso"] or ""
        detail = {
            "estudiante": {k: selected_row[k] for k in (
                "idestumatricula", "nombre", "nombre_corto", "curso", "estado",
                "estado_label", "promedio")},
            "plan": plan_view,
            "actividad_mas_baja": wk,
            "registros_pendientes": pending_records,
            "registros_pendientes_count": pending_total,
            "registros_pendientes_truncado": (
                pending_total is not None and pending_total > len(pending_records)),
            "dato_pendiente_nota": (
                "Los registros vacíos se muestran como dato pendiente; no se interpretan "
                "como cero salvo regla SIE expresa."
                if not policy["empty_grade_as_zero"] else
                "El SIE vigente dispone una interpretación distinta de la nota vacía: "
                "verifica que aplique a este caso."
            ),
            "acciones": [
                {"id": "preparar_actividad", "label": "Preparar actividad",
                 "method": "POST", "path": "/guided/prepare-class",
                 "body_hint": {"context": {
                     "curso": curso, "tema": (wk or {}).get("actividad"),
                     "area": (wk or {}).get("asignatura"), "period_id": pid}}},
                {"id": "proponer_cita_familiar", "label": "Proponer cita familiar",
                 "method": "POST", "path": "/appointments",
                 "body_hint": {"student_ref": selected_row["nombre"],
                               "reason": "Seguimiento académico"}},
            ] + ([] if plan_view and plan_view.get("id") else [
                {"id": "guardar_plan", "label": "Preparar plan de apoyo",
                 "method": "POST", "path": "/plans/prepare",
                 "body_hint": {"idestumatricula": sid, "period_id": pid}}
            ]),
        }

    last = _last_update(db, iddocente=iddocente, period_id=pid,
                        grupo_id=grupo_id, asig_id=asignatura_id)
    sie_doc = ta_ctx.document_status(db, institution_id, ["sie"])[0]
    return {
        "context": selectors,
        "periodo": {"id": pid, "nombre": (period or {}).get("nombre")},
        "ultima_actualizacion": {
            "registros": ta_ctx.utc_iso(last),
            "label": (f"Última actualización de registros: {ta_ctx.date_label(last.date())}, "
                      f"{ta_ctx.local_time_label(last)}") if last else None,
            "estado": "con_datos" if last else "sin_informacion",
        },
        "metricas": {
            "requieren_apoyo": {
                "count": None if errors["risk"] else totals["requiere_apoyo"],
                "label": "Requieren apoyo",
                "definition": ("Estudiantes con promedio bajo el umbral que todavía no tienen "
                               "un plan de apoyo abierto."),
            },
            "en_riesgo_total": {
                "count": None if errors["risk"] else len(at_risk_ids),
                "label": "Con promedio bajo el umbral",
                "definition": ("Todos los estudiantes con promedio del período bajo el umbral, "
                               "tengan o no plan abierto. Es la cifra que «Mi día» muestra como en riesgo."),
            },
            "planes_en_seguimiento": {
                "count": len(plans) if not grupo_id else plan_students,
                "label": "Planes en seguimiento",
                "definition": "Planes de apoyo abiertos del docente (estudiante ya en seguimiento).",
            },
            "dato_por_completar": {
                "count": None if errors["pending"] else len(pend),
                "label": "Estudiantes con dato por completar",
                "definition": ("Estudiantes con al menos una nota sin registrar. «Mi día» cuenta "
                               "estos registros uno a uno, no por estudiante."),
            },
        },
        "errors": errors,
        "partial": any(errors.values()),
        "sie": {
            "umbral": thr, "fuente_umbral": policy["source"],
            "fuente_umbral_label": (
                "SIE vigente" if policy["source"] != "default"
                else "Referencia local provisional (sin regla SIE cargada)"),
            "documento": sie_doc,
            "nota": policy["note"],
            "nota_vacia_como_cero": policy["empty_grade_as_zero"],
        },
        "estudiantes": shown,
        "total_estudiantes": total_rows,
        "totales_por_estado": totals,
        "truncado": total_rows > len(rows[:limit]),
        "seleccionado": detail,
        "estados_posibles": [{"id": k, "label": v} for k, v in STATE_LABELS.items()],
        "sin_promocion_automatica": True,
        "aviso": ("Lo que ves son propuestas para tu revisión. MariAI no decide promoción "
                  "ni asigna notas."),
    }
