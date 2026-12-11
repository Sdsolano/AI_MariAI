"""Bloques de «Mi día» que no son prioridades: saludo, contexto, agenda de hoy,
«Planeación y evidencias» y tarjetas permanentes con su siguiente acción.

Todo es lectura de datos reales. Cuando algo no existe (p. ej. horario no
cargado) se devuelve ``estado: "sin_informacion"`` con un mensaje claro.
"""
from __future__ import annotations

import logging
import re
from datetime import date
from typing import Any, Dict, List, Optional

from sqlalchemy import func, text
from sqlalchemy.orm import Session

from app.teacher_agent import context as ta_ctx
from app.teacher_agent.models import (
    TaAppointment, TaDraft, TaEvidence, TaPoaTask, TaTask,
)

logger = logging.getLogger(__name__)

_HOURS_RE = re.compile(r"(\d{1,2}):(\d{2})\s*-\s*(\d{1,2}):(\d{2})")


def _hhmm(h: int, m: int) -> str:
    # Horarios escolares: una hora entre 1 y 5 se interpreta como tarde (13-17).
    if 0 < h < 6:
        h += 12
    return f"{h:02d}:{m:02d}"


def _latest_draft_for(
    drafts: List[TaDraft], curso: str, area: str,
) -> Optional[TaDraft]:
    c, a = ta_ctx.fold(curso), ta_ctx.fold(area)
    for d in drafts:
        ctx = (d.content or {}).get("context") or {}
        if ta_ctx.fold(ctx.get("curso")) == c and (
            not a or ta_ctx.fold(ctx.get("area")) == a
        ):
            return d
    return None


def agenda_today(
    db: Session, *, institution_id: str, iddocente: int, today: date,
    drafts: List[TaDraft],
) -> Dict[str, Any]:
    items: List[Dict[str, Any]] = []
    # 1) Clases del horario (teacher_schedule: día 0 = lunes).
    schedule_rows: List[Dict[str, Any]] = []
    try:
        schedule_rows = [dict(r) for r in db.execute(
            text(
                """
                SELECT ts.subject, ts.hours, ts.idgradogrupo,
                       g.nombre AS grado, gg.nombre AS grupo
                FROM teacher_schedule ts
                LEFT JOIN acad_gradosgrupos gg ON gg.id = ts.idgradogrupo
                LEFT JOIN acad_grados g ON g.id = gg.idgrado
                WHERE ts.teacher_id = :d AND ts.day = :wd
                """
            ),
            {"d": iddocente, "wd": today.weekday()},
        ).mappings().all()]
        has_schedule = bool(db.execute(
            text("SELECT 1 FROM teacher_schedule WHERE teacher_id = :d LIMIT 1"),
            {"d": iddocente},
        ).first())
    except Exception as exc:  # noqa: BLE001
        logger.warning("agenda schedule failed: %s", exc)
        has_schedule = False
    seen = set()
    for r in schedule_rows:
        m = _HOURS_RE.search(r.get("hours") or "")
        if not m:
            continue
        start = _hhmm(int(m.group(1)), int(m.group(2)))
        end = _hhmm(int(m.group(3)), int(m.group(4)))
        key = (start, end, r.get("subject"), r.get("idgradogrupo"))
        if key in seen:
            continue
        seen.add(key)
        curso = f"{r.get('grado') or ''} {r.get('grupo') or ''}".strip()
        draft = _latest_draft_for(drafts, curso, r.get("subject") or "")
        tema = ((draft.content or {}).get("context") or {}).get("tema") if draft else None
        items.append({
            "tipo": "clase", "inicio": start, "fin": end,
            "hora_label": ta_ctx.clock_label(start),
            "titulo": f"Clase: {tema or r.get('subject')}",
            "detalle": f"{curso} · {r.get('subject')}".strip(" ·"),
            "origen": "Horario del docente",
            "draft_id": draft.id if draft else None,
            "estado": ("preparada" if draft and draft.status in {"aprobado", "ejecutado"}
                       else "borrador" if draft else "sin_preparar"),
        })
    # 2) Citas confirmadas para hoy.
    for a in (
        db.query(TaAppointment)
        .filter(
            TaAppointment.institution_id == institution_id,
            TaAppointment.iddocente == iddocente,
            TaAppointment.status.in_(["confirmada", "reprogramada"]),
        ).all()
    ):
        slot = a.selected_slot or ""
        if slot[:10] == today.isoformat():
            hhmm = slot[11:16] or "00:00"
            items.append({
                "tipo": "cita", "inicio": hhmm, "fin": None,
                "hora_label": ta_ctx.clock_label(hhmm),
                "titulo": f"Cita con {a.guardian or a.student_ref}",
                "detalle": a.reason, "origen": "Agenda y familias",
                "cita_id": a.id, "estado": a.status,
            })
    # 3) Compromisos que vencen hoy.
    for poa in (
        db.query(TaPoaTask)
        .filter(
            TaPoaTask.institution_id == institution_id,
            TaPoaTask.iddocente == iddocente,
            TaPoaTask.due_date == today,
            TaPoaTask.status.notin_(["cerrada", "al_dia"]),
        ).all()
    ):
        items.append({
            "tipo": "compromiso", "inicio": None, "fin": None,
            "hora_label": "Hoy", "titulo": poa.title, "detalle": poa.goal,
            "origen": "POA", "poa_id": poa.id, "estado": poa.status,
        })
    items.sort(key=lambda i: (i["inicio"] is None, i["inicio"] or ""))
    if items:
        estado, mensaje = "con_datos", None
    elif not has_schedule:
        estado = "sin_informacion"
        mensaje = ("No hay un horario cargado para ti ni citas o compromisos con fecha de hoy. "
                   "Pide al administrador que cargue tu horario.")
    else:
        estado, mensaje = "vacio", "No tienes clases, citas ni compromisos con fecha de hoy."
    return {
        "fecha": today.isoformat(), "fecha_label": ta_ctx.date_label(today),
        "estado": estado, "mensaje": mensaje, "items": items,
        "horario_cargado": has_schedule,
    }


def planning_block(
    db: Session, *, institution_id: str, iddocente: int,
) -> Dict[str, Any]:
    """Conteos documentales reales. Es seguimiento, no una calificación."""
    draft_counts = dict(
        db.query(TaDraft.status, func.count(TaDraft.id))
        .filter(TaDraft.institution_id == institution_id, TaDraft.iddocente == iddocente,
                TaDraft.kind == "secuencia")
        .group_by(TaDraft.status)
        .all()
    )
    prepared = int(draft_counts.get("aprobado") or 0)
    worked = int(draft_counts.get("ejecutado") or 0)
    in_draft = sum(int(draft_counts.get(s) or 0) for s in ("borrador", "en_revision"))
    ev_counts = dict(
        db.query(TaEvidence.status, func.count(TaEvidence.id))
        .filter(TaEvidence.institution_id == institution_id, TaEvidence.iddocente == iddocente)
        .group_by(TaEvidence.status)
        .all()
    )
    registered = sum(
        int(ev_counts.get(s) or 0) for s in ("vinculada", "por_revisar", "validada")
    )
    validated = int(ev_counts.get("validada") or 0)
    to_complete = sum(int(ev_counts.get(s) or 0) for s in ("sugerida", "devuelta"))
    done = prepared + worked + registered
    pending = in_draft + to_complete
    total = done + pending
    pct = round(done / total * 100) if total else None
    return {
        "planeaciones": {
            "completadas": prepared + worked, "preparadas": prepared,
            "trabajadas": worked, "en_borrador": in_draft,
        },
        "evidencias": {
            "registradas": registered, "validadas": validated,
            "por_completar": to_complete,
        },
        "pendientes": pending,
        "porcentaje": pct,
        "porcentaje_estado": "con_datos" if pct is not None else "sin_informacion",
        "formula": (
            "Completado = (planeaciones aprobadas o trabajadas + evidencias registradas) "
            "/ (esas + planeaciones en borrador + evidencias sugeridas o devueltas)."
        ),
        "aviso": ("Es un seguimiento documental: no es una calificación ni mide la calidad "
                  "pedagógica. «Preparado» no significa «trabajado»."),
    }


def permanent_cards(
    ctx: Dict[str, Any], *, poa_pending: int, appointments_pending: int,
    evidence_pending: int, pending_data_students: Optional[int],
    drafts: List[TaDraft], errors: Optional[Dict[str, bool]] = None,
) -> List[Dict[str, Any]]:
    """Tarjetas permanentes. ``errors`` marca fuentes que fallaron: su cifra es
    ``None`` («sin datos»), nunca un 0 falso."""
    errors = errors or {}
    last = ctx.get("ultimo_periodo_vigente") or {}

    def _n(group: str, key: str, failed: bool) -> Optional[int]:
        if failed:
            return None
        return int((last.get(group) or {}).get(key) or 0)

    at_risk = _n("at_risk", "count", bool(errors.get("risk")))
    low = _n("low_notes", "estudiantes_con_nota_baja", bool(errors.get("low_notes")))
    pending = _n("pending", "count", bool(errors.get("pending")))

    def _t(value: Optional[int]) -> str:
        return "sin datos" if value is None else str(value)

    open_draft = next((d for d in drafts if d.status in {"borrador", "en_revision"}), None)
    prev = None
    if open_draft is not None:
        c = open_draft.content or {}
        seq = c.get("sequence") or []
        prev = {
            "draft_id": open_draft.id,
            "tema": (c.get("context") or {}).get("tema"),
            "titulo": open_draft.title,
            "momentos": len(seq),
            "minutos": sum(int(s.get("minutos") or 0) for s in seq),
        }
    return [
        {
            "id": "preparar_clase", "title": "Preparar mi próxima clase",
            "detail": (f"Borrador en curso: {open_draft.title}" if open_draft
                       else "Contexto, secuencia, guía y rúbrica."),
            "action": "iniciar_flujo", "prompt": "Ayúdame a preparar mi clase",
            "badge": ({"text": "Borrador sin guardar", "tone": "info"} if open_draft else None),
            "stats": prev or {},
            "next_action": {
                "id": "continuar_borrador" if open_draft else "preparar",
                "label": "Continuar" if open_draft else "Preparar",
                "screen": "preparar", "draft_id": open_draft.id if open_draft else None,
            },
        },
        {
            "id": "acompanar_grupo", "title": "Acompañar a mis estudiantes",
            "detail": (f"{_t(at_risk)} en riesgo · {_t(low)} con notas bajas · "
                       f"{_t(pending)} registros pendientes"),
            "action": "ver_estudiantes", "prompt": "¿Qué estudiantes necesitan atención?",
            "badge": (
                {"text": "Datos no disponibles ahora", "tone": "warning"} if at_risk is None
                else {"text": f"{at_risk} requieren apoyo", "tone": "warning"} if at_risk
                else {"text": "Sin estudiantes bajo el umbral", "tone": "ok"}
            ),
            "stats": {"en_riesgo": at_risk, "con_notas_bajas": low,
                      "registros_pendientes": pending,
                      "estudiantes_con_dato_pendiente": pending_data_students},
            "stats_definitions": {
                "en_riesgo": {
                    "label": "Estudiantes con promedio bajo el umbral",
                    "definition": ("Estudiantes activos con promedio del período bajo el umbral "
                                   "del SIE, tengan o no plan de apoyo. En Seguimiento se divide "
                                   "en «Requieren apoyo» (sin plan) y «Planes en seguimiento»."),
                },
                "con_notas_bajas": {
                    "label": "Estudiantes con alguna nota baja",
                    "definition": "Estudiantes con al menos una nota individual bajo el umbral.",
                },
                "registros_pendientes": {
                    "label": "Notas por registrar",
                    "definition": "Cantidad de notas sin registrar (registros, no estudiantes).",
                },
                "estudiantes_con_dato_pendiente": {
                    "label": "Estudiantes con dato por completar",
                    "definition": "Estudiantes con al menos una nota sin registrar.",
                },
            },
            "next_action": {"id": "revisar", "label": "Revisar", "screen": "seguimiento"},
        },
        {
            "id": "compromisos", "title": "Mis compromisos",
            "detail": f"{poa_pending} del POA · {appointments_pending} citas por confirmar",
            "action": "ver_poa", "prompt": "Muéstrame mis compromisos del POA",
            "badge": None,
            "stats": {"poa_pendientes": poa_pending, "citas_por_confirmar": appointments_pending},
            "next_action": {"id": "ver_agenda", "label": "Ver agenda", "screen": "agenda"},
        },
        {
            "id": "evaluacion", "title": "Preparar mi evaluación",
            "detail": f"{evidence_pending} evidencias por revisar",
            "action": "ver_evidencias", "prompt": "Muéstrame mi carpeta de evidencias",
            "badge": None,
            "stats": {"evidencias_por_revisar": evidence_pending},
            "next_action": {"id": "ver_evidencias", "label": "Ver evidencias", "screen": "evidencias"},
        },
    ]


def day_drafts(db: Session, *, institution_id: str, iddocente: int) -> List[TaDraft]:
    return (
        db.query(TaDraft)
        .filter(TaDraft.institution_id == institution_id, TaDraft.iddocente == iddocente,
                TaDraft.kind == "secuencia")
        .order_by(TaDraft.id.desc())
        .limit(30)
        .all()
    )
