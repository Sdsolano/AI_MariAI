"""Lógica del agente docente nuevo (Mi día, flujo guiado, borradores,
evidencias, agenda/familias y POA)."""
from __future__ import annotations

import hashlib
import json
import logging
from datetime import date, datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

from sqlalchemy.orm import Session

from app.copilot import agent as copilot_agent
from app.copilot import repo as copilot_repo
from app.copilot.reporting import create_notification_draft
from app.teacher_agent import priorities as ta_prio
from app.teacher_agent import context as ta_context_module
from app.teacher_agent.context import local_today
from app.teacher_agent.db import session as ta_session
from app.teacher_agent.evidence_states import EVIDENCE_TO_REVIEW, REVIEW_DECISIONS
from app.teacher_agent.verification import verify_draft as verify_draft_engine
from app.teacher_agent.models import (
    TaAgreement,
    TaAppointment,
    TaDocumentDelivery,
    TaDraft,
    TaEvidence,
    TaIdempotency,
    TaMessage,
    TaPlan,
    TaPoaTask,
    TaSession,
    TaTask,
)

logger = logging.getLogger(__name__)

TASK_STATUSES = {
    "sugerida", "en_preparacion", "en_revision", "aprobada",
    "ejecutada", "cerrada", "descartada", "escalada",
}
TASK_ACTIONS = {"hacer_ahora", "recordarme", "ya_lo_resolvi", "no_corresponde", "por_que"}
EVIDENCE_STATUSES = {"sugerida", "vinculada", "por_revisar", "validada", "devuelta"}


def _local_date(dt: datetime) -> date:
    """Fecha de calendario en hora de Colombia (naive se asume UTC, como en BD)."""
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(ta_context_module.CO_TZ).date()


def _now() -> datetime:
    # UTC con zona explícita; las columnas DateTime guardan el valor sin tzinfo.
    return datetime.now(timezone.utc)


def _naive_utc(value: Optional[datetime]) -> Optional[datetime]:
    """Las columnas DateTime son naive: se guarda y se responde siempre UTC naive."""
    if value is None:
        return None
    if value.tzinfo is not None:
        value = value.astimezone(timezone.utc).replace(tzinfo=None)
    return value


def _sig(value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, default=str, ensure_ascii=False)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()


def _idem_get(db: Session, scope: str, key: Optional[str]) -> Optional[TaIdempotency]:
    if not key:
        return None
    return (
        db.query(TaIdempotency)
        .filter(TaIdempotency.scope == scope, TaIdempotency.idem_key == key)
        .first()
    )


def _idem_put(db: Session, scope: str, key: Optional[str], result: dict) -> None:
    if not key or _idem_get(db, scope, key):
        return
    db.add(TaIdempotency(scope=scope, idem_key=key, result=result))


# ============================ sesión ============================

def create_session(
    db: Session, *, iddocente: int, institution_id: str, context: Dict[str, Any]
) -> Dict[str, Any]:
    row = TaSession(
        institution_id=institution_id,
        iddocente=iddocente,
        context=context or {},
        state={"flow": None, "step": 0},
    )
    db.add(row)
    db.flush()
    return {"id": row.id, "context": row.context, "state": row.state}


def get_session(db: Session, session_id: int, institution_id: str) -> TaSession:
    row = db.get(TaSession, session_id)
    if row is None or row.institution_id != institution_id:
        raise ValueError("Sesión no encontrada")
    return row


def _add_message(
    db: Session, session_id: int, role: str, content: str,
    options: Optional[List[Dict[str, Any]]] = None,
    evidence: Optional[Dict[str, Any]] = None,
) -> TaMessage:
    row = TaMessage(
        session_id=session_id, role=role, content=content,
        options=options or [], evidence=evidence or {},
    )
    db.add(row)
    db.flush()
    return row


# ============================ Mi día ============================

ACTION_LABELS = [
    {"id": "hacer_ahora", "label": "Hacer ahora"},
    {"id": "recordarme", "label": "Recordarme después"},
    {"id": "ya_lo_resolvi", "label": "Ya lo resolví", "requires_note": True},
    {"id": "no_corresponde", "label": "No corresponde", "requires_note": True},
    {"id": "por_que", "label": "¿Por qué aparece?"},
]
SOURCE_LABELS = {
    "desempeno": "Notas del periodo", "planilla": "Planilla de notas",
    "poa": "POA", "agenda": "Agenda y familias", "evidencias": "Evidencias docentes",
    "calendario": "Calendario institucional", "regla": "Regla institucional",
}


def _task_out(row: TaTask, today: Optional[date] = None) -> Dict[str, Any]:
    today = today or local_today()
    due = ta_prio.due_info(row.due_date, today)
    return {
        "id": row.id,
        "type": row.task_type,
        "title": row.title,
        "reason": row.reason,
        "status": row.status,
        "priority": row.priority,
        "due_date": row.due_date.isoformat() if row.due_date else None,
        # period_end | oldest_pending | commitment | None: qué significa due_date.
        "due_kind": (row.evidence or {}).get("due_kind")
        or ("commitment" if row.task_type == "poa" else None),
        "overdue": due["overdue"],
        "days_to_due": due["days_to_due"],
        "impact": row.impact,
        "source": {"type": row.source_type, "ref": row.source_ref},
        "origin": {
            "label": SOURCE_LABELS.get(row.source_type or "", row.source_type),
            "ref": row.source_ref,
            "items": (row.evidence or {}).get("items") or [],
        },
        "evidence": row.evidence,
        "steps": row.steps,
        "result": row.result,
        "remind_at": row.remind_at.isoformat() if row.remind_at else None,
        "resolution_note": row.resolution_note,
        "next": ta_prio.next_target(row.task_type),
        "actions": ["hacer_ahora", "recordarme", "ya_lo_resolvi", "no_corresponde", "por_que"],
        "action_labels": ACTION_LABELS,
    }


def _upsert_task(
    db: Session, *, institution_id: str, iddocente: int, **fields: Any
) -> TaTask:
    dedup = fields["dedup_key"]
    existing = (
        db.query(TaTask)
        .filter(
            TaTask.institution_id == institution_id,
            TaTask.iddocente == iddocente,
            TaTask.dedup_key == dedup,
        )
        .first()
    )
    evidence = fields.get("evidence") or {}
    new_sig = _sig(evidence)
    if existing is None:
        fields["evidence"] = {**evidence, "_sig": new_sig}
        row = TaTask(institution_id=institution_id, iddocente=iddocente, **fields)
        db.add(row)
        db.flush()
        return row
    old_sig = (existing.evidence or {}).get("_sig")
    existing.title = fields.get("title", existing.title)
    existing.reason = fields.get("reason", existing.reason)
    existing.priority = fields.get("priority", existing.priority)
    existing.due_date = fields.get("due_date", existing.due_date)
    existing.evidence = {**evidence, "_sig": new_sig}
    existing.steps = fields.get("steps", existing.steps)
    existing.source_ref = fields.get("source_ref", existing.source_ref)
    metric = evidence.get("metric")
    if metric is not None:
        # Prioridad nativa: lo que el docente resolvió o descartó no reaparece.
        # Se reabre («resuelta» o «descartada») solo si la condición empeora:
        # más casos que al cerrarla O casos nuevos (se compara la identidad de
        # estudiantes/actividades, no solo el conteo), o si la cerró el propio
        # sistema porque dejó de aplicar.
        if existing.status in {"cerrada", "descartada"}:
            res = existing.result or {}
            if (existing.status == "cerrada" and res.get("auto_closed")) or ta_prio.worsened(
                evidence, res
            ):
                existing.status = "sugerida"
                existing.result = {}
                existing.resolution_note = None
    elif old_sig != new_sig and existing.status in {"cerrada", "descartada"}:
        existing.status = "sugerida"
    db.flush()
    return existing


def _task_from_alert(
    db: Session, *, institution_id: str, iddocente: int, period_id: Optional[int],
    alert: Dict[str, Any],
) -> TaTask:
    due = None
    if alert.get("deadline"):
        try:
            due = datetime.fromisoformat(str(alert["deadline"])).date()
        except ValueError:
            due = None
    return _upsert_task(
        db,
        institution_id=institution_id,
        iddocente=iddocente,
        task_type=str(alert.get("kind") or "alerta"),
        title=str(alert.get("title") or "Alerta"),
        reason=str(alert.get("reason") or ""),
        status="sugerida",
        priority=int(alert.get("priority") or 50),
        due_date=due,
        impact="pedagogico",
        source_type=str(alert.get("source") or "regla"),
        source_ref=str(alert.get("source_version") or ""),
        evidence=alert.get("evidence") or {},
        steps=[],
        result={},
        dedup_key=f"alert:{alert.get('kind')}:{period_id or 'all'}",
    )


def _light_day_context(
    db: Session, *, iddocente: int, institution_id: str,
    period_id: Optional[int], today: date, threshold: float = 3.0,
    loads: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Contexto rápido para Mi día.

    Evita ``build_context(refresh_recommendations=True)`` y
    ``strategy_report`` / ``missing_notes_summary``, que en planillas
    grandes (p. ej. Esther) bloquean el event loop y hacen timeout del proxy.
    """
    from app.copilot.proactive import list_recommendations

    period = copilot_agent.resolve_teacher_period(db, iddocente, period_id)
    pid = int(period["id"]) if period else period_id
    subjects = loads if loads is not None else copilot_repo.teacher_subjects(db, iddocente)

    from app.teacher_agent import pending as ta_pending

    # ``None`` = «no se pudo calcular» (nunca un 0 falso).
    pending_count: Optional[int] = 0
    pending_students: Optional[int] = 0
    pending_rows: List[Dict[str, Any]] = []
    at_risk: List[Dict[str, Any]] = []
    # Distingue «la condición ya no se cumple» de «la consulta de origen falló»:
    # un error transitorio no debe cerrar prioridades abiertas con nota falsa.
    errors = {"pending": False, "risk": False, "low_notes": False, "alerts": False}
    try:
        # Fuente única (misma que Seguimiento y el detalle del estudiante).
        canonical = ta_pending.pending_rows(
            db, iddocente=iddocente, today=today, period_id=pid, raise_errors=True,
        )
        pending_rows = ta_pending.by_activity(canonical)
        pending_count = len(canonical)
        pending_students = len({int(r["sid"]) for r in canonical})
    except Exception as exc:  # noqa: BLE001 — degradar tarjeta, no tumbar /day
        errors["pending"] = True
        pending_count = pending_students = None
        logger.warning("day pending stats failed: %s", exc)

    at_risk_count: Optional[int] = 0
    low_notes_count: Optional[int] = 0
    try:
        at_risk = copilot_repo.students_below_threshold(
            db, iddocente, threshold=threshold, period_id=pid, raise_errors=True,
        ) or []
        at_risk_count = len(at_risk)
    except Exception as exc:  # noqa: BLE001
        errors["risk"] = True
        at_risk_count = None
        logger.warning("day risk stats failed: %s", exc)
    try:
        low = copilot_repo.low_grade_summary(
            db, iddocente, period_id=pid, threshold=threshold, raise_errors=True,
        )
        low_notes_count = int(
            (low or {}).get("estudiantes_con_nota_baja")
            or (low or {}).get("count")
            or 0
        )
    except Exception as exc:  # noqa: BLE001
        errors["low_notes"] = True
        low_notes_count = None
        logger.warning("day low-notes stats failed: %s", exc)

    alerts: List[Dict[str, Any]] = []
    try:
        recos = list_recommendations(
            db,
            iddocente=iddocente,
            institution_id=institution_id,
            period_id=pid,
        )
        alerts = list(recos.get("recommendations") or [])[:8]
    except Exception as exc:  # noqa: BLE001
        errors["alerts"] = True
        logger.warning("day recommendations failed: %s", exc)

    return {
        "periodo": {
            "id": pid,
            "nombre": period.get("nombre") if period else None,
            "definitivo": bool(period.get("definitivo")) if period else None,
        },
        "asignaturas": sorted(
            {str(s.get("asignatura")) for s in subjects if s.get("asignatura")}
        ),
        "grupos": sorted(
            {
                f"{s.get('grado')} {s.get('grupo')}".strip()
                for s in subjects
                if s.get("grado") or s.get("grupo")
            }
        ),
        "institucion": {"id": institution_id, "limites": []},
        "alertas": {"items": alerts},
        "_raw": {
            "pending_rows": pending_rows, "at_risk": at_risk,
            "pending_students": pending_students, "period": period, "subjects": subjects, "errors": errors,
        },
        "ultimo_periodo_vigente": {
            "at_risk": {"count": at_risk_count},
            "low_notes": {"estudiantes_con_nota_baja": low_notes_count},
            "pending": {"count": pending_count},
        },
    }


def build_day(
    db: Session, *, iddocente: int, institution_id: str, db_url: str,
    period_id: Optional[int] = None, now: Optional[date] = None,
) -> Dict[str, Any]:
    today = now or local_today()
    policy = resolve_sie_policy(db, institution_id)
    threshold = float(policy["threshold"])
    from app.teacher_agent import context as ta_ctx

    loads = ta_ctx.teacher_loads(db, iddocente)
    ctx = _light_day_context(
        db,
        iddocente=iddocente,
        institution_id=institution_id,
        period_id=period_id,
        today=today,
        threshold=threshold,
        loads=loads,
    )
    pid = (ctx.get("periodo") or {}).get("id") or period_id
    raw = ctx.get("_raw") or {}

    appointments_rows = (
        db.query(TaAppointment)
        .filter(
            TaAppointment.institution_id == institution_id,
            TaAppointment.iddocente == iddocente,
            TaAppointment.status.in_(["borrador", "propuesta"]),
        )
        .all()
    )
    appointments_pending = len(appointments_rows)
    evidence_rows = (
        db.query(TaEvidence)
        .filter(
            TaEvidence.institution_id == institution_id,
            TaEvidence.iddocente == iddocente,
            TaEvidence.status.in_(EVIDENCE_TO_REVIEW),
        )
        .all()
    )
    evidence_pending = len(evidence_rows)
    low_ok = True
    try:
        low_activities = ta_prio.low_notes_by_activity(
            db, iddocente, pid, threshold, raise_errors=True
        )
    except Exception as exc:  # noqa: BLE001 — no cerrar prioridades por un fallo transitorio
        logger.warning("day low notes failed: %s", exc)
        low_activities = []
        low_ok = False
        raw.setdefault("errors", {})["low_notes"] = True

    # --- Prioridades nativas a partir de datos reales (idempotentes) ---
    candidates = ta_prio.compute_native_candidates(
        today=today,
        period=raw.get("period") or ta_prio.period_row(db, pid),
        threshold=threshold,
        threshold_source=(
            "SIE vigente" if policy.get("source") != "default"
            else "referencia local provisional; sin regla SIE cargada"
        ),
        at_risk=raw.get("at_risk") or [],
        pending_rows=raw.get("pending_rows") or [],
        low_activities=low_activities,
        appointments_pending=[
            {"cita": a.id, "estudiante": a.student_ref, "motivo": a.reason,
             "estado": a.status}
            for a in appointments_rows
        ],
        evidence_pending=[
            {"evidencia": e.id, "competencia": e.competence,
             "contribucion": e.contribution, "estado": e.status}
            for e in evidence_rows
        ],
    )
    active_keys = set()
    for cand in candidates:
        active_keys.add(cand["dedup_key"])
        _upsert_task(
            db, institution_id=institution_id, iddocente=iddocente,
            status="sugerida", result={}, **cand,
        )
    # Si una consulta de origen falló no se sabe si la condición sigue vigente:
    # se omite su retiro en vez de cerrarla con una nota falsa.
    raw_errors = raw.get("errors") or {}
    skip_kinds = set()
    if raw_errors.get("pending"):
        skip_kinds.add("registros_pendientes")
    if raw_errors.get("risk"):
        skip_kinds.add("riesgo_academico")
    if not low_ok:
        skip_kinds.add("notas_bajas")
    ta_prio.retire_stale_native(
        db, tasks_model=TaTask, institution_id=institution_id,
        iddocente=iddocente, period_id=pid, active_keys=active_keys,
        skip_kinds=skip_kinds,
    )

    # Alertas guardadas por el copilot que NO se calculan de forma nativa.
    for alert in (ctx.get("alertas") or {}).get("items") or []:
        if str(alert.get("kind")) in ta_prio.SUPERSEDED_ALERT_KINDS:
            continue
        _task_from_alert(
            db, institution_id=institution_id, iddocente=iddocente,
            period_id=pid, alert=alert,
        )
    # Las alertas reemplazadas por prioridades nativas se retiran para no
    # duplicar la misma prioridad en Mi día tras la actualización.
    ta_prio.retire_superseded_alerts(
        db, tasks_model=TaTask, institution_id=institution_id, iddocente=iddocente,
        period_id=pid, kinds=ta_prio.SUPERSEDED_ALERT_KINDS,
    )

    # POA tasks as priorities
    poa_rows = (
        db.query(TaPoaTask)
        .filter(
            TaPoaTask.institution_id == institution_id,
            TaPoaTask.iddocente == iddocente,
            TaPoaTask.status.notin_(["cerrada"]),
        )
        .all()
    )
    for poa in poa_rows:
        _upsert_task(
            db,
            institution_id=institution_id,
            iddocente=iddocente,
            task_type="poa",
            title=poa.title,
            reason=poa.goal or "Compromiso asignado en el POA.",
            status="sugerida" if poa.status == "pendiente" else "en_preparacion",
            priority=70 if poa.due_date and poa.due_date <= today + timedelta(days=3) else 55,
            due_date=poa.due_date,
            impact="institucional",
            source_type="poa",
            source_ref=f"POA-{poa.id}",
            evidence={"goal": poa.goal, "steps": poa.steps, "poa_id": poa.id,
                      "responsable": poa.responsible},
            steps=poa.steps or [],
            result={},
            dedup_key=f"poa:{poa.id}",
        )

    # Activas, del periodo en pantalla y no pospuestas.
    tasks = (
        db.query(TaTask)
        .filter(
            TaTask.institution_id == institution_id,
            TaTask.iddocente == iddocente,
            TaTask.status.notin_(["cerrada", "descartada"]),
        )
        .all()
    )
    now_dt = _now()
    snoozed = 0
    visible: List[TaTask] = []
    for t in tasks:
        t_period = (t.evidence or {}).get("period_id")
        if t_period is not None and pid is not None and int(t_period) != int(pid):
            continue
        remind = t.remind_at
        if remind is not None and remind.tzinfo is None:
            remind = remind.replace(tzinfo=timezone.utc)
        if remind is not None and remind > now_dt:
            snoozed += 1
            continue
        visible.append(t)
    visible.sort(key=lambda t: ta_prio.sort_key(t, today))
    priorities = [_task_out(t, today) for t in visible[:3]]
    priorities_more = max(0, len(visible) - len(priorities))

    poa_pending = (
        db.query(TaPoaTask)
        .filter(
            TaPoaTask.institution_id == institution_id,
            TaPoaTask.iddocente == iddocente,
            TaPoaTask.status.notin_(["cerrada", "al_dia"]),
        )
        .count()
    )

    subjects = loads
    cargas = []
    seen_loads = set()
    for subject in subjects:
        asignatura = str(subject.get("asignatura") or "").strip()
        grado = str(subject.get("grado") or "").strip()
        grupo = str(subject.get("grupo") or "").strip()
        curso = f"{grado} {grupo}".strip()
        key = (asignatura.lower(), curso.lower())
        if not asignatura or key in seen_loads:
            continue
        seen_loads.add(key)
        cargas.append(
            {
                "id_grado_asignatura": subject.get("id_grado_asignatura"),
                "asignatura": asignatura,
                "grado": grado,
                "grupo": grupo,
                "curso": curso,
                "label": f"{asignatura} · {curso}",
            }
        )

    from app.teacher_agent import day_extras as ta_day
    from app.teacher_agent import followup as ta_follow

    drafts = ta_day.day_drafts(db, institution_id=institution_id, iddocente=iddocente)
    selectors = ta_ctx.build_selectors(
        db, iddocente=iddocente, today=today, selected_period_id=pid, loads=loads,
    )
    profile = ta_ctx.teacher_profile(db, iddocente)
    # Mismo conjunto canónico que ya calculó el contexto (no se consulta de nuevo).
    pending_students = raw.get("pending_students")
    last_records = ta_follow._last_update(
        db, iddocente=iddocente, period_id=pid, grupo_id=None, asig_id=None,
    )
    day_errors = {k: bool(v) for k, v in (raw.get("errors") or {}).items()}
    return {
        "date": today.isoformat(),
        "date_label": ta_ctx.date_label(today),
        "teacher": profile,
        "greeting": profile["saludo"],
        "context": {
            "periodo": ctx.get("periodo"),
            "asignaturas": ctx.get("asignaturas") or [],
            "grupos": ctx.get("grupos") or [],
            "cargas": cargas,
            "limites": (ctx.get("institucion") or {}).get("limites") or [],
            "selectores": selectors,
        },
        "priorities": priorities,
        "priorities_more": priorities_more,
        "cards": ta_day.permanent_cards(
            ctx, poa_pending=poa_pending, appointments_pending=appointments_pending,
            evidence_pending=evidence_pending, pending_data_students=pending_students,
            drafts=drafts, errors=day_errors,
        ),
        "agenda_hoy": ta_day.agenda_today(
            db, institution_id=institution_id, iddocente=iddocente, today=today,
            drafts=drafts,
        ),
        "planeacion_evidencias": ta_day.planning_block(
            db, institution_id=institution_id, iddocente=iddocente,
        ),
        "sie": {"umbral": threshold, "fuente_umbral": policy["source"]},
        "counts": {
            "priorities": len(priorities),
            "priorities_more": priorities_more,
            "pospuestas": snoozed,
            "poa_pendientes": poa_pending,
            "citas_por_confirmar": appointments_pending,
            "evidencias_por_revisar": evidence_pending,
        },
        "generated_at": _now().isoformat(),
        # Corte real de la planilla (última nota registrada), distinto de la hora
        # en que se generó el resumen.
        "records_updated_at": ta_ctx.utc_iso(last_records),
        "records_updated_label": (
            f"{ta_ctx.date_label(_local_date(last_records))}, {ta_ctx.local_time_label(last_records)}"
            if last_records else None
        ),
        # True = esa fuente falló y su dato se omite (no es un 0).
        "errors": day_errors,
        "partial": any(day_errors.values()),
    }


# Estados de una tarea (diseño §10): sugerida -> en_preparacion -> en_revision ->
# aprobada -> ejecutada -> cerrada. «descartada» = el docente dijo «No corresponde».


def task_action(
    db: Session, *, task: TaTask, action: str, actor: str, note: Optional[str] = None,
) -> Dict[str, Any]:
    action = (action or "").strip().lower()
    if action not in TASK_ACTIONS:
        raise ValueError(f"Acción inválida. Usa: {sorted(TASK_ACTIONS)}")
    if action == "por_que":
        ev = task.evidence or {}
        return {
            "task": _task_out(task),
            "why": {
                "text": task.reason,
                "source": {"type": task.source_type, "ref": task.source_ref},
                "origin": {
                    "label": SOURCE_LABELS.get(task.source_type or "", task.source_type),
                    "ref": task.source_ref,
                    "items": ev.get("items") or [],
                    "period": ev.get("period"),
                },
                "evidence": task.evidence,
                "created_at": task.created_at.isoformat() if task.created_at else None,
                "updated_at": task.updated_at.isoformat() if task.updated_at else None,
                "actor": actor,
                "can_dismiss": True,
            },
        }
    if task.status in {"cerrada", "descartada"}:
        raise ValueError("Esta prioridad ya está cerrada; no admite más acciones.")
    if action == "hacer_ahora":
        # No se retrocede una tarea que ya avanzó (en revisión, aprobada, ejecutada).
        if task.status == "sugerida":
            task.status = "en_preparacion"
        db.flush()
        return {
            "task": _task_out(task),
            "next": {**ta_prio.next_target(task.task_type), "task_id": task.id},
        }
    if action == "recordarme":
        task.remind_at = _now() + timedelta(days=1)
        db.flush()
        return {"task": _task_out(task), "remind_at": task.remind_at.isoformat()}
    if action in {"ya_lo_resolvi", "no_corresponde"}:
        if not (note or "").strip():
            raise ValueError("Esta acción requiere un motivo o evidencia.")
        task.status = "cerrada" if action == "ya_lo_resolvi" else "descartada"
        task.resolution_note = note
        # Se recuerda cuántos casos había al cerrar: solo reaparece si empeora.
        task.result = {**(task.result or {}),
                       "closed_metric": (task.evidence or {}).get("metric"),
                       "closed_ids": (task.evidence or {}).get("ids"),
                       "closed_by": actor, "closed_at": _now().isoformat()}
        db.flush()
        return {"task": _task_out(task)}
    return {"task": _task_out(task)}


# ============================ flujo guiado ============================

GUIDED_STEPS: Dict[int, Dict[str, Any]] = {
    1: {
        "key": "contexto",
        "question": (
            "Revisa el contexto de la clase: curso o grupo, área, tema y duración. "
            "Si algo no cuadra, cámbialo antes de continuar."
        ),
        "options": [
            {"id": "confirmar", "label": "Confirmar y continuar"},
        ],
        "editable_context": True,
    },
    2: {
        "key": "proposito",
        "question": "¿Qué propósito observable quieres lograr?",
        "options": [
            {"id": "comprender", "label": "Comprender y explicar"},
            {"id": "resolver", "label": "Resolver problemas"},
            {"id": "aplicar", "label": "Aplicar en contexto"},
        ],
    },
    3: {
        "key": "secuencia",
        "question": "¿Cómo quieres organizar la práctica?",
        "options": [
            {"id": "practica_guiada", "label": "Más práctica guiada"},
            {"id": "ejemplos", "label": "Más ejemplos resueltos"},
            {"id": "aplicacion", "label": "Más aplicación"},
        ],
    },
    4: {
        "key": "apoyos",
        "question": "¿Qué apoyos necesita el grupo?",
        "options": [
            {"id": "visual", "label": "Apoyo visual"},
            {"id": "lectura", "label": "Lectura accesible"},
            {"id": "reto", "label": "Reto adicional"},
        ],
    },
    5: {
        "key": "evaluacion",
        "question": "¿Con qué instrumento vas a evaluar?",
        "options": [
            {"id": "rubrica", "label": "Rúbrica"},
            {"id": "lista", "label": "Lista de cotejo"},
        ],
    },
}


def _normalize_class_context(raw: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    data = dict(raw or {})
    duracion = data.get("duracion_min") or data.get("duracion") or 90
    try:
        duracion = max(15, min(240, int(duracion)))
    except (TypeError, ValueError):
        duracion = 90
    curso = (data.get("curso") or data.get("grado") or "").strip() or "mi grupo"
    area = (data.get("area") or data.get("asignatura") or "").strip() or ""
    tema = (
        (data.get("tema") or data.get("tema_priorizado") or "").strip()
        or "la próxima clase"
    )
    out = {
        "curso": curso,
        "area": area,
        "tema": tema,
        "duracion_min": duracion,
        "task_id": data.get("task_id"),
        # Alineados con los campos editables; evita valores viejos de grado/asignatura.
        "grado": curso,
        "asignatura": area,
    }
    if data.get("period_id") is not None:
        out["period_id"] = data.get("period_id")
    if data.get("id_grado_asignatura") is not None:
        out["id_grado_asignatura"] = data.get("id_grado_asignatura")
    return out


def _context_summary(context: Dict[str, Any]) -> str:
    ctx = _normalize_class_context(context)
    area = ctx["area"] or "área por definir"
    return (
        f"{ctx['curso']} · {area} · {ctx['tema']} · {ctx['duracion_min']} min"
    )


def _guided_question(step: int, context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    spec = GUIDED_STEPS.get(step) or {}
    ctx = _normalize_class_context(context)
    out = {
        "step": step,
        "question": spec.get("question", ""),
        "options": list(spec.get("options") or []),
        "one_question_at_a_time": True,
        "editable_context": bool(spec.get("editable_context")),
        "context": ctx,
        "context_summary": _context_summary(ctx),
    }
    return out


def start_prepare_class(
    db: Session, *, iddocente: int, institution_id: str, context: Dict[str, Any],
) -> Dict[str, Any]:
    normalized = _normalize_class_context(context)
    # Conserva period_id si viene del día del docente.
    if context and context.get("period_id") is not None:
        normalized["period_id"] = context.get("period_id")
    session = TaSession(
        institution_id=institution_id,
        iddocente=iddocente,
        context=normalized,
        state={"flow": "prepare_class", "step": 1, "answers": dict(normalized)},
    )
    db.add(session)
    db.flush()
    q = _guided_question(1, normalized)
    _add_message(
        db, session.id, "assistant",
        f"{q['question']}\n\nPropuesta actual: {q['context_summary']}",
        q["options"],
    )
    return {
        "session_id": session.id,
        "flow": "prepare_class",
        "context": normalized,
        "context_summary": q["context_summary"],
        "step": q,
    }


def answer_guided(
    db: Session, *, session: TaSession, answer: str, option_id: Optional[str],
    note: Optional[str], idempotency_key: Optional[str],
    context_update: Optional[Dict[str, Any]] = None,
    expected_step: Optional[int] = None,
) -> Dict[str, Any]:
    state = dict(session.state or {})
    if state.get("flow") != "prepare_class":
        raise ValueError("La sesión no tiene un flujo de preparación activo.")
    # Reintento o doble clic tras terminar: devuelve el borrador ya creado, no otro.
    if state.get("completed") and state.get("draft_id"):
        existing = db.get(TaDraft, int(state["draft_id"]))
        if existing is not None:
            return {
                "session_id": session.id, "completed": True, "repeated": True,
                "context": _normalize_class_context(session.context),
                "context_summary": _context_summary(session.context or {}),
                "step": {"step": 6, "question": "Revisa y aplica.", "options": [
                    {"id": "editar", "label": "Editar"},
                    {"id": "aplicar", "label": "Revisar y guardar"}]},
                "draft": draft_out(existing),
            }
    step = int(state.get("step") or 1)
    # El paso que llegó ya fue respondido (reintento): no avanza otra vez.
    if expected_step is not None and int(expected_step) != step:
        q = _guided_question(step, session.context)
        return {
            "session_id": session.id, "completed": False, "repeated": True,
            "step": q, "answers": dict(state.get("answers") or {}),
            "context": _normalize_class_context(session.context),
            "context_summary": _context_summary(session.context or {}),
        }
    answers = dict(state.get("answers") or {})
    spec = GUIDED_STEPS.get(step) or {}
    key = spec.get("key")
    if key:
        answers[key] = option_id or answer
    if note:
        answers.setdefault("notas", []).append(note)

    # Paso 1: el docente confirma o corrige curso, área, tema y duración.
    if step == 1:
        merged = dict(session.context or {})
        if context_update:
            merged.update({
                k: v for k, v in context_update.items()
                if v is not None and str(v).strip() != ""
            })
        normalized = _normalize_class_context(merged)
        session.context = normalized
        answers.update(normalized)

    if step >= 5:
        draft = _create_sequence_draft(
            db, iddocente=session.iddocente, institution_id=session.institution_id,
            context=session.context or {}, answers=answers,
        )
        session.state = {
            "flow": "prepare_class", "step": 6, "answers": answers,
            "draft_id": draft.id, "completed": True,
        }
        db.flush()
        _add_message(
            db, session.id, "assistant",
            "Preparé la secuencia y la guía. Revisa las versiones docente y estudiante.",
            [{"id": "editar", "label": "Editar"}, {"id": "aplicar", "label": "Revisar y guardar"}],
            evidence={"draft_id": draft.id},
        )
        return {
            "session_id": session.id,
            "completed": True,
            "context": _normalize_class_context(session.context),
            "context_summary": _context_summary(session.context or {}),
            "step": {
                "step": 6,
                "question": "Revisa y aplica.",
                "options": [
                    {"id": "editar", "label": "Editar"},
                    {"id": "aplicar", "label": "Revisar y guardar"},
                ],
            },
            "draft": draft_out(draft),
        }

    next_step = step + 1
    session.state = {"flow": "prepare_class", "step": next_step, "answers": answers}
    db.flush()
    q = _guided_question(next_step, session.context)
    _add_message(db, session.id, "assistant", q["question"], q["options"])
    return {
        "session_id": session.id,
        "completed": False,
        "step": q,
        "answers": answers,
        "context": _normalize_class_context(session.context),
        "context_summary": _context_summary(session.context or {}),
    }


# ============================ borradores ============================

def _malla_source(db: Session, institution_id: str) -> List[Dict[str, Any]]:
    refs: List[Dict[str, Any]] = []
    for doc_type in ("malla", "sie", "pei", "calendario"):
        doc = copilot_repo.active_doc(db, institution_id, doc_type)
        if doc is not None:
            refs.append({
                "type": doc_type, "name": doc.name, "version": doc.version,
            })
    return refs


def _create_sequence_draft(
    db: Session, *, iddocente: int, institution_id: str,
    context: Dict[str, Any], answers: Dict[str, Any],
) -> TaDraft:
    from app.teacher_agent.class_prep import (
        build_class_evidence_pack,
        generate_sequence_content,
    )

    pack_context = dict(context or {})
    if not pack_context.get("period_id") and answers.get("period_id"):
        pack_context["period_id"] = answers.get("period_id")

    pack = build_class_evidence_pack(
        db,
        iddocente=iddocente,
        institution_id=institution_id,
        context=pack_context,
        answers=answers or {},
    )
    generated = generate_sequence_content(pack)
    resolved = pack.get("resolved") or {}
    doc_sources = _malla_source(db, institution_id)
    sources = list(pack.get("sources") or []) + doc_sources
    limits = list(pack.get("limits") or [])
    if not doc_sources and not any(s.get("type") == "malla" for s in sources):
        limits.append("Pendiente de contrastar con la malla institucional.")

    content = {
        "title": generated.get("title") or f"Secuencia didáctica: {resolved.get('tema')}",
        "context": {
            "curso": resolved.get("curso") or pack_context.get("curso"),
            "area": resolved.get("area") or pack_context.get("area"),
            "tema": resolved.get("tema") or pack_context.get("tema"),
            "duracion_min": resolved.get("duracion_min") or pack_context.get("duracion_min"),
            "period_id": resolved.get("period_id"),
            "id_grado_asignatura": resolved.get("id_grado_asignatura"),
            "matched_loads": resolved.get("matched_loads") or [],
        },
        "purpose": generated.get("purpose"),
        "success_criteria": generated.get("success_criteria") or [],
        "sequence": generated.get("sequence") or [],
        "supports": generated.get("supports"),
        "practice": generated.get("practice"),
        "evaluation": generated.get("evaluation") or {},
        "teacher_notes": generated.get("teacher_notes") or [],
        "student_version": generated.get("student_version") or {},
        "evidence_pack": {
            "logros": pack.get("logros") or [],
            "evidencias": pack.get("evidencias") or [],
            "desempeno": pack.get("desempeno") or {},
            "actividades_recientes": pack.get("actividades_recientes") or [],
            "malla_temas": pack.get("malla_temas") or [],
            "preferences": pack.get("preferences") or {},
        },
        "generation": generated.get("generation") or {},
        "sources": sources,
        "limits": limits,
    }
    task_id = pack_context.get("task_id")
    draft = TaDraft(
        institution_id=institution_id,
        iddocente=iddocente,
        task_id=int(task_id) if task_id else None,
        kind="secuencia",
        title=content["title"],
        content=content,
        source_refs=sources,
        version=1,
        audience="docente",
        status="borrador",
    )
    db.add(draft)
    db.flush()
    return draft


def draft_out(draft: TaDraft) -> Dict[str, Any]:
    from app.teacher_agent.class_prep import data_summary as class_data_summary

    content = draft.content or {}
    return {
        "id": draft.id,
        "kind": draft.kind,
        "title": draft.title,
        "status": draft.status,
        "version": draft.version,
        "audience": draft.audience,
        "content": content,
        "teacher_version": content,
        "student_version": content.get("student_version") or {},
        "sources": draft.source_refs or [],
        "limits": content.get("limits") or [],
        "data_summary": class_data_summary(draft.source_refs or []),
        "verification": draft.verification or {},
    }


def get_draft(db: Session, draft_id: int, institution_id: str, audience: str = "docente") -> Dict[str, Any]:
    draft = db.get(TaDraft, draft_id)
    if draft is None or draft.institution_id != institution_id:
        raise ValueError("Borrador no encontrado")
    out = draft_out(draft)
    if audience == "estudiante":
        out["content"] = out["student_version"]
        out["teacher_version"] = {}
    return out


def draft_action(
    db: Session, *, draft: TaDraft, action: str, payload: Dict[str, Any],
) -> Dict[str, Any]:
    from app.teacher_agent.class_prep import revise_sequence_content

    if draft.status in {"aprobado", "ejecutado"}:
        raise ValueError("El borrador ya está guardado: crea una nueva versión para editarlo.")
    content = dict(draft.content or {})
    action = (action or "").strip().lower()
    payload = payload or {}

    if action in {"more_short", "mas_corto"}:
        content = revise_sequence_content(
            content,
            kind="edit",
            payload={
                "instruction": (
                    "Acorta cada momento: «decir» en máximo 3 oraciones y "
                    "deja solo el problema esencial."
                ),
            },
        )
    elif action in {"with_drawings", "add_visual", "apoyo_visual"}:
        content = revise_sequence_content(content, kind="add_visual", payload=payload)
    elif action in {"no_internet", "adaptar_imprimir", "print"}:
        content = revise_sequence_content(
            content, kind="adaptar_imprimir", payload=payload
        )
    elif action in {"change_difficulty", "cambiar_dificultad"}:
        content = revise_sequence_content(
            content,
            kind="change_difficulty",
            payload={
                **payload,
                "difficulty": payload.get("difficulty") or "adaptada",
            },
        )
    elif action == "edit":
        # Secuencia/campos explícitos o instrucción en lenguaje natural.
        content = revise_sequence_content(content, kind="edit", payload=payload)
        if payload.get("title"):
            draft.title = str(payload["title"])
    else:
        raise ValueError(f"Acción de borrador inválida: {action}")

    if content.get("title"):
        draft.title = str(content["title"])
    # Conserva evidencia/contexto institucional aunque la revisión reescriba el guion.
    draft.content = content
    draft.version = int(draft.version or 1) + 1
    # El contenido cambió: la verificación anterior ya no vale.
    draft.verification = {}
    if draft.status == "en_revision":
        draft.status = "borrador"
    db.flush()
    return draft_out(draft)


def apply_draft(
    db: Session, *, draft: TaDraft, approve: bool, note: Optional[str],
) -> Dict[str, Any]:
    if draft.status == "ejecutado":
        raise ValueError("Esta clase ya está registrada como trabajada; no se puede volver a «preparada».")
    verification = verify_draft(
        db, draft=draft, institution_id=draft.institution_id
    )
    if draft.status == "aprobado" and approve:
        return {  # reintento: ya estaba guardado
            "draft": draft_out(draft), "verification": verification,
            "status": "aprobado", "note": note, "repeated": True,
        }
    if not approve:
        return {
            "draft": draft_out(draft),
            "verification": verification,
            "status": "requiere_aprobacion",
            "message": "El docente debe aprobar esta vista previa para guardarla.",
        }
    if verification.get("blocking") and not (note or "").strip():
        raise ValueError(
            "La verificación encontró bloqueos. Corrige el borrador o registra "
            "un motivo de excepción en la nota."
        )
    draft.status = "aprobado"
    if draft.task_id:
        task = db.get(TaTask, draft.task_id)
        if task:
            task.status = "aprobada"
            task.result = {"draft_id": draft.id}
    if note:
        content = dict(draft.content or {})
        content["approval_note"] = note
        draft.content = content
    db.flush()
    return {
        "draft": draft_out(draft), "verification": verification,
        "status": "aprobado", "note": note,
    }


def register_execution(
    db: Session, *, draft: TaDraft, note: Optional[str],
) -> Dict[str, Any]:
    if draft.status == "ejecutado":  # reintento idempotente
        return {"draft": draft_out(draft), "status": "ejecutado", "repeated": True}
    if draft.status != "aprobado":
        raise ValueError(
            "Primero revisa y guarda el borrador: solo una clase preparada y guardada "
            "puede registrarse como trabajada."
        )
    if not (note or "").strip():
        raise ValueError("Registrar la aplicación requiere una nota de ejecución.")
    draft.status = "ejecutado"
    content = dict(draft.content or {})
    content["execution"] = {"note": note, "registered_at": _now().isoformat()}
    draft.content = content
    if draft.task_id:
        task = db.get(TaTask, draft.task_id)
        if task is not None:
            task.status = "ejecutada"
            task.result = {"draft_id": draft.id, "executed": True}
    db.flush()
    return {"draft": draft_out(draft), "status": "ejecutado"}


# ============================ evidencias ============================

def _evidence_out(row: TaEvidence) -> Dict[str, Any]:
    return {
        "id": row.id,
        "competence": row.competence,
        "contribution": row.contribution,
        "criterion": row.criterion,
        "description": row.description,
        "source_activity": row.source_activity,
        "file_ref": row.file_ref,
        "author": row.author,
        "version": row.version,
        "access_level": row.access_level,
        "observed_result": row.observed_result,
        "kind": row.kind,
        "competency_type": row.competency_type,
        "criterion_refs": row.criterion_refs or [],
        "evidence_date": row.evidence_date.isoformat() if row.evidence_date else None,
        "cut": row.cut,
        "plan_id": row.plan_id,
        "support_type": row.support_type,
        "source_ref": row.source_ref,
        "status": row.status,
        "reviewer": row.reviewer,
        "observations": row.observations,
        "reviewed_at": _naive_utc(row.reviewed_at).isoformat() if row.reviewed_at else None,
        "created_at": _naive_utc(row.created_at).isoformat() if row.created_at else None,
    }


def create_evidence(db: Session, *, institution_id: str, iddocente: int, **fields: Any) -> Dict[str, Any]:
    row = TaEvidence(institution_id=institution_id, iddocente=iddocente, **fields)
    db.add(row)
    db.flush()
    return _evidence_out(row)


def update_evidence(db: Session, *, row: TaEvidence, status: str, **fields: Any) -> Dict[str, Any]:
    status = (status or "").strip().lower()
    if status not in EVIDENCE_STATUSES:
        raise ValueError(f"Estado de evidencia inválido. Usa: {sorted(EVIDENCE_STATUSES)}")
    new_kind = (fields.get("kind") or row.kind or "trabajada").lower()
    if new_kind not in {"preparada", "trabajada", "aprendizaje"}:
        raise ValueError("Tipo de evidencia inválido. Usa: preparada, trabajada o aprendizaje.")
    if row.status == "validada" and status not in {"validada", "devuelta"}:
        raise ValueError("Una evidencia validada solo puede devolverse con observaciones.")
    if row.status == "devuelta" and status == "validada":
        raise ValueError("Una evidencia devuelta debe volver a vincularse o a revisión antes de validarse.")
    if status == "devuelta" and not (fields.get("observations") or row.observations):
        raise ValueError("Devolver una evidencia requiere indicar las observaciones.")
    if status == "validada" and not (fields.get("observations") or row.observations):
        raise ValueError("Validar una evidencia requiere observación o criterio verificado.")
    if new_kind == "aprendizaje" and status == "validada" and not (
        fields.get("observed_result") or row.observed_result
    ):
        raise ValueError("Una evidencia de aprendizaje requiere resultado observado.")
    if fields.get("plan_id") is not None:
        plan = db.get(TaPlan, fields["plan_id"])
        if (
            plan is None
            or plan.institution_id != row.institution_id
            or int(plan.iddocente) != int(row.iddocente)
        ):
            raise ValueError("El plan indicado no existe o no pertenece a este docente.")
    previous_status = row.status
    row.status = status
    row.kind = new_kind
    if status == "validada" or (status == "devuelta" and previous_status != "sugerida"):
        row.reviewed_at = _now()
    elif status == "devuelta":
        row.reviewed_at = None  # descartar una sugerencia propia no es una revisión
    elif status in {"vinculada", "por_revisar", "sugerida"}:
        row.reviewed_at = None
    for key in ("observations", "reviewer", "observed_result", "competency_type",
                "criterion_refs", "evidence_date", "cut", "plan_id"):
        if key in fields and fields[key] is not None:
            setattr(row, key, fields[key])
    db.flush()
    db.refresh(row)  # mismo valor (naive) que verá cualquier lectura posterior
    return _evidence_out(row)


def list_evidence(db: Session, *, institution_id: str, iddocente: int) -> List[Dict[str, Any]]:
    rows = (
        db.query(TaEvidence)
        .filter(TaEvidence.institution_id == institution_id, TaEvidence.iddocente == iddocente)
        .order_by(TaEvidence.created_at.desc())
        .all()
    )
    return [_evidence_out(r) for r in rows]


# ============================ agenda / familias ============================

def _proposed_slots(now: Optional[datetime] = None) -> List[str]:
    base = _local_date(now or _now())  # hora de Colombia, no UTC
    slots: List[str] = []
    day = base + timedelta(days=1)
    while len(slots) < 3:
        if day.weekday() < 5:
            for hour in ("07:00", "09:00", "11:00"):
                slots.append(f"{day.isoformat()} {hour}")
                if len(slots) >= 3:
                    break
        day += timedelta(days=1)
    return slots


def create_appointment(
    db: Session, *, institution_id: str, iddocente: int, student_ref: str,
    guardian: Optional[str], reason: str, duration_min: int, channel: str,
    guardian_authorized: bool = False,
) -> Dict[str, Any]:
    slots = _proposed_slots()
    message = (
        f"Estimado(a) {guardian or 'acudiente'}: le propongo una reunión de "
        f"{duration_min} minutos para hablar sobre {student_ref}. "
        f"Motivo: {reason}. Horarios propuestos: {', '.join(slots)}."
    )
    row = TaAppointment(
        institution_id=institution_id,
        iddocente=iddocente,
        student_ref=student_ref,
        guardian=guardian,
        reason=reason,
        duration_min=duration_min,
        proposed_slots=slots,
        status="propuesta",
        channel=channel,
        message=message,
        guardian_authorized=guardian_authorized,
    )
    db.add(row)
    db.flush()
    return {
        "id": row.id,
        "status": row.status,
        "proposed_slots": slots,
        "message": message,
        "guardian_authorized": guardian_authorized,
        "note": (
            "Horario propuesto; no está reservado hasta confirmación."
            + (" Verifica la autorización del acudiente antes del envío."
               if not guardian_authorized else "")
        ),
    }


def confirm_appointment(
    db: Session, *, row: TaAppointment, slot: str, approve: bool, channel: Optional[str],
    message: Optional[str],
) -> Dict[str, Any]:
    if not approve:
        raise ValueError("La cita no se confirma sin aprobación explícita.")
    if slot not in (row.proposed_slots or []):
        raise ValueError("El horario no está entre los propuestos.")
    row.status = "confirmada"
    row.selected_slot = slot
    row.channel = channel or row.channel
    if message:
        row.message = message
    db.flush()
    return {
        "id": row.id,
        "status": row.status,
        "selected_slot": row.selected_slot,
        "channel": row.channel,
        "guardian_authorized": bool(row.guardian_authorized),
        "note": (
            "Confirmación registrada en el sistema; el envío externo debe verificarse."
            + ("" if row.guardian_authorized
               else " Falta verificar que el acudiente esté autorizado.")
        ),
    }


def reschedule_appointment(
    db: Session, *, row: TaAppointment, slot: str, reason: Optional[str]
) -> Dict[str, Any]:
    row.status = "reprogramada"
    row.selected_slot = None
    row.proposed_slots = _proposed_slots() + [slot]
    row.reason = (row.reason or "") + (f" | Reprogramación: {reason}" if reason else "")
    db.flush()
    return {"id": row.id, "status": row.status, "proposed_slots": row.proposed_slots}


def list_appointments(db: Session, *, institution_id: str, iddocente: int) -> List[Dict[str, Any]]:
    rows = (
        db.query(TaAppointment)
        .filter(TaAppointment.institution_id == institution_id, TaAppointment.iddocente == iddocente)
        .order_by(TaAppointment.created_at.desc())
        .all()
    )
    return [
        {
            "id": r.id, "student_ref": r.student_ref, "guardian": r.guardian,
            "reason": r.reason, "status": r.status, "selected_slot": r.selected_slot,
            "proposed_slots": r.proposed_slots or [], "channel": r.channel,
            "message": r.message,
        }
        for r in rows
    ]


def create_agreement(
    db: Session, *, institution_id: str, iddocente: int, appointment_id: Optional[int],
    commitments: List[Dict[str, Any]], responsible: Optional[str], review_date: Optional[date],
) -> Dict[str, Any]:
    row = TaAgreement(
        institution_id=institution_id, appointment_id=appointment_id, iddocente=iddocente,
        commitments=commitments, responsible=responsible, review_date=review_date,
        status="borrador",
    )
    db.add(row)
    db.flush()
    return {
        "id": row.id, "status": row.status, "commitments": row.commitments,
        "responsible": row.responsible, "review_date": row.review_date.isoformat() if row.review_date else None,
        "note": "Borrador de acta; no inventa asistencia ni firmas.",
    }


def verify_agreement(db: Session, *, row: TaAgreement, verified: bool, note: Optional[str]) -> Dict[str, Any]:
    row.verified = verified
    row.status = "verificado" if verified else "borrador"
    if note:
        row.responsible = row.responsible or note
    db.flush()
    return {"id": row.id, "status": row.status, "verified": row.verified}


def coexistence_route(facts: str) -> Dict[str, Any]:
    text = (facts or "").lower()
    urgent = any(k in text for k in ("riesgo", "violencia", "agresión", "agresion", "arma", "suicidio"))
    return {
        "urgent": urgent,
        "route": (
            "Ruta urgente aprobada: informar de inmediato al contacto institucional y activar el protocolo."
            if urgent
            else "Ruta de acompañamiento: registrar hechos, consultar el manual de convivencia y citar al responsable."
        ),
        "responsible": "Coordinación de convivencia",
        "steps": [
            "Registrar hechos observables y fecha.",
            "Consultar el protocolo institucional vigente.",
            "Informar al responsable; no clasificar ni imponer medidas desde el agente.",
            "Hacer seguimiento y conservar evidencia.",
        ],
        "note": "La clasificación y las decisiones corresponden a los responsables institucionales.",
    }


# ============================ POA / administración ============================

def _poa_out(row: TaPoaTask) -> Dict[str, Any]:
    return {
        "id": row.id, "title": row.title, "goal": row.goal, "steps": row.steps,
        "responsible": row.responsible, "due_date": row.due_date.isoformat() if row.due_date else None,
        "status": row.status, "evidence": row.evidence, "approval_required": row.approval_required,
        "result": row.result,
    }


def create_poa_task(db: Session, *, institution_id: str, iddocente: int, **fields: Any) -> Dict[str, Any]:
    row = TaPoaTask(institution_id=institution_id, iddocente=iddocente, **fields)
    db.add(row)
    db.flush()
    return _poa_out(row)


def list_poa(db: Session, *, institution_id: str, iddocente: int) -> List[Dict[str, Any]]:
    rows = (
        db.query(TaPoaTask)
        .filter(TaPoaTask.institution_id == institution_id, TaPoaTask.iddocente == iddocente)
        .order_by(TaPoaTask.due_date.is_(None), TaPoaTask.due_date)
        .all()
    )
    return [_poa_out(r) for r in rows]


def poa_action(
    db: Session, *, row: TaPoaTask, action: str, payload: Dict[str, Any],
) -> Dict[str, Any]:
    action = (action or "").strip().lower()
    if action == "preparar_informe":
        row.result = {
            "draft": f"Informe de avance: {row.title}",
            "sections": ["Contexto", "Avances", "Evidencias", "Faltantes", "Siguiente paso"],
        }
        row.status = "requiere_revision"
    elif action == "preparar_reunion":
        row.result = {
            "agenda": ["Revisar avances", "Acuerdos", "Responsables", "Fecha de seguimiento"],
            "acta": "Borrador de acta sujeto a validación.",
        }
        row.status = "en_preparacion"
    elif action == "solicitar_recurso":
        row.result = {"request": payload.get("resource") or "Recurso educativo"}
        row.status = "pendiente"
    elif action == "formacion":
        row.result = {"training": payload.get("training") or "Acción de formación"}
    elif action == "entregar_documento":
        from app.copilot.models import InstitutionalTemplate
        from app.copilot.templates import fill_template

        tpl = db.get(InstitutionalTemplate, int(payload.get("template_id") or 0))
        if tpl is None or tpl.institution_id != row.institution_id:
            raise ValueError("Plantilla no encontrada")
        filled = fill_template(db, template=tpl, values=payload.get("values") or {}, output_name=None)
        delivery = TaDocumentDelivery(
            institution_id=row.institution_id, iddocente=row.iddocente,
            template_id=tpl.id, filename=filled["filename"], content=filled["content"],
            fields=payload.get("values") or {}, status="borrador",
        )
        db.add(delivery)
        db.flush()
        row.result = {"delivery_id": delivery.id, "filename": delivery.filename}
        row.status = "requiere_revision"
    else:
        raise ValueError(f"Acción POA inválida: {action}")
    db.flush()
    return {"poa": _poa_out(row), "result": row.result}


def return_delivery(
    db: Session, *, row: TaDocumentDelivery, observations: str,
) -> Dict[str, Any]:
    if not (observations or "").strip():
        raise ValueError("Devolver una entrega requiere observaciones.")
    row.status = "devuelto"
    row.verified_received = False
    row.observations = observations
    db.flush()
    return {"id": row.id, "status": row.status, "observations": observations}


def send_delivery(
    db: Session, *, row: TaDocumentDelivery, approve: bool, verified_received: bool,
    observations: Optional[str],
) -> Dict[str, Any]:
    if not approve:
        raise ValueError("El documento no se envía sin aprobación.")
    if not verified_received:
        raise ValueError("No se declara entrega exitosa sin verificación de recepción.")
    row.status = "entregado_verificado"
    row.verified_received = True
    row.observations = observations
    db.flush()
    return {"id": row.id, "status": row.status, "verified_received": True}


# ============================ chat con capacidades de Mao ============================

async def run_agent_chat(*, payload: Any, role: str) -> Dict[str, Any]:
    import os

    from openai import OpenAI

    client = OpenAI(
        api_key=(os.environ.get("API_KEY") or os.environ.get("OPENAI_API_KEY") or "")
    )
    return await copilot_agent.run_turn(
        client=client,
        db_url=payload.db_url,
        iddocente=payload.iddocente,
        institution_id=payload.institution_id or "default",
        message=payload.message,
        history=payload.conversation_history,
        period_id=payload.period_id,
        role=role,
        conversation_id=payload.conversation_id,
        refresh_recommendations=False,
    )


# ============================ verificación y fuentes ============================

def verify_draft(db: Session, *, draft: TaDraft, institution_id: str) -> Dict[str, Any]:
    return verify_draft_engine(db, draft=draft, institution_id=institution_id)


def sources_context(db: Session, *, institution_id: str) -> Dict[str, Any]:
    from app.copilot.models import InstitutionalTemplate

    docs = copilot_repo.list_active_docs(db, institution_id)
    rules = copilot_repo.active_rules(db, institution_id)
    templates = (
        db.query(InstitutionalTemplate)
        .filter(
            InstitutionalTemplate.institution_id == institution_id,
            InstitutionalTemplate.is_active.is_(True),
        )
        .all()
    )
    return {
        "documents": [
            {
                "type": d.doc_type, "name": d.name, "version": d.version,
                "approved_at": str(d.approved_at) if getattr(d, "approved_at", None) else None,
                "validity": getattr(d, "validity", None),
                "scope": getattr(d, "scope", None),
            }
            for d in docs
        ],
        "rules": [
            {"code": r.code, "name": r.name, "scope": r.scope,
             "severity": r.severity, "version": r.version}
            for r in rules
        ],
        "templates": [
            {"id": t.id, "name": t.name, "version": t.version, "filename": t.filename}
            for t in templates
        ],
        "note": (
            "El agente usa solo documentos activos. Si hay discrepancia entre "
            "versiones, la resolución corresponde al responsable institucional."
        ),
    }


# ============================ recordatorios y POA ============================

def build_reminders(
    db: Session, *, institution_id: str, iddocente: int, days: int = 3,
) -> Dict[str, Any]:
    from datetime import date, timedelta

    today = local_today()
    limit = today + timedelta(days=max(1, days))
    items: List[Dict[str, Any]] = []
    for task in (
        db.query(TaTask)
        .filter(
            TaTask.institution_id == institution_id,
            TaTask.iddocente == iddocente,
            TaTask.status.notin_(["cerrada", "descartada"]),
        )
        .all()
    ):
        if task.due_date and task.due_date <= limit:
            items.append({
                "kind": "tarea", "id": task.id, "title": task.title,
                "due": task.due_date.isoformat(), "priority": task.priority,
                "status": task.status,
            })
        elif task.remind_at and _local_date(task.remind_at) <= limit:
            items.append({
                "kind": "recordatorio", "id": task.id, "title": task.title,
                "due": _local_date(task.remind_at).isoformat(), "priority": task.priority,
                "status": task.status,
            })
    for poa in (
        db.query(TaPoaTask)
        .filter(
            TaPoaTask.institution_id == institution_id,
            TaPoaTask.iddocente == iddocente,
            TaPoaTask.status.notin_(["cerrada", "al_dia"]),
        )
        .all()
    ):
        if poa.due_date and poa.due_date <= limit:
            items.append({
                "kind": "poa", "id": poa.id, "title": poa.title,
                "due": poa.due_date.isoformat(), "priority": 70,
                "status": poa.status,
            })
    for appt in (
        db.query(TaAppointment)
        .filter(
            TaAppointment.institution_id == institution_id,
            TaAppointment.iddocente == iddocente,
            TaAppointment.status.in_(["propuesta", "confirmada", "reprogramada"]),
        )
        .all()
    ):
        slot = appt.selected_slot or (appt.proposed_slots or [None])[0]
        if slot and slot[:10] <= limit.isoformat():
            items.append({
                "kind": "cita", "id": appt.id, "title": f"Cita con {appt.guardian or appt.student_ref}",
                "due": slot, "priority": 65, "status": appt.status,
            })
    items.sort(key=lambda x: (x["due"], -int(x["priority"])))
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for item in items:
        grouped.setdefault(item["due"][:10], []).append(item)
    return {
        "window_days": days,
        "items": items,
        "grouped": grouped,
        "summary": (
            f"{len(items)} recordatorio(s) en los próximos {days} días. "
            "Se agrupan para no interrumpir; solo lo urgente se marca prioritario."
        ),
        "urgent": [i for i in items if i["due"] <= (today + timedelta(days=1)).isoformat()],
    }


def poa_summary(db: Session, *, institution_id: str, iddocente: int) -> Dict[str, Any]:
    rows = (
        db.query(TaPoaTask)
        .filter(TaPoaTask.institution_id == institution_id, TaPoaTask.iddocente == iddocente)
        .all()
    )
    buckets = {"al_dia": [], "pendiente": [], "requiere_revision": [], "sin_informacion": []}
    for row in rows:
        status = (row.status or "").lower()
        if status in {"cerrada", "al_dia"}:
            buckets["al_dia"].append(row)
        elif status == "requiere_revision":
            buckets["requiere_revision"].append(row)
        elif status in {"pendiente", "en_preparacion"}:
            buckets["pendiente"].append(row)
        else:
            buckets["sin_informacion"].append(row)
    return {
        "counts": {key: len(value) for key, value in buckets.items()},
        "tasks": [
            {
                "id": row.id, "title": row.title, "status": row.status,
                "due_date": row.due_date.isoformat() if row.due_date else None,
                "responsible": row.responsible, "approval_required": row.approval_required,
            }
            for row in rows
        ],
        "explanation": (
            "El cumplimiento compara compromisos aplicables con sus criterios y "
            "soportes; no mide calidad pedagógica por sí solo."
        ),
        "note": "Estados: al día, pendiente, requiere revisión y sin información.",
    }


# ============================ evidencias: tipos y matriz ============================

def _evidence_group_key(kind: str) -> str:
    return "funcional" if kind == "funcional" else "comportamental"


def evidence_matrix(
    db: Session, *, institution_id: str, iddocente: int,
    rows: Optional[List[TaEvidence]] = None,
) -> Dict[str, Any]:
    if rows is None:
        rows = (
            db.query(TaEvidence)
            .filter(TaEvidence.institution_id == institution_id, TaEvidence.iddocente == iddocente)
            .all()
        )
    groups: Dict[str, Dict[str, Any]] = {}
    for row in rows:
        gtype = row.competency_type or "funcional"
        group = groups.setdefault(gtype, {
            "competency_type": gtype,
            "competences": {},
            "total": 0,
            "by_status": {},
            "by_kind": {},
        })
        group["total"] += 1
        group["by_status"][row.status] = group["by_status"].get(row.status, 0) + 1
        group["by_kind"][row.kind or "trabajada"] = group["by_kind"].get(row.kind or "trabajada", 0) + 1
        comp = group["competences"].setdefault(
            row.competence or "Sin competencia",
            {"total": 0, "validated": 0, "kinds": {}, "criteria": []},
        )
        comp["total"] += 1
        if row.status == "validada":
            comp["validated"] += 1
        comp["kinds"][row.kind or "trabajada"] = comp["kinds"].get(row.kind or "trabajada", 0) + 1
        comp["criteria"].append(row.criterion)
    missing = []
    for gtype, group in groups.items():
        for name, comp in group["competences"].items():
            if comp["validated"] == 0:
                missing.append({
                    "competency_type": gtype, "competence": name,
                    "reason": "Sin evidencia validada.",
                })
            if "aprendizaje" not in comp["kinds"]:
                missing.append({
                    "competency_type": gtype, "competence": name,
                    "reason": "Falta evidencia de aprendizaje alcanzado.",
                })
    reviewed = sum(1 for r in rows if r.status in {"validada", "devuelta"})
    return {
        "groups": list(groups.values()),
        "missing": missing,
        "totals": {
            "evidences": len(rows),
            "reviewed": reviewed,
            "reviewed_pct": round(reviewed / len(rows) * 100, 1) if rows else 0.0,
        },
        "reference_weights": {
            "funcional": 70,
            "comportamental": 30,
            "note": "Pesos de referencia del Decreto 3782; no son un puntaje calculado.",
        },
        "note": (
            "El porcentaje revisado no es puntaje de desempeño. El evaluador "
            "conserva la valoración y la decisión final."
        ),
    }


# ============================ planes separados ============================

PLAN_KINDS = {"pdm": "Plan de mejoramiento del estudiante",
              "pdd": "Plan de desarrollo personal y profesional",
              "pmi": "Plan de mejoramiento institucional"}

_DEFAULT_SIE_THRESHOLD = 3.0


def _plan_out(row: TaPlan) -> Dict[str, Any]:
    return {
        "id": row.id, "kind": row.kind,
        "kind_label": PLAN_KINDS.get(row.kind, row.kind),
        "student_ref": row.student_ref, "title": row.title,
        "learning": row.learning, "starting_point": row.starting_point,
        "goal": row.goal, "activity": row.activity, "support": row.support,
        "responsible": row.responsible,
        "review_date": row.review_date.isoformat() if row.review_date else None,
        "expected_evidence": row.expected_evidence,
        "status": row.status, "result": row.result, "source": row.source,
        "updated_at": row.updated_at.isoformat() if getattr(row, "updated_at", None) else None,
        "created_at": row.created_at.isoformat() if getattr(row, "created_at", None) else None,
    }


def resolve_sie_policy(db: Session, institution_id: str) -> Dict[str, Any]:
    """Umbrales y lectura de nota vacía desde reglas SIE activas (no universales)."""
    rules = copilot_repo.active_rules(db, institution_id)
    threshold = _DEFAULT_SIE_THRESHOLD
    empty_as_zero = False
    source = "default"
    matched: List[Dict[str, Any]] = []
    threshold_keys = (
        "threshold", "passing_threshold", "min_grade", "nota_minima",
        "umbral", "low_threshold", "nota_aprobatoria",
    )
    empty_keys = (
        "empty_grade_as_zero", "nota_vacia_como_cero",
        "interpret_empty_as_zero", "empty_as_zero",
    )

    for rule in rules:
        cond = rule.condition if isinstance(rule.condition, dict) else {}
        exc = rule.exceptions if isinstance(rule.exceptions, dict) else {}
        hit: Dict[str, Any] = {
            "code": rule.code,
            "name": rule.name,
            "scope": rule.scope,
            "version": rule.version,
        }
        for key in threshold_keys:
            raw = cond.get(key)
            if raw is None:
                raw = exc.get(key)
            if raw is None:
                continue
            try:
                threshold = float(raw)
                source = f"sie:{rule.code}:v{rule.version}"
                hit["threshold"] = threshold
                hit["threshold_key"] = key
            except (TypeError, ValueError):
                continue
        for key in empty_keys:
            if key in cond:
                empty_as_zero = bool(cond[key])
                source = f"sie:{rule.code}:v{rule.version}"
                hit["empty_grade_as_zero"] = empty_as_zero
            elif key in exc:
                empty_as_zero = bool(exc[key])
                source = f"sie:{rule.code}:v{rule.version}"
                hit["empty_grade_as_zero"] = empty_as_zero
        if len(hit) > 4:
            matched.append(hit)

    return {
        "threshold": threshold,
        "empty_grade_as_zero": empty_as_zero,
        "source": source,
        "rules": matched,
        "note": (
            "Los umbrales y la interpretación de notas vacías se toman del SIE vigente. "
            "Una calificación vacía se presenta como dato pendiente, salvo regla "
            "institucional válida que disponga otra interpretación. "
            "No se decide promoción de manera automática."
            if source != "default"
            else (
                f"Sin regla SIE activa de umbral: se usa {threshold} como referencia "
                "local provisional. Una calificación vacía se presenta como dato "
                "pendiente (no como cero). No se decide promoción automáticamente."
            )
        ),
    }


def _pending_grades_for_student(
    db: Session,
    *,
    iddocente: int,
    idestumatricula: int,
    period_id: Optional[int] = None,
    limit: int = 12,
) -> List[Dict[str, Any]]:
    """Actividades vencidas sin nota (o con nota NULL) para un estudiante.

    Delega en el helper canónico compartido con «Seguimiento» para que los
    conteos coincidan.
    """
    from app.teacher_agent.pending import for_student, pending_rows

    rows = pending_rows(
        db, iddocente=iddocente, today=local_today(), period_id=period_id,
        idestumatricula=idestumatricula,
    )
    return for_student(rows, limit=limit)


def _pending_grades_with_count(
    db: Session, *, iddocente: int, idestumatricula: int,
    period_id: Optional[int] = None, limit: int = 12,
) -> Dict[str, Any]:
    """Detalle (truncado a ``limit``) + conteo CANÓNICO de pendientes del estudiante.

    ``error=True`` = la consulta falló (el conteo es ``None``, no 0).
    """
    from app.teacher_agent.pending import count_for_student, for_student, pending_rows

    try:
        rows = pending_rows(
            db, iddocente=iddocente, today=local_today(), period_id=period_id,
            idestumatricula=idestumatricula, raise_errors=True,
        )
    except Exception:  # noqa: BLE001
        return {"items": [], "count": None, "truncated": False, "error": True}
    count = count_for_student(rows, idestumatricula)
    return {"items": for_student(rows, limit=limit), "count": count,
            "truncated": count > max(0, int(limit)), "error": False}


def _records_updated_at(
    notes: List[Dict[str, Any]], *, idestumatricula: Optional[int] = None,
) -> Optional[str]:
    latest = None
    for note in notes:
        if idestumatricula is not None and note.get("idestumatricula") != idestumatricula:
            continue
        stamp = note.get("fecha_creacion") or note.get("fechafin_actividad")
        if stamp is None:
            continue
        if latest is None or stamp > latest:
            latest = stamp
    if latest is None:
        return None
    return latest.isoformat() if hasattr(latest, "isoformat") else str(latest)


def create_plan(db: Session, *, institution_id: str, iddocente: int, **fields: Any) -> Dict[str, Any]:
    kind = str(fields.get("kind") or "pdm").lower()
    if kind not in PLAN_KINDS:
        raise ValueError(f"Tipo de plan inválido. Usa: {sorted(PLAN_KINDS)}")
    if kind == "pdm" and not fields.get("student_ref"):
        raise ValueError("El plan del estudiante requiere student_ref.")
    row = TaPlan(institution_id=institution_id, iddocente=iddocente, **fields)
    db.add(row)
    db.flush()
    return _plan_out(row)


def list_plans(db: Session, *, institution_id: str, iddocente: int, kind: Optional[str] = None) -> List[Dict[str, Any]]:
    q = db.query(TaPlan).filter(
        TaPlan.institution_id == institution_id, TaPlan.iddocente == iddocente
    )
    if kind:
        q = q.filter(TaPlan.kind == kind)
    return [_plan_out(r) for r in q.order_by(TaPlan.created_at.desc()).all()]


def _subject_breakdown_from_notes(
    notes: List[Dict[str, Any]],
    *,
    idestumatricula: int,
    threshold: float = 3.0,
) -> List[Dict[str, Any]]:
    by_subject: Dict[str, Dict[str, Any]] = {}
    for note in notes:
        if note.get("idestumatricula") != idestumatricula:
            continue
        if note.get("nota") is None:
            continue
        subject = str(note.get("asignatura") or "Sin asignatura")
        bucket = by_subject.setdefault(subject, {"values": [], "low": 0})
        value = float(note["nota"])
        bucket["values"].append(value)
        if value < threshold:
            bucket["low"] += 1
    return sorted(
        (
            {
                "asignatura": subject,
                "promedio": round(sum(b["values"]) / len(b["values"]), 2),
                "notas": len(b["values"]),
                "notas_bajas": b["low"],
            }
            for subject, b in by_subject.items()
            if b["values"]
        ),
        key=lambda item: item["promedio"],
    )


def _weak_activities_from_notes(
    notes: List[Dict[str, Any]],
    *,
    idestumatricula: int,
    threshold: float = 3.0,
    limit: int = 5,
) -> List[Dict[str, Any]]:
    """Actividades con peor nota del estudiante (más bajas primero)."""
    rows: List[Dict[str, Any]] = []
    for note in notes:
        if note.get("idestumatricula") != idestumatricula:
            continue
        if note.get("nota") is None:
            continue
        value = float(note["nota"])
        if value >= threshold:
            continue
        desc = str(note.get("actividad") or "").strip() or "Actividad sin descripción"
        rows.append(
            {
                "idactividad": note.get("idactividad"),
                "actividad": desc,
                "asignatura": note.get("asignatura"),
                "nota": round(value, 2),
                "fecha": (
                    note.get("fechafin_actividad").isoformat()
                    if hasattr(note.get("fechafin_actividad"), "isoformat")
                    else note.get("fechafin_actividad")
                ),
            }
        )
    rows.sort(key=lambda item: (item["nota"], str(item.get("actividad") or "")))
    # Deduplicar por idactividad quedándonos con la más baja
    seen: set[Any] = set()
    unique: List[Dict[str, Any]] = []
    for row in rows:
        key = row.get("idactividad") or f"{row.get('asignatura')}:{row.get('actividad')}"
        if key in seen:
            continue
        seen.add(key)
        unique.append(row)
        if len(unique) >= limit:
            break
    return unique


def list_plan_candidates(
    db: Session,
    *,
    institution_id: str,
    iddocente: int,
    period_id: Optional[int] = None,
    grupo: Optional[str] = None,
    threshold: Optional[float] = None,
    limit: int = 40,
) -> Dict[str, Any]:
    """Estudiantes candidatos a PDM a partir de riesgo / notas bajas."""
    policy = resolve_sie_policy(db, institution_id)
    thr = float(threshold) if threshold is not None else float(policy["threshold"])
    period = copilot_agent.resolve_teacher_period(db, iddocente, period_id)
    pid = int(period["id"]) if period else period_id
    grupo_filter = (grupo or "").strip().lower()

    at_risk = copilot_repo.students_below_threshold(
        db, iddocente, threshold=thr, period_id=pid
    )
    notes = copilot_repo.notes_for_teacher(db, iddocente, period_id=pid)
    notes_by_student: Dict[int, List[Dict[str, Any]]] = {}
    for note in notes:
        sid = note.get("idestumatricula")
        if sid is None:
            continue
        notes_by_student.setdefault(int(sid), []).append(note)
    from app.teacher_agent.pending import for_student as _pending_for_student
    from app.teacher_agent.pending import pending_rows as _pending_rows

    pending_by_student: Dict[int, List[Dict[str, Any]]] = {}
    pending_error = False
    if at_risk:
        try:
            for pending_row in _pending_rows(
                db, iddocente=iddocente, today=local_today(), period_id=pid,
                raise_errors=True,
            ):
                pending_by_student.setdefault(int(pending_row["sid"]), []).append(pending_row)
        except Exception:  # noqa: BLE001 — «falló» no es «0 pendientes»
            pending_error = True
    open_pdm = {
        str(p.student_ref or "").strip().lower()
        for p in db.query(TaPlan).filter(
            TaPlan.institution_id == institution_id,
            TaPlan.iddocente == iddocente,
            TaPlan.kind == "pdm",
            TaPlan.status.notin_(["cerrado", "descartado"]),
        ).all()
    }

    groups: set[str] = set()
    items: List[Dict[str, Any]] = []
    seen: set[int] = set()
    for row in at_risk:
        sid = int(row.get("idmatricula") or 0)
        if not sid or sid in seen:
            continue
        seen.add(sid)
        name = str(row.get("nombre") or "").strip()
        grupo_label = f"{row.get('grado') or ''} {row.get('grupo') or ''}".strip()
        if grupo_label:
            groups.add(grupo_label)
        if grupo_filter and grupo_filter not in grupo_label.lower():
            continue
        student_notes = notes_by_student.get(sid, [])
        subjects = _subject_breakdown_from_notes(
            student_notes, idestumatricula=sid, threshold=thr,
        )
        weak_activities = _weak_activities_from_notes(
            student_notes, idestumatricula=sid, threshold=thr, limit=5,
        )
        weak = [s["asignatura"] for s in subjects if s["promedio"] < thr]
        # ``pending_count`` es canónico para TODOS los candidatos (las filas ya
        # están en memoria); solo el detalle se trunca a 6 por estudiante.
        student_pending = pending_by_student.get(sid, [])
        pending_count: Optional[int] = None if pending_error else len(student_pending)
        pending = _pending_for_student(student_pending, limit=6)
        alerts = []
        if pending:
            alerts.append({
                "type": "dato_pendiente",
                "factor": f"{pending_count} calificación(es) vacía(s) o sin registrar",
                "action": "Revisa y corrige el dato en planilla antes de concluir.",
                "items": pending[:4],
            })
        if weak_activities:
            alerts.append({
                "type": "desempeno_bajo",
                "factor": (
                    f"Peor actividad: {weak_activities[0].get('actividad')} "
                    f"(nota {weak_activities[0].get('nota')})"
                ),
                "action": "Preparar PDM anclado a esa actividad.",
            })
        items.append(
            {
                "idestumatricula": sid,
                "student_ref": name,
                "nombre": name,
                "grupo": grupo_label,
                "promedio": row.get("promedio"),
                "motivo": "bajo_umbral",
                "weak_subjects": weak or [s["asignatura"] for s in subjects[:2]],
                "subjects": subjects[:6],
                "weak_activities": weak_activities,
                "pending_grades": pending,
                "pending_count": pending_count,
                "pending_grades_truncated": bool(pending_count and pending_count > len(pending)),
                "records_updated_at": _records_updated_at(student_notes, idestumatricula=sid),
                "alerts": alerts,
                "has_open_plan": name.lower() in open_pdm,
            }
        )
        if len(items) >= limit:
            break

    return {
        "period": {
            "id": pid,
            "nombre": period.get("nombre") if period else None,
        },
        "sie": policy,
        "threshold": thr,
        "grupo": grupo or None,
        "groups": sorted(groups),
        "count": len(items),
        "items": items,
        "errors": {"pending": pending_error},
        "records_updated_at": _records_updated_at(notes),
        "note": policy["note"],
        "no_auto_promotion": True,
    }


def prepare_student_plan(
    db: Session,
    *,
    institution_id: str,
    iddocente: int,
    db_url: str,
    student_ref: Optional[str] = None,
    idestumatricula: Optional[int] = None,
    period_id: Optional[int] = None,
    focus_activity_id: Optional[int] = None,
    evaluation_example: Optional[str] = None,
) -> Dict[str, Any]:
    """Arma un PDM borrador anclado a las peores actividades del estudiante."""
    del db_url  # compat con firma del endpoint / proxy
    policy = resolve_sie_policy(db, institution_id)
    period = copilot_agent.resolve_teacher_period(db, iddocente, period_id)
    pid = int(period["id"]) if period else period_id
    threshold = float(policy["threshold"])
    example = (evaluation_example or "").strip()

    students = copilot_repo.teacher_students(db, iddocente)
    student: Optional[Dict[str, Any]] = None
    if idestumatricula:
        sid = int(idestumatricula)
        student = next(
            (s for s in students if int(s.get("idestumatricula") or 0) == sid),
            None,
        )
        if student is None:
            # Fallback: puede estar en riesgo aunque no aparezca en teacher_students.
            at_risk = copilot_repo.students_below_threshold(
                db, iddocente, threshold=threshold, period_id=pid
            )
            hit = next(
                (r for r in at_risk if int(r.get("idmatricula") or 0) == sid),
                None,
            )
            if hit:
                student = {
                    "idestumatricula": sid,
                    "nombre": hit.get("nombre"),
                }
    elif student_ref:
        ref = str(student_ref).strip().lower()
        student = next(
            (
                s for s in students
                if ref and ref in str(s.get("nombre") or "").lower()
            ),
            None,
        )

    if not student:
        return {
            "error": "No encontré ese estudiante en tu alcance.",
            "available_students": [s.get("nombre") for s in students[:12]],
        }

    sid = int(student["idestumatricula"])
    name = str(student.get("nombre") or student_ref or f"Estudiante {sid}").strip()
    notes = copilot_repo.notes_for_teacher(db, iddocente, period_id=pid)
    subjects = _subject_breakdown_from_notes(
        notes, idestumatricula=sid, threshold=threshold,
    )
    weak_activities = _weak_activities_from_notes(
        notes, idestumatricula=sid, threshold=threshold, limit=8,
    )
    if not subjects and not weak_activities:
        return {
            "error": (
                f"{name} no tiene notas válidas en el periodo vigente para armar el PDM."
            ),
        }

    focus = None
    if focus_activity_id:
        focus = next(
            (
                a for a in weak_activities
                if int(a.get("idactividad") or 0) == int(focus_activity_id)
            ),
            None,
        )
        if focus is None:
            # Puede ser una actividad con nota no baja; buscar en todas las notas
            for note in notes:
                if (
                    note.get("idestumatricula") == sid
                    and int(note.get("idactividad") or 0) == int(focus_activity_id)
                    and note.get("nota") is not None
                ):
                    focus = {
                        "idactividad": note.get("idactividad"),
                        "actividad": str(note.get("actividad") or "").strip()
                        or "Actividad sin descripción",
                        "asignatura": note.get("asignatura"),
                        "nota": round(float(note["nota"]), 2),
                    }
                    break
    if focus is None and weak_activities:
        focus = weak_activities[0]

    weak = [s for s in subjects if s["promedio"] < threshold]
    chosen = weak or subjects[:2]
    weak_names = [s["asignatura"] for s in chosen]
    if focus and focus.get("asignatura") and focus["asignatura"] not in weak_names:
        weak_names = [focus["asignatura"]] + weak_names

    starting_bits = []
    for act in (weak_activities[:5] or []):
        starting_bits.append(
            f"{act.get('asignatura')}: «{act.get('actividad')}» → {act.get('nota')}"
        )
    if not starting_bits:
        starting_bits = [
            f"{s['asignatura']}: {s['promedio']} ({s['notas_bajas']} notas bajas)"
            for s in subjects[:8]
        ]
    starting = "; ".join(starting_bits)

    focus_label = (
        f"«{focus.get('actividad')}» ({focus.get('asignatura')}, nota {focus.get('nota')})"
        if focus
        else (", ".join(weak_names) or "las materias priorizadas")
    )
    goal = f"Mejorar el desempeño de {name} en {focus_label}."

    if example and focus:
        activity_text = (
            f"Retomar «{focus.get('actividad')}» ({focus.get('asignatura')}). "
            f"Se evaluó, por ejemplo: {example}. "
            "Hacer un refuerzo breve con activación, modelado y práctica guiada "
            "sobre ese mismo tipo de ítem, y registrar un nuevo avance."
        )
    elif example:
        activity_text = (
            f"Refuerzo sobre lo evaluado (ejemplo: {example}) con activación, "
            "modelado y práctica guiada; registrar avance."
        )
    elif focus:
        activity_text = (
            f"Refuerzo focalizado sobre «{focus.get('actividad')}» "
            f"({focus.get('asignatura')}, nota {focus.get('nota')}): "
            "activación, modelado y práctica guiada del mismo tipo de tarea."
        )
    else:
        activity_text = "; ".join(
            (
                f"Refuerzo focalizado en {s['asignatura']} "
                f"(promedio {s['promedio']}: activación, modelado y práctica guiada)"
            )
            for s in chosen
        )

    evidence = (
        f"Nueva evidencia de avance sobre «{focus.get('actividad')}» "
        f"(mismo tipo de ítem que: {example})."
        if focus and example
        else (
            f"Nueva evidencia de avance sobre «{focus.get('actividad')}»."
            if focus
            else "Actividades aplicadas y avance registrado en las materias priorizadas."
        )
    )
    review = (local_today() + timedelta(days=7))
    plan_pending = _pending_grades_with_count(
        db, iddocente=iddocente, idestumatricula=sid, period_id=pid, limit=8,
    )
    learning = (
        f"{focus.get('asignatura')}: {focus.get('actividad')}"
        if focus
        else ", ".join(weak_names)
    )

    plan = create_plan(
        db,
        institution_id=institution_id,
        iddocente=iddocente,
        kind="pdm",
        student_ref=name,
        title=f"Plan de mejoramiento · {name}",
        learning=learning,
        starting_point=starting,
        goal=goal,
        activity=activity_text,
        support="Refuerzo focalizado, práctica guiada y seguimiento semanal.",
        responsible=f"Docente {iddocente}",
        review_date=review,
        expected_evidence=evidence,
        status="borrador",
        source={
            "type": "plan_candidates",
            "idestumatricula": sid,
            "period_id": pid,
            "threshold": threshold,
            "sie": policy,
            "subjects": subjects,
            "weak_subjects": weak_names,
            "weak_activities": weak_activities,
            "focus_activity": focus,
            "evaluation_example": example or None,
            "pending_grades": plan_pending["items"],
            "pending_count": plan_pending["count"],
            "records_updated_at": _records_updated_at(notes, idestumatricula=sid),
        },
    )
    return {
        "plan": plan,
        "analysis": {
            "student": name,
            "idestumatricula": sid,
            "period": {
                "id": pid,
                "nombre": period.get("nombre") if period else None,
            },
            "sie": policy,
            "subjects": subjects,
            "weak_subjects": weak_names,
            "weak_activities": weak_activities,
            "focus_activity": focus,
            "evaluation_example": example or None,
            "pending_grades": (plan.get("source") or {}).get("pending_grades"),
            "pending_count": (plan.get("source") or {}).get("pending_count"),
            "records_updated_at": (plan.get("source") or {}).get("records_updated_at"),
        },
        "separate_plan_note": (
            "El PDM del estudiante no es el plan de desarrollo docente ni el plan "
            "institucional; se gestionan con responsables y criterios propios."
        ),
        "no_auto_promotion": True,
    }


def plan_selection_summary(
    db: Session,
    *,
    institution_id: str,
    iddocente: int,
    period_id: Optional[int] = None,
    grupo: Optional[str] = None,
    idestumatricula: Optional[int] = None,
) -> Dict[str, Any]:
    """Resumen Figura 3: aprendizajes pendientes, actividades y fecha de registros."""
    policy = resolve_sie_policy(db, institution_id)
    thr = float(policy["threshold"])
    period = copilot_agent.resolve_teacher_period(db, iddocente, period_id)
    pid = int(period["id"]) if period else period_id
    notes = copilot_repo.notes_for_teacher(db, iddocente, period_id=pid)
    grupo_filter = (grupo or "").strip().lower()

    if idestumatricula:
        sid = int(idestumatricula)
        students = copilot_repo.teacher_students(db, iddocente)
        hit = next(
            (s for s in students if int(s.get("idestumatricula") or 0) == sid),
            None,
        )
        name = None
        grupo_label = grupo or ""
        if hit is None:
            at_risk = copilot_repo.students_below_threshold(
                db, iddocente, threshold=thr, period_id=pid
            )
            risk_hit = next(
                (r for r in at_risk if int(r.get("idmatricula") or 0) == sid),
                None,
            )
            name = (risk_hit or {}).get("nombre")
            grupo_label = (
                f"{(risk_hit or {}).get('grado') or ''} "
                f"{(risk_hit or {}).get('grupo') or ''}"
            ).strip() or grupo_label
        else:
            name = hit.get("nombre")
        subjects = _subject_breakdown_from_notes(
            notes, idestumatricula=sid, threshold=thr,
        )
        weak_activities = _weak_activities_from_notes(
            notes, idestumatricula=sid, threshold=thr, limit=8,
        )
        pending_info = _pending_grades_with_count(
            db, iddocente=iddocente, idestumatricula=sid, period_id=pid, limit=20,
        )
        pending = pending_info["items"]
        pending_n = pending_info["count"]
        weak_learn = [s["asignatura"] for s in subjects if s["promedio"] < thr]
        alerts: List[Dict[str, Any]] = []
        if pending and not policy["empty_grade_as_zero"]:
            alerts.append({
                "type": "dato_pendiente",
                "factor": f"{pending_n} registro(s) sin calificación",
                "action": "Corrige el dato en planilla; no se interpreta como cero.",
                "items": pending[:6],
            })
        elif pending and policy["empty_grade_as_zero"]:
            alerts.append({
                "type": "dato_pendiente_regla_sie",
                "factor": f"{pending_n} registro(s) vacíos (regla SIE: vacía como cero)",
                "action": "Verifica que la regla institucional aplique a este caso.",
                "items": pending[:6],
            })
        return {
            "scope": "estudiante",
            "student": {
                "idestumatricula": sid,
                "nombre": name,
                "grupo": grupo_label,
            },
            "period": {
                "id": pid,
                "nombre": period.get("nombre") if period else None,
            },
            "sie": policy,
            "pending_learnings": weak_learn or [s["asignatura"] for s in subjects[:3]],
            "available_activities": weak_activities,
            "pending_grades": pending,
            "pending_count": pending_n,
            "pending_grades_truncated": pending_info["truncated"],
            "errors": {"pending": pending_info["error"]},
            "subjects": subjects,
            "records_updated_at": _records_updated_at(notes, idestumatricula=sid),
            "alerts": alerts,
            "note": policy["note"],
            "no_auto_promotion": True,
        }

    at_risk = copilot_repo.students_below_threshold(
        db, iddocente, threshold=thr, period_id=pid
    )
    students_out: List[Dict[str, Any]] = []
    activities_set: Dict[str, Dict[str, Any]] = {}
    for row in at_risk:
        sid = int(row.get("idmatricula") or 0)
        if not sid:
            continue
        grupo_label = f"{row.get('grado') or ''} {row.get('grupo') or ''}".strip()
        if grupo_filter and grupo_filter not in grupo_label.lower():
            continue
        weak_activities = _weak_activities_from_notes(
            notes, idestumatricula=sid, threshold=thr, limit=3,
        )
        for act in weak_activities:
            key = str(act.get("idactividad") or act.get("actividad"))
            activities_set.setdefault(key, act)
        students_out.append(
            {
                "idestumatricula": sid,
                "nombre": row.get("nombre"),
                "grupo": grupo_label,
                "promedio": row.get("promedio"),
                "weak_activities": weak_activities,
                "records_updated_at": _records_updated_at(notes, idestumatricula=sid),
            }
        )

    # Misma fuente canónica que Mi día y Seguimiento (pending.pending_rows).
    from app.teacher_agent.pending import pending_rows as _canonical_pending

    pending_error = False
    pending_total: Optional[int] = 0
    try:
        pending_scope = _canonical_pending(
            db, iddocente=iddocente, today=local_today(), period_id=pid,
            raise_errors=True,
        )
        if grupo_filter:
            pending_scope = [
                r for r in pending_scope
                if grupo_filter in f"{r.get('grado') or ''} {r.get('grupo') or ''}".lower()
            ]
        pending_total = len(pending_scope)
    except Exception:  # noqa: BLE001
        pending_error, pending_total = True, None

    alerts = []
    if pending_total:
        alerts.append({
            "type": "dato_pendiente",
            "factor": f"{pending_total} calificación(es) pendientes en el alcance",
            "action": "Corrige datos en planilla antes de emitir conclusiones.",
        })
    if students_out:
        alerts.append({
            "type": "desempeno_bajo",
            "factor": f"{len(students_out)} estudiante(s) bajo umbral {thr}",
            "action": "Selecciona un estudiante para armar PDM verificable.",
        })

    return {
        "scope": "curso" if grupo else "todos",
        "grupo": grupo or None,
        "period": {
            "id": pid,
            "nombre": period.get("nombre") if period else None,
        },
        "sie": policy,
        "pending_learnings": sorted(
            {
                a.get("asignatura")
                for a in activities_set.values()
                if a.get("asignatura")
            }
        ),
        "available_activities": list(activities_set.values())[:12],
        "students": students_out[:40],
        "students_count": len(students_out),
        "pending_grades_count": pending_total,
        "errors": {"pending": pending_error},
        "records_updated_at": _records_updated_at(notes),
        "alerts": alerts,
        "note": policy["note"],
        "no_auto_promotion": True,
    }


def propose_plan_review(
    db: Session, *, row: TaPlan,
) -> Dict[str, Any]:
    """Compara evidencias del plan y propone continuar / ajustar / cerrar."""
    evidences = (
        db.query(TaEvidence)
        .filter(
            TaEvidence.institution_id == row.institution_id,
            TaEvidence.iddocente == row.iddocente,
        )
        .order_by(TaEvidence.id.desc())
        .all()
    )
    linked = [e for e in evidences if e.plan_id == row.id]
    linked_ids = {e.id for e in linked}
    related = []
    student = (row.student_ref or "").strip().lower()
    learning_tokens = [
        token
        for token in str(row.learning or "").lower().replace(",", " ").split()
        if len(token) > 4
    ]
    for e in evidences:
        if e.id in linked_ids:
            continue
        blob = " ".join(
            str(x or "")
            for x in (
                e.competence, e.contribution, e.criterion,
                e.description, e.observed_result,
            )
        ).lower()
        if student and student in blob:
            related.append(e)
        elif learning_tokens and any(token in blob for token in learning_tokens):
            related.append(e)

    factors: List[str] = []
    expected = (row.expected_evidence or "").strip()
    validated = [e for e in linked if e.status == "validada"]
    in_review = [e for e in linked if e.status in {"por_revisar", "vinculada"}]
    returned = [e for e in linked if e.status == "devuelta"]

    if validated:
        factors.append(f"{len(validated)} evidencia(s) validada(s) vinculada(s) al plan.")
    if in_review:
        factors.append(f"{len(in_review)} evidencia(s) aún por revisar.")
    if returned:
        factors.append(f"{len(returned)} evidencia(s) devuelta(s).")
    if not linked and related:
        factors.append(
            f"{len(related)} evidencia(s) relacionada(s) por estudiante/aprendizaje, "
            "sin vínculo explícito al plan."
        )
    if not linked and not related:
        factors.append("No hay evidencias vinculadas ni claramente relacionadas.")

    today = local_today()
    overdue = bool(row.review_date and row.review_date < today)
    if overdue:
        factors.append(f"Fecha de revisión vencida ({row.review_date.isoformat()}).")

    if validated and not returned:
        proposal = "cerrar"
        rationale = (
            "Hay evidencia validada del apoyo. Puedes cerrar si el resultado "
            "observado cubre la evidencia esperada."
        )
    elif returned or (overdue and not linked):
        proposal = "ajustar"
        rationale = (
            "Conviene ajustar la meta o la actividad: hay devoluciones o "
            "no hay evidencia a tiempo."
        )
    else:
        proposal = "continuar"
        rationale = (
            "Mantén el apoyo y registra avance. Aún falta evidencia suficiente "
            "para cerrar."
        )

    def _ev_out(e: TaEvidence) -> Dict[str, Any]:
        return {
            "id": e.id,
            "status": e.status,
            "competence": e.competence,
            "contribution": e.contribution,
            "observed_result": e.observed_result,
            "plan_id": e.plan_id,
        }

    return {
        "plan_id": row.id,
        "kind": row.kind,
        "kind_label": PLAN_KINDS.get(row.kind, row.kind),
        "proposal": proposal,
        "rationale": rationale,
        "factors": factors,
        "expected_evidence": expected,
        "evidences": {
            "linked": [_ev_out(e) for e in linked[:8]],
            "related": [_ev_out(e) for e in related[:8]],
        },
        "actions": ["continuar", "ajustar", "cerrar"],
        "note": (
            "Propuesta orientativa: el docente decide. No se emite conclusión "
            "ni promoción automática."
        ),
    }


def share_plan(
    db: Session,
    *,
    row: TaPlan,
    channel: str = "familia",
    recipient: Optional[str] = None,
    approve: bool = False,
) -> Dict[str, Any]:
    """Prepara borrador de compartición por canal habilitado (sin envío automático)."""
    channel_norm = (channel or "familia").strip().lower()
    allowed = {"familia", "coordinacion", "correo", "whatsapp", "institucional"}
    if channel_norm not in allowed:
        raise ValueError(
            f"Canal no habilitado. Usa: {', '.join(sorted(allowed))}."
        )
    who = (recipient or row.student_ref or "familia / responsable").strip()
    body = (
        f"Plan de mejoramiento ({PLAN_KINDS.get(row.kind, row.kind)})\n"
        f"Estudiante/asunto: {row.student_ref or '—'}\n"
        f"Título: {row.title}\n"
        f"Aprendizaje por fortalecer: {row.learning}\n"
        f"Punto de partida: {row.starting_point}\n"
        f"Meta: {row.goal}\n"
        f"Actividad: {row.activity}\n"
        f"Apoyo: {row.support}\n"
        f"Responsable: {row.responsible or 'Docente'}\n"
        f"Fecha de revisión: {row.review_date.isoformat() if row.review_date else '—'}\n"
        f"Evidencia esperada: {row.expected_evidence}\n"
        f"Estado: {row.status}\n"
        "\nEste mensaje es un borrador. Requiere aprobación del docente; "
        "no se envía automáticamente."
    )
    draft = create_notification_draft(
        db,
        iddocente=row.iddocente,
        institution_id=row.institution_id,
        channel=channel_norm,
        recipients=[{"name": who, "role": "destinatario"}],
        body=body,
    )
    result = dict(row.result or {})
    result["share"] = {
        "notification_id": draft["id"],
        "channel": channel_norm,
        "recipient": who,
        "status": draft["status"],
        "shared_at": _now().isoformat(),
        "approved": bool(approve),
    }
    row.result = result
    if row.status == "borrador":
        row.status = "en_revision"
    db.flush()
    return {
        "plan": _plan_out(row),
        "draft": draft,
        "channel": channel_norm,
        "note": (
            "Borrador listo en el canal habilitado. El docente revisa y aprueba "
            "el envío; no hay envío automático."
        ),
    }


def review_plan(
    db: Session, *, row: TaPlan, action: str, note: Optional[str],
    evidence_id: Optional[int] = None,
) -> Dict[str, Any]:
    action = (action or "").lower()
    if action not in {"continuar", "ajustar", "cerrar"}:
        raise ValueError("Acción inválida. Usa: continuar, ajustar o cerrar.")
    if not (note or "").strip():
        raise ValueError("La revisión requiere observación o evidencia.")
    if action == "cerrar":
        if not evidence_id:
            raise ValueError("Cerrar un plan requiere vincular una evidencia.")
        evidence = db.get(TaEvidence, int(evidence_id))
        if (
            evidence is None
            or evidence.institution_id != row.institution_id
            or evidence.iddocente != row.iddocente
        ):
            raise ValueError("La evidencia no existe o no pertenece a este docente.")
        evidence.plan_id = row.id
        if not evidence.observed_result:
            evidence.observed_result = note
        if evidence.status in {"sugerida", "vinculada"}:
            evidence.status = "por_revisar"
    row.status = "cerrado" if action == "cerrar" else "en_revision"
    prev = dict(row.result or {})
    row.result = {
        **prev,
        "action": action,
        "note": note,
        "evidence_id": evidence_id,
        "reviewed_at": _now().isoformat(),
    }
    db.flush()
    return _plan_out(row)


def session_state(
    db: Session, *, session_id: int, institution_id: str,
) -> Dict[str, Any]:
    session = get_session(db, session_id, institution_id)
    messages = (
        db.query(TaMessage)
        .filter(TaMessage.session_id == session.id)
        .order_by(TaMessage.id.asc())
        .all()
    )
    return {
        "id": session.id,
        "context": session.context or {},
        "state": session.state or {},
        "messages": [
            {"role": m.role, "content": m.content, "options": m.options or [],
             "created_at": m.created_at.isoformat() if m.created_at else None}
            for m in messages
        ],
    }
