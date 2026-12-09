"""Proactive recommendation engine (F01) with dedup + traceability."""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from datetime import date, datetime
from typing import Any, Dict, List, Optional

from sqlalchemy.orm import Session

from app.copilot import repo
from app.copilot.models import CopilotRecommendation

ACTIVE_STATUSES = {"nueva", "revisada", "en_gestion", "evidencia_recibida", "escalada"}
CLOSED_STATUSES = {"resuelta", "descartada"}

VALID_TRANSITIONS = {
    "nueva": {"revisada", "en_gestion", "evidencia_recibida", "descartada", "escalada", "resuelta"},
    "revisada": {"en_gestion", "evidencia_recibida", "descartada", "escalada", "resuelta"},
    "en_gestion": {"evidencia_recibida", "resuelta", "descartada", "escalada"},
    "evidencia_recibida": {"resuelta", "en_gestion", "descartada", "escalada"},
    "escalada": {"en_gestion", "evidencia_recibida", "resuelta", "descartada"},
    "resuelta": {"nueva", "revisada"},
    "descartada": {"nueva", "revisada"},
}


def _fold(text: str) -> str:
    text = (text or "").strip().lower()
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", text)


def _tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]{4,}", _fold(text))}


def _as_date(value: Any) -> Optional[date]:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    try:
        return datetime.fromisoformat(str(value)).date()
    except ValueError:
        return None


def _signature(evidence: Dict[str, Any]) -> str:
    raw = json.dumps(evidence, sort_keys=True, default=str, ensure_ascii=False)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()


def _candidate(
    *,
    kind: str,
    title: str,
    reason: str,
    priority: int,
    evidence: Dict[str, Any],
    source: str,
    source_version: Optional[str],
    deadline: Optional[date] = None,
    action: Optional[str] = None,
) -> Dict[str, Any]:
    return {
        "kind": kind,
        "title": title,
        "reason": reason,
        "priority": max(0, min(100, int(priority))),
        "evidence": evidence,
        "source": source,
        "source_version": source_version,
        "deadline": deadline,
        "action_suggested": action,
    }


def compute_candidates(
    db: Session,
    *,
    iddocente: int,
    institution_id: str,
    period_id: Optional[int] = None,
    corte_label: Optional[str] = None,
    now: Optional[date] = None,
) -> Dict[str, Any]:
    today = now or datetime.utcnow().date()
    candidates: List[Dict[str, Any]] = []
    limits: List[str] = []

    ctx = repo_context(db, institution_id=institution_id, now=today)

    # --- 1. upcoming institutional deadline (preinforme/cierre) ---
    deadlines = ctx.get("deadlines") or []
    if deadlines:
        nxt = deadlines[0]
        days = int(nxt.get("days_left", 999))
        if days <= 7:
            priority = 90 if days <= 2 else 75 if days <= 5 else 60
            candidates.append(
                _candidate(
                    kind="preinforme_proximo",
                    title=f"Se acerca {nxt['label']} ({days} día{'s' if days != 1 else ''})",
                    reason=(
                        f"El calendario institucional marca {nxt['label']} para "
                        f"{nxt['date']}. Conviene revisar pendientes antes del corte."
                    ),
                    priority=priority,
                    evidence={
                        "label": nxt["label"],
                        "date": nxt["date"],
                        "days_left": days,
                        "source": nxt["source"],
                        "type": nxt.get("type", "cierre"),
                    },
                    source="calendario",
                    source_version=nxt["source"],
                    deadline=_as_date(nxt["date"]),
                    action="revisar_pendientes",
                )
            )
    else:
        limits.append(
            "Sin calendario/POA con cortes: no se pueden calcular vencimientos."
        )

    # --- 2. pending grade records (single query) ---
    subjects = repo.teacher_subjects(db, iddocente)
    activities = repo.teacher_activities(db, iddocente, period_id=period_id)
    pending_detail = repo.pending_by_activity(
        db, iddocente, today, period_id=period_id
    )
    pending_total = sum(int(p["pendientes"]) for p in pending_detail)
    pending_detail = [
        {
            "actividad": p.get("descripcion"),
            "idactividad": p.get("idactividad"),
            "grupo": f"{p.get('grado')} {p.get('grupo')}",
            "asignatura": p.get("asignatura"),
            "esperados": int(p.get("esperados") or 0),
            "registrados": int(p.get("registrados") or 0),
            "pendientes": int(p.get("pendientes") or 0),
        }
        for p in pending_detail
    ]
    if pending_detail:
        pending_detail.sort(key=lambda x: x["pendientes"], reverse=True)
        candidates.append(
            _candidate(
                kind="registros_pendientes",
                title=f"{pending_total} registros por completar antes del corte",
                reason=(
                    "Hay actividades con fecha cumplida y estudiantes sin nota "
                    "registrada. Revisa la planilla para no cerrar con vacíos."
                ),
                priority=80,
                evidence={
                    "pendientes": pending_total,
                    "actividades": pending_detail[:10],
                    "period_id": period_id,
                },
                source="planilla",
                source_version="acad_actividades_notas",
                deadline=_as_date(deadlines[0]["date"]) if deadlines else None,
                action="preparar_guia",
            )
        )

    # --- 3. curriculum topics without evidence ---
    malla = repo.active_doc(db, institution_id, "malla")
    if malla:
        topics = (malla.meta or {}).get("topics") or []
        if topics:
            missing = []
            for topic in topics:
                name = str(topic.get("tema") or topic.get("topic") or "").strip()
                if not name:
                    continue
                wanted = _tokens(name) | _tokens(str(topic.get("competencia", "")))
                hit = False
                for act in activities:
                    hay = _tokens(str(act.get("descripcion", "")))
                    if wanted and (wanted & hay):
                        hit = True
                        break
                    if _fold(name) and _fold(name) in _fold(str(act.get("descripcion", ""))):
                        hit = True
                        break
                if not hit:
                    missing.append(
                        {
                            "tema": name,
                            "competencia": topic.get("competencia"),
                            "semana": topic.get("semana"),
                        }
                    )
            if missing:
                candidates.append(
                    _candidate(
                        kind="malla_sin_evidencia",
                        title=f"{len(missing)} tema(s) de la malla sin evidencia en la planilla",
                        reason=(
                            "Los temas están planeados pero no se encontraron "
                            "actividades asociadas. Una nota no demuestra por sí "
                            "sola que el tema se haya trabajado."
                        ),
                        priority=65,
                        evidence={
                            "temas": missing[:10],
                            "malla": malla.name,
                            "version": malla.version,
                        },
                        source="malla",
                        source_version=f"{malla.name} v{malla.version}",
                        action="organizar_secuencia",
                    )
                )
    else:
        limits.append("Sin malla curricular vinculada: no se calcula cobertura.")

    # --- 4. evaluation overload (same group, same date) ---
    overload: Dict[tuple, Dict[str, Any]] = {}
    for act in activities:
        act_date = _as_date(act.get("fechafin_actividad"))
        if act_date is None:
            continue
        key = (int(act["idgrados_grupos"]), act_date)
        entry = overload.setdefault(
            key,
            {
                "grupo": f"{act.get('grado')} {act.get('grupo')}",
                "fecha": act_date.isoformat(),
                "actividades": [],
            },
        )
        entry["actividades"].append(act.get("descripcion"))
    busy = [v for v in overload.values() if len(v["actividades"]) > 1]
    if busy:
        busy.sort(key=lambda v: len(v["actividades"]), reverse=True)
        candidates.append(
            _candidate(
                kind="evaluacion_sobrecargada",
                title="Varias evaluaciones en la misma fecha para un grupo",
                reason=(
                    "Se detectó más de una actividad con la misma fecha en un "
                    "grupo. Conviene revisar la carga antes de confirmar."
                ),
                priority=55,
                evidence={"casos": busy[:10], "period_id": period_id},
                source="planilla",
                source_version="acad_actividades",
                action="proponer_alternativas",
            )
        )

    # --- 5. early warning: students below threshold ---
    at_risk = repo.students_below_threshold(
        db, iddocente, threshold=3.0, period_id=period_id
    )
    if at_risk:
        at_risk_summary = [
            {
                "nombre": s.get("nombre"),
                "grupo": f"{s.get('grado')} {s.get('grupo')}",
                "promedio": float(s.get("promedio", 0)),
            }
            for s in at_risk
        ]
        candidates.append(
            _candidate(
                kind="estudiantes_bajo_umbral",
                title=f"{len(at_risk)} estudiante{'s' if len(at_risk) != 1 else ''} bajo el umbral de 3.0",
                reason=(
                    "Estos estudiantes presentan un promedio inferior a 3.0 y "
                    "podrían beneficiarse de planes de mejoramiento o seguimiento "
                    "académico personalizado."
                ),
                priority=85,
                evidence={
                    "estudiantes": at_risk_summary[:20],
                    "umbral": 3.0,
                    "cantidad": len(at_risk),
                    "period_id": period_id,
                },
                source="desempeno",
                source_version="acad_calificaciones",
                deadline=_as_date(deadlines[0]["date"]) if deadlines else None,
                action="preparar_pdm",
            )
        )

    low = repo.low_grade_summary(
        db, iddocente, period_id=period_id, threshold=3.0
    )
    if low["notas_bajas"] > 0:
        candidates.append(
            _candidate(
                kind="notas_bajas_individuales",
                title=(
                    f"{low['notas_bajas']} nota(s) individual(es) bajo 3.0 "
                    f"en {low['estudiantes_con_nota_baja']} estudiante(s)"
                ),
                reason=(
                    (
                        "Además de los estudiantes en riesgo, hay notas "
                        "individuales bajas. "
                    )
                    if at_risk
                    else "No hay estudiantes con promedio menor a 3.0, pero sí hay "
                    "notas individuales bajas. "
                )
                + "Una nota individual baja no equivale a un estudiante en riesgo: "
                "conviene revisarla caso a caso y separarla de una alerta general "
                "de reprobación.",
                priority=60,
                evidence={
                    **low,
                    "umbral": 3.0,
                    "period_id": period_id,
                    "definicion": (
                        "nota individual < 3.0, no promedio del estudiante"
                    ),
                },
                source="desempeno",
                source_version="acad_calificaciones",
                action="revisar_casos",
            )
        )
    elif low["notas_validas"] == 0:
        limits.append(
            "No hay resultados válidos para evaluar el umbral de 3.0 "
            "(no evaluable); no se concluye que todos estén sobre el umbral."
        )
    elif not at_risk:
        limits.append(
            "No hay estudiantes con promedio bajo 3.0 ni notas individuales "
            "bajo 3.0 en el alcance evaluado."
        )

    return {
        "candidates": candidates,
        "limits": limits,
        "capabilities": ctx.get("capabilities", {}),
        "context": {
            "deadlines": deadlines[:3],
            "period_id": period_id,
            "corte_label": corte_label,
            "subjects": len(subjects),
            "activities": len(activities),
        },
        "generated_at": datetime.utcnow().isoformat(),
    }


def repo_context(db: Session, *, institution_id: str, now: date) -> Dict[str, Any]:
    from app.copilot.institutional import context_summary

    return context_summary(db, institution_id, now=now)


def upsert_recommendations(
    db: Session,
    *,
    iddocente: int,
    institution_id: str,
    candidates: List[Dict[str, Any]],
    period_id: Optional[int],
    corte_label: Optional[str],
) -> Dict[str, Any]:
    saved: List[CopilotRecommendation] = []
    created = 0
    updated = 0
    reopened = 0
    scope = f"{period_id if period_id is not None else 'all'}:{corte_label or ''}"
    for cand in candidates:
        dedup_key = f"{cand['kind']}:{scope}"
        existing = repo.get_recommendation(db, institution_id, iddocente, dedup_key)
        new_sig = _signature(cand["evidence"])
        if existing is None:
            rec = CopilotRecommendation(
                institution_id=institution_id,
                iddocente=iddocente,
                kind=cand["kind"],
                title=cand["title"],
                reason=cand["reason"],
                priority=cand["priority"],
                source=cand["source"],
                source_version=cand.get("source_version"),
                evidence={**cand["evidence"], "_signature": new_sig},
                deadline=cand.get("deadline"),
                action_suggested=cand.get("action_suggested"),
                status="nueva",
                dedup_key=dedup_key,
            )
            db.add(rec)
            db.flush()
            repo.add_recommendation_event(
                db, rec.id, "nueva", from_status=None, actor="mari_ai",
                note="Propuesta proactiva generada por MariAI.",
            )
            saved.append(rec)
            created += 1
            continue

        old_sig = (existing.evidence or {}).get("_signature")
        updated += 1
        existing.title = cand["title"]
        existing.reason = cand["reason"]
        existing.priority = cand["priority"]
        existing.source = cand["source"]
        existing.source_version = cand.get("source_version")
        existing.evidence = {**cand["evidence"], "_signature": new_sig}
        existing.deadline = cand.get("deadline")
        existing.action_suggested = cand.get("action_suggested")
        if old_sig != new_sig and existing.status in CLOSED_STATUSES:
            prev = existing.status
            existing.status = "nueva"
            reopened += 1
            repo.add_recommendation_event(
                db, existing.id, "nueva", from_status=prev, actor="mari_ai",
                note="La evidencia cambió; la alerta se reabre.",
            )
        saved.append(existing)
    db.flush()
    return {
        "recommendations": saved,
        "created": created,
        "updated": updated,
        "reopened": reopened,
    }


RECOMMENDATION_OPTIONS = {
    "preinforme_proximo": ["Revisar pendientes", "Preparar guía", "Recordarme después"],
    "registros_pendientes": ["Ver planilla", "Preparar guía", "Recordarme después"],
    "malla_sin_evidencia": [
        "Ya lo trabajé", "Organizar secuencia", "Revisar programación", "Más tarde"
    ],
    "evaluacion_sobrecargada": ["Ver agenda", "Proponer alternativas", "Mantener fechas"],
}

DEFAULT_OPTIONS = ["Ver detalle", "Preparar apoyo", "Más tarde"]


def recommendation_to_dict(rec: CopilotRecommendation) -> Dict[str, Any]:
    return {
        "id": rec.id,
        "kind": rec.kind,
        "title": rec.title,
        "reason": rec.reason,
        "priority": rec.priority,
        "source": rec.source,
        "source_version": rec.source_version,
        "evidence": rec.evidence,
        "deadline": rec.deadline.isoformat() if rec.deadline else None,
        "action_suggested": rec.action_suggested,
        "options": RECOMMENDATION_OPTIONS.get(rec.kind, DEFAULT_OPTIONS),
        "status": rec.status,
        "dedup_key": rec.dedup_key,
        "created_at": rec.created_at.isoformat() if rec.created_at else None,
        "updated_at": rec.updated_at.isoformat() if rec.updated_at else None,
    }


def list_recommendations(
    db: Session,
    *,
    iddocente: int,
    institution_id: str,
    include_closed: bool = False,
    period_id: Optional[int] = None,
) -> Dict[str, Any]:
    q = db.query(CopilotRecommendation).filter(
        CopilotRecommendation.institution_id == institution_id,
        CopilotRecommendation.iddocente == iddocente,
    )
    if period_id is not None:
        q = q.filter(
            CopilotRecommendation.dedup_key.like(f"%:{int(period_id)}:%")
        )
    if not include_closed:
        q = q.filter(CopilotRecommendation.status.in_(ACTIVE_STATUSES))
    recs = q.order_by(
        CopilotRecommendation.priority.desc(),
        CopilotRecommendation.updated_at.desc(),
    ).all()
    counts: Dict[str, int] = {}
    for r in recs:
        counts[r.status] = counts.get(r.status, 0) + 1
    return {
        "recommendations": [recommendation_to_dict(r) for r in recs],
        "counts": counts,
        "active": sum(1 for r in recs if r.status in ACTIVE_STATUSES),
    }


def update_status(
    db: Session,
    *,
    rec: CopilotRecommendation,
    new_status: str,
    actor: str,
    note: Optional[str] = None,
) -> CopilotRecommendation:
    new_status = (new_status or "").strip().lower()
    allowed = VALID_TRANSITIONS.get(rec.status, set())
    if new_status not in allowed:
        raise ValueError(
            f"Transición inválida: {rec.status} → {new_status}. "
            f"Permitidas: {sorted(allowed)}"
        )
    if new_status == "descartada" and not (note or "").strip():
        raise ValueError("Para descartar una alerta se requiere un motivo.")
    if new_status == "resuelta" and not (note or "").strip():
        raise ValueError(
            "Resolver una alerta exige un criterio y la evidencia de la acción."
        )
    prev = rec.status
    rec.status = new_status
    repo.add_recommendation_event(
        db, rec.id, new_status, from_status=prev, actor=actor, note=note
    )
    db.flush()
    return rec
