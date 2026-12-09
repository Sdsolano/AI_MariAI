"""Coordination-level analyses (A03-A12) that do not rank teachers or infer
diagnoses. Everything is deterministic and carries its evidence and limits.
"""
from __future__ import annotations

from datetime import date, datetime
from typing import Any, Dict, List, Optional

from sqlalchemy import text
from sqlalchemy.orm import Session

from app.copilot import repo
from app.copilot.models import PdmPlan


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


def _avg(values: List[float]) -> Optional[float]:
    return round(sum(values) / len(values), 3) if values else None


# --------------------------- A03 variation ---------------------------

def course_variation(
    db: Session,
    *,
    iddocente: int,
    period_id: Optional[int] = None,
    grade: Optional[str] = None,
) -> Dict[str, Any]:
    notes = repo.notes_for_teacher(db, iddocente, period_id=period_id)
    if grade:
        notes = [n for n in notes if str(n.get("grado", "")).strip() == grade.strip()]

    groups: Dict[tuple, List[float]] = {}
    for n in notes:
        if n.get("nota") is None:
            continue
        key = (str(n.get("grado")), str(n.get("grupo")), str(n.get("asignatura")))
        groups.setdefault(key, []).append(float(n["nota"]))

    by_grade_subject: Dict[tuple, List[Dict[str, Any]]] = {}
    for (grado, grupo, asignatura), values in groups.items():
        by_grade_subject.setdefault((grado, asignatura), []).append(
            {"grupo": grupo, "promedio": _avg(values), "n": len(values)}
        )

    comparisons = []
    for (grado, asignatura), rows in by_grade_subject.items():
        if len(rows) < 2:
            continue
        rows = sorted(rows, key=lambda r: r["promedio"] or 0, reverse=True)
        spread = round((rows[0]["promedio"] or 0) - (rows[-1]["promedio"] or 0), 3)
        comparisons.append(
            {
                "grado": grado,
                "asignatura": asignatura,
                "groups": rows,
                "spread": spread,
                "comparability": "Revisar tamaño de grupo y condiciones antes de interpretar.",
            }
        )

    # Period evolution for the whole teacher scope.
    periods = repo.list_periods(db)
    evolution = []
    for p in periods:
        rows = repo.notes_for_teacher(db, iddocente, period_id=int(p["id"]))
        values = [float(r["nota"]) for r in rows if r.get("nota") is not None]
        if values:
            evolution.append(
                {
                    "period_id": p["id"],
                    "periodo": p["nombre"],
                    "promedio": _avg(values),
                    "n": len(values),
                    "definitivo": bool(p.get("definitivo")),
                }
            )

    return {
        "code": "variacion_cursos_periodos",
        "scope": {"iddocente": iddocente, "period_id": period_id, "grade": grade},
        "comparisons": comparisons,
        "period_evolution": evolution,
        "note": (
            "Diferencias entre cursos o periodos son señales para revisar "
            "comparabilidad; no concluyen causalidad ni construyen rankings de docentes."
        ),
    }


# --------------------------- A04 balance ---------------------------

def evaluation_balance(
    db: Session, *, iddocente: int, period_id: Optional[int] = None
) -> Dict[str, Any]:
    rows = db.execute(
        text(
            """
            SELECT ga.id AS id_grado_asignatura,
                   a.nombre AS asignatura,
                   ga.porcentaje,
                   COUNT(DISTINCT act.id) AS actividades
            FROM acad_gradosasignaturas ga
            JOIN acad_asignaturas a ON a.id = ga.idasignatura
            LEFT JOIN acad_actividades act
              ON act.idgrados_asignatura = ga.id
             AND (:period_id IS NULL OR act.idperiodo = :period_id)
            WHERE ga.iddocente = :iddocente
              AND COALESCE(ga.estado, 'on') = 'on'
            GROUP BY ga.id, a.nombre, ga.porcentaje
            ORDER BY a.nombre
            """
        ),
        {"iddocente": iddocente, "period_id": period_id},
    ).mappings().all()

    findings = []
    for r in rows:
        pct = r["porcentaje"]
        if pct is None:
            status = "no_evaluable"
            reason = "La ponderación de la asignatura no está configurada."
        elif int(r["actividades"] or 0) <= 1:
            status = "requiere_revision"
            reason = "Una sola actividad concentra la evaluación de la asignatura."
        else:
            status = "cumple"
            reason = "Hay más de una actividad registrada."
        findings.append(
            {
                "asignatura": r["asignatura"],
                "porcentaje": float(pct) if pct is not None else None,
                "actividades": int(r["actividades"] or 0),
                "status": status,
                "reason": reason,
            }
        )
    return {
        "code": "equilibrio_evaluativo",
        "findings": findings,
        "note": (
            "Si existe una regla SIE verificable se reporta como hallazgo; sin "
            "regla es solo una recomendación de revisión. No se ajustan pesos."
        ),
    }


# --------------------------- A05 PDM effectiveness ---------------------------

def pdm_effectiveness(
    db: Session, *, iddocente: int, institution_id: str
) -> Dict[str, Any]:
    pdms = (
        db.query(PdmPlan)
        .filter(PdmPlan.institution_id == institution_id, PdmPlan.iddocente == iddocente)
        .all()
    )
    notes = repo.notes_for_teacher(db, iddocente)
    results = []
    for pdm in pdms:
        created = pdm.created_at
        before, after = [], []
        for n in notes:
            if n.get("nota") is None or n.get("fecha_creacion") is None:
                continue
            ts = n["fecha_creacion"]
            if isinstance(ts, str):
                try:
                    ts = datetime.fromisoformat(ts)
                except ValueError:
                    continue
            if created is None:
                continue
            if ts < created:
                before.append(float(n["nota"]))
            else:
                after.append(float(n["nota"]))
        results.append(
            {
                "pdm_id": pdm.id,
                "student_ref": pdm.student_ref,
                "competencia": pdm.competencia,
                "status": pdm.status,
                "before": {"n": len(before), "promedio": _avg(before)},
                "after": {"n": len(after), "promedio": _avg(after)},
                "insufficient_evidence": len(after) == 0,
            }
        )
    return {
        "code": "efectividad_pdm",
        "plans": results,
        "note": (
            "La comparación antes/después no prueba por sí sola el efecto causal "
            "del PDM; se requiere registro evaluativo de la misma competencia."
        ),
    }


# --------------------------- A06 competency gaps ---------------------------

def competency_gaps(
    db: Session, *, iddocente: int, period_id: Optional[int] = None, low_threshold: float = 3.0
) -> Dict[str, Any]:
    notes = repo.notes_for_teacher(db, iddocente, period_id=period_id)
    grouped: Dict[int, Dict[str, Any]] = {}
    for n in notes:
        if n.get("nota") is None:
            continue
        cid = n.get("competencia_id")
        if cid is None:
            continue
        bucket = grouped.setdefault(int(cid), {"values": [], "activities": set()})
        bucket["values"].append(float(n["nota"]))
        bucket["activities"].add(n.get("idactividad"))

    names: Dict[int, str] = {}
    if grouped:
        rows = db.execute(
            text(
                """
                SELECT pcn.id, pc.nombre
                FROM proc_competencias_niveleducativo pcn
                JOIN proc_competencias pc ON pc.id = pcn.idcompetencia
                WHERE pcn.id = ANY(:ids)
                """
            ),
            {"ids": list(grouped.keys())},
        ).mappings().all()
        names = {int(r["id"]): r["nombre"] for r in rows}

    items = []
    for cid, bucket in grouped.items():
        values = bucket["values"]
        low = [v for v in values if v < low_threshold]
        items.append(
            {
                "competencia": names.get(cid, f"Competencia {cid}"),
                "competencia_id": cid,
                "n": len(values),
                "promedio": _avg(values),
                "low_share": round(len(low) / len(values), 4) if values else None,
                "actividades": len(bucket["activities"]),
            }
        )
    items.sort(key=lambda x: (x["low_share"] or 0), reverse=True)
    recurrent = [i for i in items if (i["low_share"] or 0) >= 0.4 and i["actividades"] >= 2]
    return {
        "code": "competencias_dificultad",
        "competencies": items,
        "recurrent_difficulty": recurrent,
        "diagnosis_suggestion": (
            "Verificar saberes previos y preparar una secuencia de apoyo antes de avanzar."
            if recurrent
            else "No se detecta una dificultad recurrente con evidencia suficiente."
        ),
        "note": "Los errores específicos solo se infieren con respuestas o evidencias.",
    }


# --------------------------- A07 accessibility ---------------------------

def accessibility_plan(
    *, student_ref: str, supports: List[Any]
) -> Dict[str, Any]:
    if not supports:
        return {
            "available": False,
            "student_ref": student_ref,
            "reason": (
                "No hay apoyos pedagógicos autorizados registrados. No se infieren "
                "diagnósticos ni se reducen expectativas."
            ),
            "checklist": [],
        }
    checklist = []
    for s in supports:
        label = s if isinstance(s, str) else (s.get("name") or s.get("apoyo") or str(s))
        checklist.append(
            {
                "support": label,
                "instrument_adjustment": f"Aplicar '{label}' en el instrumento.",
                "evidence_required": "Registrar la aplicación del apoyo.",
            }
        )
    return {
        "available": True,
        "student_ref": student_ref,
        "checklist": checklist,
        "note": "Solo para el docente autorizado; no divulga caracterización en reportes generales.",
    }


# --------------------------- A08 evaluation load ---------------------------

def evaluation_load(
    db: Session, *, iddocente: int, period_id: Optional[int] = None
) -> Dict[str, Any]:
    acts = repo.teacher_activities(db, iddocente, period_id=period_id)
    by_key: Dict[tuple, List[Dict[str, Any]]] = {}
    missing_dates = 0
    for a in acts:
        d = _as_date(a.get("fechafin_actividad"))
        if d is None:
            missing_dates += 1
            continue
        by_key.setdefault((int(a["idgrados_grupos"]), d), []).append(a)
    overloaded = []
    for (gid, d), items in by_key.items():
        if len(items) > 1:
            overloaded.append(
                {
                    "grupo": f"{items[0].get('grado')} {items[0].get('grupo')}",
                    "fecha": d.isoformat(),
                    "actividades": [i.get("descripcion") for i in items],
                }
            )
    overloaded.sort(key=lambda x: len(x["actividades"]), reverse=True)
    return {
        "code": "carga_evaluaciones",
        "overloaded": overloaded,
        "missing_dates": missing_dates,
        "coverage_partial": missing_dates > 0,
        "note": "Sin agenda completa, la cobertura de carga es parcial.",
    }


# --------------------------- A11 teacher support ---------------------------

def teacher_support(
    db: Session, *, iddocente: int, institution_id: str, period_id: Optional[int] = None
) -> Dict[str, Any]:
    from app.copilot.curriculum import strategy_report

    strategies = strategy_report(
        db, iddocente=iddocente, institution_id=institution_id, period_id=period_id
    )
    gaps = competency_gaps(db, iddocente=iddocente, period_id=period_id)
    needs = []
    if strategies["predominant"] == "prueba escrita" and (strategies["predominant_share"] or 0) >= 0.6:
        needs.append("Ampliar la variedad de instrumentos de evaluación.")
    if gaps["recurrent_difficulty"]:
        needs.append("Diseñar apoyos para competencias con dificultad recurrente.")
    if not needs:
        needs.append("No se detectan necesidades con evidencia suficiente.")
    return {
        "code": "acompanamiento_docente",
        "needs": needs,
        "workshop": {
            "title": "Taller breve de evaluación por competencias",
            "agenda": [
                "Revisar ejemplos reales del área.",
                "Construir una rúbrica con niveles institucionales.",
                "Acordar una aplicación y su seguimiento.",
            ],
            "product": "Rúbrica y actividad aplicable.",
            "indicators": ["Aplicación registrada", "Seguimiento de evidencias"],
        }
        if needs
        else None,
        "note": "Una necesidad de apoyo no es una calificación del desempeño laboral.",
    }


# --------------------------- A12 recognition ---------------------------

def recognize_improvements(
    db: Session, *, iddocente: int, threshold: float = 0.3
) -> Dict[str, Any]:
    periods = repo.list_periods(db)
    evolution = []
    for p in periods:
        rows = repo.notes_for_teacher(db, iddocente, period_id=int(p["id"]))
        values = [float(r["nota"]) for r in rows if r.get("nota") is not None]
        if values:
            evolution.append(
                {"period_id": p["id"], "periodo": p["nombre"],
                 "promedio": _avg(values), "n": len(values)}
            )
    evolution.sort(key=lambda x: (x["period_id"] if isinstance(x["period_id"], int) else 0))
    improvements = []
    for prev, cur in zip(evolution, evolution[1:]):
        if prev["promedio"] is None or cur["promedio"] is None:
            continue
        delta = round(cur["promedio"] - prev["promedio"], 3)
        if delta >= threshold and prev["n"] >= 10 and cur["n"] >= 10:
            improvements.append(
                {
                    "from": prev["periodo"],
                    "to": cur["periodo"],
                    "delta": delta,
                    "n_before": prev["n"],
                    "n_after": cur["n"],
                }
            )
    return {
        "code": "reconocimiento_mejoras",
        "evolution": evolution,
        "improvements": improvements,
        "experience_sheet": {
            "title": "Documentar práctica asociada a la mejora",
            "fields": ["Práctica aplicada", "Evidencia", "Competencia", "Seguimiento"],
        }
        if improvements
        else None,
        "note": (
            "No se atribuye la mejora a una estrategia sin evidencia ni se "
            "comparten datos identificables innecesarios."
        ),
    }


def coordination_report(
    db: Session, *, iddocente: int, institution_id: str, period_id: Optional[int] = None
) -> Dict[str, Any]:
    from app.copilot.reporting import _evaluation_quality, indicators

    full_indicators = indicators(
        db, iddocente=iddocente, institution_id=institution_id,
        period_id=period_id,
    )
    return {
        "scope": {"iddocente": iddocente, "period_id": period_id},
        "indicators": {
            "reprobation": full_indicators["reprobation"],
            "strategies": full_indicators["strategies"],
            "convivencia": full_indicators["convivencia"],
            "attendance": full_indicators["attendance"],
            "permanence": full_indicators["permanence"],
        },
        "record_quality": _evaluation_quality(db, iddocente, period_id),
        "feedback": {
            "code": "retroalimentacion",
            "available": False,
            "reason": (
                "No hay un registro estructurado de retroalimentación; la ausencia "
                "de registro no prueba ausencia de retroalimentación real."
            ),
        },
        "accessibility": {
            "code": "accesibilidad",
            "available": False,
            "reason": (
                "Requiere apoyos pedagógicos autorizados registrados; no se infieren "
                "diagnósticos ni caracterización."
            ),
        },
        "variation": course_variation(db, iddocente=iddocente, period_id=period_id),
        "balance": evaluation_balance(db, iddocente=iddocente, period_id=period_id),
        "pdm_effectiveness": pdm_effectiveness(
            db, iddocente=iddocente, institution_id=institution_id
        ),
        "competency_gaps": competency_gaps(db, iddocente=iddocente, period_id=period_id),
        "evaluation_load": evaluation_load(db, iddocente=iddocente, period_id=period_id),
        "teacher_support": teacher_support(
            db, iddocente=iddocente, institution_id=institution_id, period_id=period_id
        ),
        "recognition": recognize_improvements(db, iddocente=iddocente),
    }
