"""Coordination / Rectoría indicators and institutional reports.

Every indicator exposes numerator, denominator, exclusions and source. The
module refuses to equate low level, subject non-approval and annual
reprobation: each has its own availability and closure requirements.
"""
from __future__ import annotations

import io
import json
import zipfile
from datetime import date, datetime
from typing import Any, Dict, List, Optional

from sqlalchemy import text
from sqlalchemy.orm import Session

from app.copilot import repo
from app.copilot.models import NotificationDraft, ReportRadicado


def _period_info(db: Session, period_id: Optional[int]) -> Optional[Dict[str, Any]]:
    if period_id is None:
        return None
    return repo.resolve_period(db, period_id, None)


def _low_level_indicator(
    db: Session,
    iddocente: int,
    period_id: Optional[int],
    low_threshold: float,
    grade: Optional[str] = None,
) -> Dict[str, Any]:
    notes = repo.notes_for_teacher(db, iddocente, period_id=period_id)
    if grade:
        notes = [n for n in notes if str(n.get("grado", "")).strip() == grade.strip()]
    valid = [n for n in notes if n.get("nota") is not None]
    excluded = len(notes) - len(valid)
    low = [n for n in valid if float(n["nota"]) < low_threshold]
    return {
        "code": "nivel_bajo_corte",
        "label": "Nivel bajo al corte",
        "formula": (
            "resultados válidos en nivel bajo / resultados válidos evaluados "
            "del mismo corte y alcance × 100"
        ),
        "numerator": len(low),
        "denominator": len(valid),
        "value_pct": round(len(low) / len(valid) * 100, 2) if valid else None,
        "exclusions": {"registros_no_validos": excluded},
        "provisional": True,
        "source": "acad_actividades_notas",
        "note": (
            "Antes del cierre es una señal para acompañamiento; no presenta a "
            "un estudiante como reprobado definitivamente."
        ),
    }


def _subject_failure_indicator(
    db: Session,
    iddocente: int,
    period_id: Optional[int],
    passing_threshold: float,
    grade: Optional[str] = None,
) -> Dict[str, Any]:
    period = _period_info(db, period_id)
    closed = bool(period and period.get("definitivo"))
    notes = repo.notes_for_teacher(db, iddocente, period_id=period_id)
    if grade:
        notes = [n for n in notes if str(n.get("grado", "")).strip() == grade.strip()]

    by_student: Dict[tuple, List[float]] = {}
    for n in notes:
        if n.get("nota") is None:
            continue
        key = (str(n.get("asignatura")), n.get("idestumatricula"))
        by_student.setdefault(key, []).append(float(n["nota"]))

    results = []
    per_subject: Dict[str, Dict[str, Any]] = {}
    students_all = {idm for (_, idm) in by_student.keys()}
    students_failed = set()
    for (asignatura, idmatricula), grades in by_student.items():
        avg = sum(grades) / len(grades) if grades else None
        failed = avg is not None and avg < passing_threshold
        if failed:
            students_failed.add(idmatricula)
        bucket = per_subject.setdefault(
            asignatura, {"estudiantes": set(), "no_aprobados": set()}
        )
        bucket["estudiantes"].add(idmatricula)
        if failed:
            bucket["no_aprobados"].add(idmatricula)
        results.append(
            {
                "asignatura": asignatura,
                "idestumatricula": idmatricula,
                "promedio": round(avg, 3) if avg is not None else None,
                "no_aprobado": failed,
            }
        )

    by_subject = {
        name: {
            "estudiantes": len(b["estudiantes"]),
            "no_aprobados": len(b["no_aprobados"]),
            "value_pct": round(len(b["no_aprobados"]) / len(b["estudiantes"]) * 100, 2)
            if b["estudiantes"]
            else None,
        }
        for name, b in per_subject.items()
    }

    return {
        "code": "no_aprobacion_asignatura",
        "label": "No aprobación de asignatura",
        "formula": (
            "estudiantes con resultado final no aprobatorio confirmado / "
            "estudiantes con resultado final válido de esa asignatura × 100"
        ),
        # Aggregate avoids double counting: a student with two failing subjects
        # is counted once at the student level. Per-subject detail is below.
        "numerator": len(students_failed),
        "denominator": len(students_all),
        "value_pct": round(len(students_failed) / len(students_all) * 100, 2)
        if students_all
        else None,
        "provisional": not closed,
        "available": closed,
        "closed": closed,
        "source": "acad_actividades_notas",
        "exclusions": {"sin_resultado_valido": 0},
        "note": None
        if closed
        else "El periodo no está cerrado: el indicador es provisional y no confirmado.",
        "by_subject": by_subject,
        "detail_sample": results[:20],
    }


def _annual_reprobation_indicator() -> Dict[str, Any]:
    return {
        "code": "reprobacion_anual",
        "label": "Reprobación anual",
        "formula": (
            "estudiantes con decisión anual validada de no promoción / "
            "estudiantes con decisión anual válida de la cohorte × 100"
        ),
        "numerator": None,
        "denominator": None,
        "value_pct": None,
        "available": False,
        "status": "no_evaluable",
        "reason": (
            "Requiere decisiones anuales de promoción validadas por la institución; "
            "las notas por sí solas no permiten calcularlo."
        ),
        "source": "decisiones_anuales",
    }


def _recovery_indicator(
    db: Session, iddocente: int, period_id: Optional[int], passing_threshold: float
) -> Dict[str, Any]:
    sql = """
        SELECT r.idmatricula, r.idactividad, r.nota AS recuperacion,
               n.nota AS original
        FROM acad_actividades_notas_recuperaciones r
        JOIN acad_actividades_notas n
          ON n.idactividad = r.idactividad AND n.idmatricula = r.idmatricula
        JOIN acad_actividades act ON act.id = r.idactividad
        JOIN acad_gradosasignaturas ga ON ga.id = act.idgrados_asignatura
        WHERE ga.iddocente = :iddocente
    """
    params: Dict[str, Any] = {"iddocente": iddocente}
    if period_id is not None:
        sql += " AND act.idperiodo = :period_id"
        params["period_id"] = period_id
    rows = db.execute(text(sql), params).mappings().all()
    convocados = len(rows)
    evaluated = [r for r in rows if r["recuperacion"] is not None and r["original"] is not None]
    superadas = [
        r for r in evaluated
        if float(r["original"]) < passing_threshold <= float(r["recuperacion"])
    ]
    return {
        "code": "recuperacion_mejora",
        "label": "Recuperación y mejora",
        "formula": (
            "superación validada / casos efectivamente evaluados en recuperación × 100"
        ),
        "numerator": len(superadas),
        "denominator": len(evaluated),
        "value_pct": round(len(superadas) / len(evaluated) * 100, 2) if evaluated else None,
        "convocados": convocados,
        "pendientes": convocados - len(evaluated),
        "no_presentados": convocados - len(evaluated),
        "available": True,
        "source": "acad_actividades_notas_recuperaciones",
        "note": "Mejoría no equivale automáticamente a aprobación.",
    }


def _attendance_indicator(
    db: Session, iddocente: int, period_id: Optional[int]
) -> Dict[str, Any]:
    subjects = repo.teacher_subjects(db, iddocente)
    subject_ids = sorted({int(s["idasignatura"]) for s in subjects if s.get("idasignatura")})
    sql = """
        SELECT sa.attended, sa.not_attended, sa.late, sa.excuse
        FROM student_attendance sa
    """
    params: Dict[str, Any] = {}
    clauses = []
    if subject_ids:
        clauses.append("sa.subject_id = ANY(:subject_ids)")
        params["subject_ids"] = subject_ids
    if period_id is not None:
        clauses.append("sa.period_id = :period_id")
        params["period_id"] = period_id
    if clauses:
        sql += " WHERE " + " AND ".join(clauses)
    rows = db.execute(text(sql), params).mappings().all()
    total = len(rows)
    if total == 0:
        return {
            "code": "asistencia",
            "label": "Asistencia",
            "available": False,
            "reason": "Sin registros de asistencia para el alcance.",
            "value_pct": None,
        }
    present = sum(1 for r in rows if r["attended"])
    return {
        "code": "asistencia",
        "label": "Asistencia",
        "formula": "registros presentes / registros con asistencia registrada × 100",
        "numerator": present,
        "denominator": total,
        "value_pct": round(present / total * 100, 2),
        "available": True,
        "source": "student_attendance",
        "exclusions": {"nota": "la falta de registro no equivale a ausencia"},
    }


def _convivencia_indicator(
    db: Session, iddocente: int, period_id: Optional[int], low_threshold: float
) -> Dict[str, Any]:
    sql = """
        SELECT c.nota
        FROM acad_convivencia_docente c
        JOIN acad_gradosasignaturas ga ON ga.id = c.idgrados_asignatura
        WHERE ga.iddocente = :iddocente
          AND COALESCE(c.activo, true) = true
          AND c.nota IS NOT NULL
    """
    params: Dict[str, Any] = {"iddocente": iddocente}
    if period_id is not None:
        sql += " AND c.idperiodo = :period_id"
        params["period_id"] = period_id
    rows = db.execute(text(sql), params).mappings().all()
    values = [float(r["nota"]) for r in rows]
    if not values:
        return {
            "code": "convivencia",
            "label": "Convivencia",
            "available": False,
            "reason": "Sin registros de convivencia para el alcance.",
            "value_pct": None,
        }
    low = [v for v in values if v < low_threshold]
    return {
        "code": "convivencia",
        "label": "Convivencia",
        "formula": "registros de convivencia bajo el umbral / registros válidos × 100",
        "numerator": len(low),
        "denominator": len(values),
        "value_pct": round(len(low) / len(values) * 100, 2),
        "average": round(sum(values) / len(values), 3),
        "available": True,
        "source": "acad_convivencia_docente",
        "note": "Es una señal pedagógica para acompañamiento; no sanciona ni etiqueta.",
    }


def _permanence_indicator(db: Session) -> Dict[str, Any]:
    total = db.execute(text("SELECT COUNT(*) n FROM acad_estumatricula")).first()
    retiros = db.execute(
        text(
            "SELECT COUNT(*) n FROM acad_estumatricula_retiro "
            "WHERE COALESCE(estado,'on')='on'"
        )
    ).first()
    denom = int(total.n) if total else 0
    num = int(retiros.n) if retiros else 0
    return {
        "code": "permanencia",
        "label": "Retiros sobre matrícula",
        "formula": "retiros registrados / matrícula total × 100",
        "numerator": num,
        "denominator": denom,
        "value_pct": round(num / denom * 100, 2) if denom else None,
        "available": denom > 0,
        "source": "acad_estumatricula_retiro",
        "note": "Un retiro es un dato administrativo; no se infiere causalidad.",
    }


def _evaluation_quality(db: Session, iddocente: int, period_id: Optional[int]) -> Dict[str, Any]:
    activities = repo.teacher_activities(db, iddocente, period_id=period_id)
    activities = [a for a in activities if a.get("descripcion")]
    missing_competencia = 0
    for act in activities:
        # A missing competence link limits analysis; it never means the
        # activity is invalid, so it is reported as a data-quality signal.
        if act.get("competencia_id") is None:
            missing_competencia += 1
    # Pending = expected students without a valid record on past activities.
    pending_rows = repo.pending_by_activity(
        db, iddocente, datetime.utcnow().date(), period_id=period_id
    )
    pending_total = sum(int(r.get("pendientes") or 0) for r in pending_rows)
    return {
        "code": "calidad_registros",
        "total_actividades": len(activities),
        "actividades_sin_competencia": missing_competencia,
        "resultados_pendientes": pending_total,
        "actividades_con_pendientes": len(pending_rows),
        "sample": [
            {
                "idactividad": r.get("idactividad"),
                "actividad": r.get("descripcion"),
                "grupo": f"{r.get('grado')} {r.get('grupo')}",
                "asignatura": r.get("asignatura"),
                "esperados": int(r.get("esperados") or 0),
                "registrados": int(r.get("registrados") or 0),
                "pendientes": int(r.get("pendientes") or 0),
            }
            for r in pending_rows[:5]
        ],
        "source": "acad_actividades",
        "note": (
            "Un vacío no es cero. No se completan notas ni se inventan asociaciones."
        ),
    }


def learning_alerts(
    db: Session,
    *,
    iddocente: int,
    period_id: Optional[int],
    threshold: float = 3.0,
) -> Dict[str, Any]:
    """Notas-style learning alerts for the period.

    Separates: missing notes, low performance (student average), weak
    activities, declining performance, and activities with failing grades.
    """
    import statistics

    notes = repo.notes_for_teacher(db, iddocente, period_id=period_id)
    by_student: Dict[Any, List[Dict[str, Any]]] = {}
    for n in notes:
        if n.get("nota") is None:
            continue
        by_student.setdefault(n.get("idestumatricula"), []).append(n)

    at_risk = repo.students_below_threshold(
        db, iddocente, threshold=threshold, period_id=period_id
    )
    weak_activities: Dict[int, Dict[str, Any]] = {}
    declining = 0
    for sid, items in by_student.items():
        items.sort(
            key=lambda n: (
                n.get("fechafin_actividad") or date.min,
                n.get("idactividad") or 0,
            )
        )
        values = [float(n["nota"]) for n in items]
        avg = statistics.fmean(values) if values else None
        for n in items:
            value = float(n["nota"])
            if value < threshold or (avg is not None and avg - value >= 0.5):
                weak_activities[int(n["idactividad"])] = {
                    "idactividad": n.get("idactividad"),
                    "actividad": n.get("actividad"),
                    "asignatura": n.get("asignatura"),
                }
        if len(values) >= 2:
            last = values[-1]
            previous = statistics.fmean(values[:-1])
            if previous - last >= 0.3:
                declining += 1

    # Activities with failing grades (nota < threshold).
    by_activity: Dict[int, Dict[str, Any]] = {}
    for n in notes:
        if n.get("nota") is None or float(n["nota"]) >= threshold:
            continue
        activity_id = int(n["idactividad"])
        bucket = by_activity.setdefault(
            activity_id,
            {
                "idactividad": activity_id,
                "actividad": n.get("actividad"),
                "asignatura": n.get("asignatura"),
                "grupo": f"{n.get('grado')} {n.get('grupo')}".strip(),
                "reprobados": 0,
            },
        )
        bucket["reprobados"] += 1
    failing = sorted(
        by_activity.values(), key=lambda x: x["reprobados"], reverse=True
    )

    missing = repo.missing_notes_summary(
        db, iddocente, period_id, datetime.utcnow().date()
    )

    methodologies = []
    if failing:
        methodologies.append(
            "Revisar alineación, instrucciones y tiempo de las actividades con "
            "más reprobados."
        )
    if any(v >= 2 for v in [len(weak_activities)]):
        methodologies.append(
            "Usar rúbricas y evaluación formativa con retroalimentación antes del cierre."
        )
    if declining:
        methodologies.append(
            "Revisar la tendencia reciente de los estudiantes y ofrecer refuerzo oportuno."
        )
    if len(weak_activities) > 3:
        methodologies.append(
            "Variar instrumentos si predominan pruebas escritas."
        )
    if not methodologies:
        methodologies.append(
            "No se detectan señales de alerta con evidencia suficiente."
        )

    # Per-subject breakdown (same concepts, scoped to each subject).
    per_subject: List[Dict[str, Any]] = []
    subjects = sorted({str(n.get("asignatura")) for n in notes if n.get("nota") is not None})
    for subject in subjects:
        sub_notes = [n for n in notes if str(n.get("asignatura")) == subject]
        sub_by_student: Dict[Any, List[Dict[str, Any]]] = {}
        for n in sub_notes:
            if n.get("nota") is None:
                continue
            sub_by_student.setdefault(n.get("idestumatricula"), []).append(n)
        sub_weak: Dict[int, Dict[str, Any]] = {}
        sub_declining = 0
        sub_at_risk = 0
        for sid, items in sub_by_student.items():
            items.sort(
                key=lambda n: (
                    n.get("fechafin_actividad") or date.min,
                    n.get("idactividad") or 0,
                )
            )
            values = [float(n["nota"]) for n in items]
            avg = statistics.fmean(values) if values else None
            if avg is not None and avg < threshold:
                sub_at_risk += 1
            for n in items:
                value = float(n["nota"])
                if value < threshold or (avg is not None and avg - value >= 0.5):
                    sub_weak[int(n["idactividad"])] = {
                        "idactividad": n.get("idactividad"),
                        "actividad": n.get("actividad"),
                    }
            if len(values) >= 2:
                previous = statistics.fmean(values[:-1])
                if previous - values[-1] >= 0.3:
                    sub_declining += 1
        sub_failing: Dict[int, Dict[str, Any]] = {}
        for n in sub_notes:
            if n.get("nota") is None or float(n["nota"]) >= threshold:
                continue
            aid = int(n["idactividad"])
            bucket = sub_failing.setdefault(
                aid,
                {
                    "idactividad": aid,
                    "actividad": n.get("actividad"),
                    "reprobados": 0,
                },
            )
            bucket["reprobados"] += 1
        failing_list = sorted(
            sub_failing.values(), key=lambda x: x["reprobados"], reverse=True
        )
        sub_missing = repo.missing_notes_summary(
            db, iddocente, period_id, datetime.utcnow().date(),
            asignatura=subject,
        )
        per_subject.append(
            {
                "asignatura": subject,
                "faltan_notas": sub_missing,
                "bajo_rendimiento": sub_at_risk,
                "actividades_debiles": len(sub_weak),
                "rendimiento_bajo": sub_declining,
                "actividades_con_reprobados": failing_list[:5],
                "total_actividades_con_reprobados": len(failing_list),
            }
        )
    per_subject.sort(
        key=lambda x: (-x["bajo_rendimiento"], x["asignatura"])
    )

    return {
        "code": "alertas_notas",
        "period_id": period_id,
        "por_materia": per_subject,
        "threshold": threshold,
        "faltan_notas": missing,
        "bajo_rendimiento": {
            "definicion": "promedio del estudiante < umbral",
            "estudiantes": len(at_risk),
            "lista": at_risk[:10],
        },
        "actividades_debiles": {
            "definicion": "nota < umbral o al menos 0.5 bajo el promedio del estudiante",
            "count": len(weak_activities),
            "actividades": list(weak_activities.values())[:10],
        },
        "rendimiento_bajo": {
            "definicion": "caída >= 0.3 entre la última nota y el promedio anterior",
            "estudiantes": declining,
        },
        "actividades_con_reprobados": failing[:10],
        "total_actividades_con_reprobados": len(failing),
        "metodologias": methodologies,
        "cta": (
            "Pregunta por 'reprobados y metodologías' o toca un nombre para "
            "material de apoyo."
        ),
        "source": "acad_actividades_notas",
    }


def period_analysis(
    db: Session,
    *,
    iddocente: int,
    period_id: Optional[int] = None,
    low_threshold: float = 3.0,
) -> Dict[str, Any]:
    """Analysis of the latest period with data (or an explicit period)."""
    import statistics

    from app.copilot.agent import resolve_teacher_period

    period = resolve_teacher_period(db, iddocente, period_id)
    if period is None:
        return {
            "code": "analisis_periodo_vigente",
            "available": False,
            "reason": "No hay periodos configurados.",
        }
    pid = int(period["id"])
    notes = repo.notes_for_teacher(db, iddocente, period_id=pid)
    valid = [float(n["nota"]) for n in notes if n.get("nota") is not None]
    if not valid:
        return {
            "code": "analisis_periodo_vigente",
            "available": False,
            "period": {
                "id": pid,
                "nombre": period.get("nombre"),
                "fecha_inicio": str(period.get("fecha_inicio")),
                "fecha_fin": str(period.get("fecha_fin")),
                "definitivo": bool(period.get("definitivo")),
            },
            "reason": "El periodo no tiene resultados válidos registrados.",
        }

    at_risk = repo.students_below_threshold(
        db, iddocente, threshold=low_threshold, period_id=pid
    )
    low = repo.low_grade_summary(
        db, iddocente, period_id=pid, threshold=low_threshold
    )
    pending_rows = repo.pending_by_activity(
        db, iddocente, datetime.utcnow().date(), period_id=pid
    )
    subjects: Dict[str, Dict[str, Any]] = {}
    student_subject: Dict[tuple, List[float]] = {}
    for n in notes:
        if n.get("nota") is None:
            continue
        name = str(n.get("asignatura"))
        bucket = subjects.setdefault(
            name, {"values": [], "students": set(), "low": 0, "groups": set()}
        )
        value = float(n["nota"])
        bucket["values"].append(value)
        bucket["students"].add(n.get("idestumatricula"))
        if value < low_threshold:
            bucket["low"] += 1
        group = f"{n.get('grado')} {n.get('grupo')}".strip()
        if group:
            bucket["groups"].add(group)
        student_subject.setdefault(
            (n.get("idestumatricula"), name), []
        ).append(value)
    subject_risk = []
    for (sid, subject), values in student_subject.items():
        avg = sum(values) / len(values) if values else None
        if avg is not None and avg < low_threshold:
            subject_risk.append(
                {
                    "idestumatricula": sid,
                    "asignatura": subject,
                    "promedio": round(avg, 2),
                }
            )
    subject_risk_ids = {r["idestumatricula"] for r in subject_risk}
    subject_rows = sorted(
        (
            {
                "asignatura": name,
                "promedio": round(sum(b["values"]) / len(b["values"]), 3),
                "notas_validas": len(b["values"]),
                "estudiantes": len(b["students"]),
                "notas_bajas": b["low"],
                "min": min(b["values"]),
                "max": max(b["values"]),
                "grupos": sorted(b["groups"]),
                "n": len(b["values"]),
            }
            for name, b in subjects.items()
        ),
        key=lambda x: x["promedio"],
    )
    distribution = {
        "bajo": len([v for v in valid if v < low_threshold]),
        "satisfactorio": len([v for v in valid if low_threshold <= v < 4.0]),
        "alto": len([v for v in valid if v >= 4.0]),
    }
    return {
        "code": "analisis_periodo_vigente",
        "available": True,
        "period": {
            "id": pid,
            "nombre": period.get("nombre"),
            "fecha_inicio": str(period.get("fecha_inicio")),
            "fecha_fin": str(period.get("fecha_fin")),
            "definitivo": bool(period.get("definitivo")),
        },
        "valid_records": len(valid),
        "students": len({n.get("idestumatricula") for n in notes if n.get("nota") is not None}),
        "average": round(statistics.fmean(valid), 3),
        "median": round(statistics.median(valid), 3),
        "stdev": round(statistics.pstdev(valid), 3) if len(valid) > 1 else 0.0,
        "min": min(valid),
        "max": max(valid),
        "distribution": distribution,
        "distribution_unit": "registros válidos (notas), no estudiantes",
        "at_risk": {
            "definition": "promedio del estudiante < umbral",
            "count": len(at_risk),
            "students": [
                {
                    "idmatricula": s.get("idmatricula"),
                    "nombre": s.get("nombre"),
                    "grupo": f"{s.get('grado')} {s.get('grupo')}",
                    "promedio": s.get("promedio"),
                }
                for s in at_risk[:20]
            ],
        },
        "low_notes": {
            "definition": "nota individual < umbral (no es lo mismo que riesgo)",
            **low,
        },
        "pending": {
            "count": sum(int(r.get("pendientes") or 0) for r in pending_rows),
            "activities": len(pending_rows),
        },
        "subjects": subject_rows,
        "students_with_subject_below": {
            "definition": "estudiante con al menos una materia con promedio < umbral",
            "count": len(subject_risk_ids),
            "students": subject_risk[:20],
        },
        "alertas_notas": learning_alerts(
            db, iddocente=iddocente, period_id=pid, threshold=low_threshold
        ),
        "threshold": low_threshold,
        "limitations": [
            "La distribución cuenta notas individuales, no estudiantes.",
            "Un promedio de estudiante bajo no equivale a una nota individual baja.",
            "Los registros pendientes no se cuentan como cero.",
        ],
        "note": (
            "El análisis usa el periodo con datos más reciente; si el periodo "
            "no está cerrado, sus indicadores son provisionales."
        ),
        "source": "acad_actividades_notas",
    }


def indicators(
    db: Session,
    *,
    iddocente: int,
    institution_id: str = "default",
    period_id: Optional[int] = None,
    low_threshold: float = 3.0,
    passing_threshold: float = 3.0,
    grade: Optional[str] = None,
) -> Dict[str, Any]:
    from app.copilot.curriculum import strategy_report

    return {
        "generated_at": datetime.utcnow().isoformat(),
        "scope": {"iddocente": iddocente, "period_id": period_id, "grade": grade},
        "thresholds": {
            "low": low_threshold,
            "passing": passing_threshold,
        },
        "reprobation": {
            "nivel_bajo_corte": _low_level_indicator(
                db, iddocente, period_id, low_threshold, grade
            ),
            "no_aprobacion_asignatura": _subject_failure_indicator(
                db, iddocente, period_id, passing_threshold, grade
            ),
            "reprobacion_anual": _annual_reprobation_indicator(),
            "recuperacion_mejora": _recovery_indicator(
                db, iddocente, period_id, passing_threshold
            ),
        },
        "coverage": _evaluation_quality(db, iddocente, period_id),
        "strategies": strategy_report(
            db, iddocente=iddocente, institution_id=institution_id,
            period_id=period_id,
        ),
        "attendance": _attendance_indicator(db, iddocente, period_id),
        "permanence": _permanence_indicator(db),
        "convivencia": _convivencia_indicator(db, iddocente, period_id, low_threshold),
        "warnings": [
            "Los conceptos nivel bajo, no aprobación y reprobación anual no son equivalentes.",
        ],
    }


def prepare_package(
    db: Session,
    *,
    iddocente: int,
    period_id: Optional[int],
    period_label: Optional[str],
    report_type: str,
    snapshot_payload: Optional[Dict[str, Any]] = None,
    snapshot_id: Optional[int] = None,
) -> Dict[str, Any]:
    data = snapshot_payload or indicators(db, iddocente=iddocente, period_id=period_id)
    manifest = {
        "report_type": report_type,
        "period_id": period_id,
        "period_label": period_label,
        "snapshot_id": snapshot_id,
        "generated_at": datetime.utcnow().isoformat(),
        "status": "preparado",
        "message": (
            "Paquete preparado para revisión. La preparación no acredita el envío "
            "ni el radicado."
        ),
        "indicators": data,
    }
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("indicadores.json", json.dumps(manifest, ensure_ascii=False, indent=2, default=str))
        zf.writestr(
            "README.txt",
            "Paquete de reporte preparado por MariAI.\n"
            "Debe revisarse y radicarse formalmente antes de declararlo enviado.\n",
        )
    base = f"reporte_{report_type}_{period_id or 'todos'}"
    return {
        "filename": f"{base}.zip",
        "content": buf.getvalue(),
        "status": "preparado",
        "summary": {
            "low_level_pct": data["reprobation"]["nivel_bajo_corte"]["value_pct"],
            "subject_failure_pct": data["reprobation"]["no_aprobacion_asignatura"]["value_pct"],
            "annual_available": data["reprobation"]["reprobacion_anual"]["available"],
            "coverage": data["coverage"],
        },
        "note": "No se declara éxito de envío sin respuesta verificable.",
    }


def register_radicado(
    db: Session,
    *,
    institution_id: str,
    report_type: str,
    period_label: Optional[str],
    radicado_number: str,
    filename: str,
    evidence: Dict[str, Any],
    actor: str,
) -> Dict[str, Any]:
    if not (radicado_number or "").strip():
        raise ValueError("El número de radicado es requerido.")
    row = ReportRadicado(
        institution_id=institution_id,
        report_type=report_type,
        period_label=period_label,
        filename=filename,
        radicado_number=radicado_number.strip(),
        evidence=evidence or {},
        status="radicado_registrado",
        created_by=actor or None,
    )
    db.add(row)
    db.flush()
    return {
        "id": row.id,
        "status": row.status,
        "radicado_number": row.radicado_number,
        "note": "Radicado registrado. No se marca como envío exitoso sin verificación.",
    }


def dashboard(
    db: Session,
    *,
    iddocente: int,
    institution_id: str,
    period_id: Optional[int] = None,
) -> Dict[str, Any]:
    from app.copilot.institutional import context_summary
    from app.copilot.proactive import list_recommendations

    recs = list_recommendations(
        db, iddocente=iddocente, institution_id=institution_id,
        period_id=period_id,
    )
    context = context_summary(db, institution_id)
    acts = repo.teacher_activities(db, iddocente, period_id=period_id)
    today = datetime.utcnow().date()
    upcoming = []
    for act in acts:
        d = act.get("fechafin_actividad")
        if d is None:
            continue
        try:
            parsed = datetime.fromisoformat(str(d)).date()
        except ValueError:
            continue
        if parsed >= today:
            upcoming.append(
                {
                    "idactividad": act.get("idactividad"),
                    "descripcion": act.get("descripcion"),
                    "fecha": parsed.isoformat(),
                    "grupo": f"{act.get('grado')} {act.get('grupo')}",
                    "asignatura": act.get("asignatura"),
                }
            )
    upcoming.sort(key=lambda x: x["fecha"])
    return {
        "recommendations": recs,
        "agenda": upcoming[:20],
        "obligations": context.get("obligations", []),
        "deadlines": context.get("deadlines", []),
        "limits": context.get("limits", []),
        "counts": {
            "actividades_proximas": len(upcoming),
            "alertas_activas": recs["active"],
        },
    }


def create_notification_draft(
    db: Session,
    *,
    iddocente: int,
    institution_id: str,
    channel: str,
    recipients: List[Dict[str, Any]],
    body: str,
) -> Dict[str, Any]:
    row = NotificationDraft(
        institution_id=institution_id,
        iddocente=iddocente,
        channel=channel,
        recipients=recipients,
        body=body,
        status="borrador",
    )
    db.add(row)
    db.flush()
    return {
        "id": row.id,
        "status": row.status,
        "channel": row.channel,
        "recipients": row.recipients,
        "body": row.body,
        "note": "Borrador: requiere aprobación; no se envía automáticamente.",
    }


def finalize_notification(
    db: Session,
    notification: NotificationDraft,
    *,
    approve: bool,
    verified_sent: bool,
    evidence: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    if verified_sent and not approve:
        raise ValueError("No se puede marcar como enviado sin aprobación.")
    if verified_sent and not (evidence or {}):
        raise ValueError(
            "No se declara un envío exitoso sin evidencia verificable del canal."
        )
    if verified_sent:
        notification.status = "enviado_verificado"
        notification.verified_sent = True
        notification.evidence = evidence or {}
    elif approve:
        notification.status = "aprobado"
        notification.approved_by = "docente"
    else:
        notification.status = "borrador"
    db.flush()
    return {
        "id": notification.id,
        "status": notification.status,
        "verified_sent": notification.verified_sent,
        "evidence": notification.evidence,
    }


def get_grades_by_subject(
    db: Session,
    iddocente: int,
    asignatura: str,
    grupo: Optional[str] = None,
    period_id: Optional[int] = None,
) -> Dict[str, Any]:
    """Resumen de calificaciones por asignatura."""
    sql = """
        SELECT
            a.asignatura,
            g.grado,
            gr.grupo,
            COUNT(DISTINCT an.idmatricula) as estudiantes_evaluados,
            COUNT(DISTINCT a.id) as actividades,
            AVG(CAST(COALESCE(an.nota, 0) AS FLOAT)) as promedio,
            MIN(CAST(COALESCE(an.nota, 0) AS FLOAT)) as minimo,
            MAX(CAST(COALESCE(an.nota, 0) AS FLOAT)) as maximo
        FROM acad_carga_docente cd
        JOIN acad_grados_grupos gr ON cd.id_grados_grupos = gr.id
        JOIN acad_grados g ON gr.id_grado = g.id
        LEFT JOIN acad_actividades a ON a.id_grados_grupos = gr.id AND cd.idasignatura = a.idasignatura
        LEFT JOIN acad_actividades_notas an ON an.idactividad = a.id
        WHERE cd.iddocente = :iddocente AND cd.asignatura ILIKE :asignatura
    """
    params = {"iddocente": iddocente, "asignatura": f"%{asignatura}%"}
    if grupo:
        sql += " AND CONCAT(g.grado, gr.grupo) ILIKE :grupo"
        params["grupo"] = f"%{grupo}%"
    if period_id is not None:
        sql += " AND a.idperiodo = :period_id"
        params["period_id"] = period_id
    sql += " GROUP BY a.asignatura, g.grado, gr.grupo ORDER BY g.grado, gr.grupo"
    rows = db.execute(text(sql), params).mappings().all()
    return {
        "asignatura": asignatura,
        "grupo": grupo,
        "resumenes": [
            {
                "asignatura": r["asignatura"],
                "grupo": f"{r['grado']} {r['grupo']}",
                "estudiantes_evaluados": int(r["estudiantes_evaluados"] or 0),
                "actividades": int(r["actividades"] or 0),
                "promedio": float(r["promedio"] or 0),
                "rango": f"{float(r['minimo'] or 0):.1f} - {float(r['maximo'] or 0):.1f}",
            }
            for r in rows
        ] if rows else [],
    }


def period_comparison(
    db: Session,
    *,
    iddocente: int,
    last: int = 4,
    low_threshold: float = 3.0,
) -> Dict[str, Any]:
    """Compare the teacher's last periods with valid results."""
    import statistics

    periods = repo.list_periods(db)
    rows: List[Dict[str, Any]] = []
    for p in periods:
        pid = int(p["id"])
        notes = repo.notes_for_teacher(db, iddocente, period_id=pid)
        valid = [float(n["nota"]) for n in notes if n.get("nota") is not None]
        if not valid:
            continue
        by_student: Dict[Any, List[float]] = {}
        for n in notes:
            if n.get("nota") is None:
                continue
            by_student.setdefault(n.get("idestumatricula"), []).append(float(n["nota"]))
        averages = [sum(v) / len(v) for v in by_student.values()]
        rows.append(
            {
                "period_id": pid,
                "periodo": p.get("nombre"),
                "fecha_inicio": str(p.get("fecha_inicio")),
                "fecha_fin": str(p.get("fecha_fin")),
                "definitivo": bool(p.get("definitivo")),
                "notas_validas": len(valid),
                "estudiantes": len(by_student),
                "promedio": round(statistics.fmean(valid), 3),
                "min": min(valid),
                "max": max(valid),
                "notas_bajas": len([v for v in valid if v < low_threshold]),
                "estudiantes_en_riesgo": len([a for a in averages if a < low_threshold]),
            }
        )
    rows.sort(key=lambda r: (r.get("fecha_inicio") or ""))
    rows = rows[-last:]
    trend = None
    if len(rows) >= 2:
        delta = round(rows[-1]["promedio"] - rows[-2]["promedio"], 3)
        trend = {
            "from": rows[-2]["periodo"],
            "to": rows[-1]["periodo"],
            "delta": delta,
            "direction": "mejora" if delta > 0 else "descenso" if delta < 0 else "estable",
        }
    return {
        "code": "comparacion_periodos",
        "periods": rows,
        "trend": trend,
        "note": (
            "La comparación usa periodos con resultados válidos y escalas "
            "compatibles. Una diferencia no prueba causalidad."
        ),
        "source": "acad_actividades_notas",
    }
