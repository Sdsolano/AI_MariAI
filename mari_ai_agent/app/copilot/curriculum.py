"""Curriculum coverage (F02) and evaluation-strategy classification (A02)."""
from __future__ import annotations

import re
import unicodedata
from typing import Any, Dict, List, Optional

from sqlalchemy.orm import Session

from app.copilot import repo
from app.copilot.models import ActivityClassification, CurriculumEvidence

STRATEGY_KEYWORDS = {
    "prueba escrita": ("prueba", "examen", "quiz", "evaluacion escrita", "test"),
    "oralidad": ("oral", "exposicion", "sustentacion", "debate"),
    "proyecto": ("proyecto", "investigacion", "abp"),
    "práctica": ("practica", "laboratorio", "ejercicio", "taller"),
    "portafolio": ("portafolio", "bitacora", "diario"),
    "observación": ("observacion", "lista de chequeo", "registro"),
}

INSTRUMENT_KEYWORDS = {
    "rúbrica": ("rubrica", "rúbrica"),
    "lista de chequeo": ("lista de chequeo", "checklist"),
    "prueba": ("prueba", "examen", "quiz"),
}


def _fold(text: str) -> str:
    text = (text or "").strip().lower()
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", text)


def _tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]{4,}", _fold(text))}


def heuristic_classify(description: str) -> Dict[str, str]:
    folded = _fold(description)
    strategy = "prueba escrita"
    for name, kws in STRATEGY_KEYWORDS.items():
        if any(k in folded for k in kws):
            strategy = name
            break
    instrument = "prueba escrita"
    for name, kws in INSTRUMENT_KEYWORDS.items():
        if any(k in folded for k in kws):
            instrument = name
            break
    return {"strategy": strategy, "instrument": instrument}


def _topic_match(act_description: str, topic: Dict[str, Any]) -> bool:
    name = str(topic.get("tema") or topic.get("topic") or "").strip()
    if not name:
        return False
    wanted = _tokens(name) | _tokens(str(topic.get("competencia", "")))
    hay = _tokens(act_description)
    if wanted and (wanted & hay):
        return True
    return bool(_fold(name) and _fold(name) in _fold(act_description))


def coverage(
    db: Session,
    *,
    iddocente: int,
    institution_id: str,
    period_id: Optional[int] = None,
) -> Dict[str, Any]:
    malla = repo.active_doc(db, institution_id, "malla")
    if not malla:
        return {
            "available": False,
            "reason": "No hay malla curricular activa vinculada.",
            "topics": [],
            "indicators": {},
        }

    topics = (malla.meta or {}).get("topics") or []
    activities = repo.teacher_activities(db, iddocente, period_id=period_id)
    confirmations = (
        db.query(CurriculumEvidence)
        .filter(
            CurriculumEvidence.institution_id == institution_id,
            CurriculumEvidence.iddocente == iddocente,
        )
        .all()
    )
    confirmed = {(c.topic, c.stage) for c in confirmations}

    classified = {
        c.idactividad: c
        for c in db.query(ActivityClassification)
        .filter(
            ActivityClassification.institution_id == institution_id,
            ActivityClassification.iddocente == iddocente,
        )
        .all()
    }

    rows: List[Dict[str, Any]] = []
    documented = 0
    evaluable_total = 0
    evaluated_ok = 0
    for topic in topics:
        name = str(topic.get("tema") or topic.get("topic") or "").strip()
        if not name:
            continue
        matches = [
            act
            for act in activities
            if _topic_match(str(act.get("descripcion", "")), topic)
        ]
        evaluated = False
        evidencias = []
        for act in matches:
            notes = repo.activity_notes(db, int(act["idactividad"]))
            valid = [n for n in notes if n.get("nota") is not None]
            if valid:
                evaluated = True
                evidencias.append(
                    {
                        "actividad": act.get("descripcion"),
                        "idactividad": act.get("idactividad"),
                        "resultados_validos": len(valid),
                    }
                )
        trabajado = (name, "trabajado") in confirmed
        if trabajado:
            documented += 1
        evaluable_total += 1
        if evaluated:
            evaluated_ok += 1

        rows.append(
            {
                "tema": name,
                "competencia": topic.get("competencia"),
                "semana": topic.get("semana"),
                "planeado": True,
                "trabajado": True if trabajado else None,
                "trabajado_confirmado": trabajado,
                "evaluado": evaluated,
                "actividades": [
                    {"idactividad": a.get("idactividad"), "descripcion": a.get("descripcion")}
                    for a in matches
                ],
                "evidencias": evidencias,
                "note": None
                if trabajado
                else "Sin confirmación docente de ejecución; una nota no lo demuestra.",
            }
        )

    return {
        "available": True,
        "malla": malla.name,
        "malla_version": malla.version,
        "period_id": period_id,
        "topics": rows,
        "indicators": {
            "avance_documentado": {
                "formula": "temas con ejecución confirmada / temas previstos",
                "numerator": documented,
                "denominator": len(rows),
                "value": round(documented / len(rows), 4) if rows else None,
                "exclusions": "Temas sin confirmación docente no cuentan como incumplimiento.",
            },
            "cobertura_evaluada": {
                "formula": "competencias con evidencia evaluativa / competencias exigibles",
                "numerator": evaluated_ok,
                "denominator": evaluable_total,
                "value": round(evaluated_ok / evaluable_total, 4) if evaluable_total else None,
                "exclusions": "Actividades sin resultados válidos no cuentan como evaluadas.",
            },
        },
        "source": f"malla:{malla.name} v{malla.version}",
    }


def confirm_evidence(
    db: Session,
    *,
    iddocente: int,
    institution_id: str,
    topic: str,
    competencia: str = "",
    stage: str = "trabajado",
    evidence: Optional[str] = None,
    confirmed_by: Optional[str] = None,
) -> Dict[str, Any]:
    stage = (stage or "").strip().lower()
    if stage not in {"trabajado", "evaluado"}:
        raise ValueError("stage debe ser 'trabajado' o 'evaluado'.")
    existing = (
        db.query(CurriculumEvidence)
        .filter(
            CurriculumEvidence.institution_id == institution_id,
            CurriculumEvidence.iddocente == iddocente,
            CurriculumEvidence.topic == topic,
            CurriculumEvidence.stage == stage,
        )
        .first()
    )
    if existing:
        existing.evidence = evidence
        existing.competencia = competencia or existing.competencia
        existing.confirmed_by = confirmed_by or existing.confirmed_by
        row = existing
    else:
        row = CurriculumEvidence(
            institution_id=institution_id,
            iddocente=iddocente,
            topic=topic,
            competencia=competencia,
            stage=stage,
            evidence=evidence,
            confirmed_by=confirmed_by,
        )
        db.add(row)
    db.flush()
    return {
        "id": row.id,
        "topic": row.topic,
        "stage": row.stage,
        "evidence": row.evidence,
        "confirmed_by": row.confirmed_by,
    }


def classify_activity(
    db: Session,
    *,
    iddocente: int,
    institution_id: str,
    idactividad: int,
    strategy: str,
    instrument: str,
    competencia: str = "",
    weight: Optional[float] = None,
    confirmed_by: Optional[str] = None,
) -> Dict[str, Any]:
    existing = (
        db.query(ActivityClassification)
        .filter(
            ActivityClassification.institution_id == institution_id,
            ActivityClassification.iddocente == iddocente,
            ActivityClassification.idactividad == idactividad,
        )
        .first()
    )
    if existing:
        existing.strategy = strategy
        existing.instrument = instrument
        existing.competencia = competencia or existing.competencia
        existing.weight = weight if weight is not None else existing.weight
        existing.confirmed_by = confirmed_by or existing.confirmed_by
        row = existing
    else:
        row = ActivityClassification(
            institution_id=institution_id,
            iddocente=iddocente,
            idactividad=idactividad,
            strategy=strategy,
            instrument=instrument,
            competencia=competencia,
            weight=weight,
            confirmed_by=confirmed_by,
        )
        db.add(row)
    db.flush()
    return {
        "idactividad": row.idactividad,
        "strategy": row.strategy,
        "instrument": row.instrument,
        "weight": row.weight,
    }


def strategy_report(
    db: Session,
    *,
    iddocente: int,
    institution_id: str,
    period_id: Optional[int] = None,
) -> Dict[str, Any]:
    activities = repo.teacher_activities(db, iddocente, period_id=period_id)
    classified = {
        c.idactividad: c
        for c in db.query(ActivityClassification)
        .filter(
            ActivityClassification.institution_id == institution_id,
            ActivityClassification.iddocente == iddocente,
        )
        .all()
    }

    distribution: Dict[str, int] = {}
    unclassified = 0
    rows = []
    for act in activities:
        cls = classified.get(int(act["idactividad"]))
        if cls:
            strategy = cls.strategy
            instrument = cls.instrument
            confirmed = True
        else:
            guess = heuristic_classify(str(act.get("descripcion", "")))
            strategy = guess["strategy"]
            instrument = guess["instrument"]
            confirmed = False
            unclassified += 1
        distribution[strategy] = distribution.get(strategy, 0) + 1
        rows.append(
            {
                "idactividad": act["idactividad"],
                "descripcion": act.get("descripcion"),
                "strategy": strategy,
                "instrument": instrument,
                "confirmed": confirmed,
            }
        )

    predominant = max(distribution, key=distribution.get) if distribution else None
    total = len(activities)
    limitation = None
    if total == 0:
        limitation = "No hay actividades registradas en el alcance."
    elif unclassified:
        limitation = (
            f"{unclassified} de {total} actividades usan clasificación inferida; "
            "el docente debe confirmarla."
        )
    return {
        "total_actividades": total,
        "distribution": distribution,
        "predominant": predominant,
        "predominant_share": round(distribution[predominant] / total, 4)
        if predominant and total
        else None,
        "unclassified": unclassified,
        "limitation": limitation,
        "activities": rows,
        "note": (
            "Una categoría predominante invita a revisar su pertinencia; "
            "no demuestra por sí sola mala práctica."
        ),
    }
