"""Activity/result analysis (F03) with explicit limitations."""
from __future__ import annotations

import statistics
from typing import Any, Dict, List, Optional

from sqlalchemy.orm import Session

from app.copilot import repo


def analyze_activity(
    db: Session,
    *,
    iddocente: int,
    actividad: str,
    asignatura: Optional[str] = None,
    period_id: Optional[int] = None,
    low_threshold: float = 3.0,
    idactividad: Optional[int] = None,
) -> Dict[str, Any]:
    activities = repo.teacher_activities(db, iddocente, period_id=period_id)
    wanted = (actividad or "").strip().lower()
    if idactividad is not None:
        matches = [
            a for a in activities
            if int(a.get("idactividad") or 0) == int(idactividad)
        ]
    else:
        matches = [
            a
            for a in activities
            if wanted and wanted in str(a.get("descripcion", "")).strip().lower()
        ]
    if asignatura:
        subj = asignatura.strip().lower()
        matches = [a for a in matches if subj in str(a.get("asignatura", "")).lower()]

    if not matches:
        # Fallback: token overlap, so the agent can answer natural phrasings like
        # "¿cómo salió la actividad de ejemplo?" without an exact substring.
        import re as _re

        def _tokens(text: str) -> set[str]:
            return set(_re.findall(r"[a-z0-9]{4,}", (text or "").lower()))

        wanted_tokens = _tokens(wanted)
        scored = []
        for a in activities:
            if asignatura and asignatura.strip().lower() not in str(a.get("asignatura", "")).lower():
                continue
            desc_tokens = _tokens(str(a.get("descripcion", "")))
            score = len(wanted_tokens & desc_tokens)
            if score:
                scored.append((score, a))
        if scored:
            scored.sort(key=lambda x: x[0], reverse=True)
            matches = [scored[0][1]]

    if not matches:
        return {
            "available": False,
            "reason": f"No se encontró la actividad '{actividad}' en tu alcance.",
            "activity": actividad,
        }

    act = matches[0]
    notes = repo.activity_notes(db, int(act["idactividad"]), low_threshold)
    valid = [float(n["nota"]) for n in notes if n.get("nota") is not None]
    pending = [n for n in notes if n.get("nota") is None]

    if not valid:
        return {
            "available": False,
            "reason": "La actividad no tiene resultados válidos registrados.",
            "activity": act.get("descripcion"),
            "idactividad": act.get("idactividad"),
            "pending_records": len(pending),
        }

    n = len(valid)
    low = [v for v in valid if v < low_threshold]
    distribution = {
        "bajo": len(low),
        "satisfactorio": len([v for v in valid if low_threshold <= v < 4.0]),
        "alto": len([v for v in valid if v >= 4.0]),
    }
    stats = {
        "count": n,
        "mean": round(statistics.fmean(valid), 3),
        "median": round(statistics.median(valid), 3),
        "stdev": round(statistics.pstdev(valid), 3) if n > 1 else 0.0,
        "min": min(valid),
        "max": max(valid),
    }
    low_share = round(len(low) / n, 4)
    signal = (
        "concentración de dificultad" if low_share >= 0.4 else "distribución sin concentración crítica"
    )

    limitation = None
    # We only have global grades, not item-level responses.
    limitation = (
        "Sin instrumento ni respuestas por ítem: no se atribuye el resultado a "
        "preguntas concretas ni se calculan indicadores por ítem."
    )

    return {
        "available": True,
        "activity": act.get("descripcion"),
        "idactividad": act.get("idactividad"),
        "asignatura": act.get("asignatura"),
        "grupo": f"{act.get('grado')} {act.get('grupo')}",
        "period_id": act.get("idperiodo"),
        "valid_records": n,
        "pending_records": len(pending),
        "excluded": {"pending": len(pending)},
        "distribution": distribution,
        "low_share": low_share,
        "statistics": stats,
        "signal": signal,
        "limitation": limitation,
        "recommended_review": [
            "Alineación con la competencia",
            "Instrucciones y tiempo de aplicación",
            "Complejidad y accesibilidad",
        ],
        "note": (
            "Un resultado bajo es una señal para revisar, no una prueba de "
            "evaluación inadecuada."
        ),
        "source": "acad_actividades_notas",
    }


def feedback_draft(analysis: Dict[str, Any]) -> Dict[str, Any]:
    """Deterministic feedback draft that never invents item-level errors."""
    if not analysis.get("available"):
        return {
            "available": False,
            "reason": analysis.get("reason"),
            "draft": "",
        }
    stats = analysis["statistics"]
    dist = analysis["distribution"]
    draft = (
        f"En la actividad '{analysis['activity']}' se registraron "
        f"{analysis['valid_records']} resultados válidos. El promedio del grupo "
        f"fue {stats['mean']:.2f} y la mediana {stats['median']:.2f}. "
        f"{dist['bajo']} resultados se ubicaron por debajo del umbral; "
        f"{dist['alto']} alcanzaron nivel alto.\n\n"
        "Este resumen describe el desempeño global. Para señalar errores "
        "específicos necesitamos las respuestas por ítem o el instrumento."
    )
    return {
        "available": True,
        "draft": draft,
        "based_on": "resultados globales",
        "limitation": analysis.get("limitation"),
    }
