"""Verificación pedagógica previa del borrador, con fuentes y reglas vigentes."""
from __future__ import annotations

from typing import Any, Dict, List

from sqlalchemy.orm import Session

from app.copilot import repo as copilot_repo
from app.teacher_agent.models import TaDraft


def _check(
    check_id: str, label: str, ok: bool, detail: str,
    *, level: str = "blocking", source: Any = None,
) -> Dict[str, Any]:
    status = "ok" if ok else ("warning" if level == "warning" else "block")
    return {
        "id": check_id, "label": label, "status": status,
        "detail": detail, "source": source or {},
    }


def verify_draft(
    db: Session, *, draft: TaDraft, institution_id: str,
) -> Dict[str, Any]:
    content = draft.content or {}
    context = content.get("context") or {}
    checks: List[Dict[str, Any]] = []

    purpose = str(content.get("purpose") or "").strip()
    checks.append(_check(
        "proposito", "Propósito observable",
        bool(purpose), purpose or "Falta el propósito de aprendizaje.",
    ))

    criteria = content.get("success_criteria") or []
    checks.append(_check(
        "criterios", "Criterios de logro",
        bool(criteria), f"{len(criteria)} criterio(s) declarados."
        if criteria else "Faltan criterios de logro.",
    ))

    sequence = content.get("sequence") or []
    moments = {str(item.get("momento") or "").lower() for item in sequence}
    has_structure = {"inicio", "cierre"}.issubset(moments) and len(sequence) >= 3
    checks.append(_check(
        "secuencia", "Inicio, desarrollo y cierre",
        has_structure,
        "La secuencia tiene momentos diferenciados."
        if has_structure else "La secuencia no muestra inicio, desarrollo y cierre.",
    ))

    total = sum(int(item.get("minutos") or 0) for item in sequence)
    expected = int(context.get("duracion_min") or 0)
    if expected:
        diff = abs(total - expected)
        ok = diff <= max(10, int(expected * 0.25))
        checks.append(_check(
            "duracion", "Duración coherente",
            ok,
            f"Suma {total} min; contexto declara {expected} min."
            + ("" if ok else " Ajusta los tiempos."),
            level="warning" if not ok else "blocking",
        ))
    else:
        checks.append(_check(
            "duracion", "Duración declarada", False,
            "No hay duración de contexto; se usó una estimación.",
            level="warning",
        ))

    evaluation = content.get("evaluation") or {}
    eval_ok = bool(evaluation.get("instrument")) and bool(evaluation.get("criteria"))
    checks.append(_check(
        "evaluacion", "Evaluación alineada",
        eval_ok,
        "Instrumento y criterios presentes."
        if eval_ok else "Falta instrumento o criterios de evaluación.",
    ))

    supports = content.get("supports")
    checks.append(_check(
        "apoyos", "Apoyos y accesibilidad",
        bool(supports),
        "Se declaran apoyos para el grupo."
        if supports else "No se declaran apoyos ni adaptaciones.",
        level="warning",
    ))

    student = content.get("student_version") or {}
    checks.append(_check(
        "version_estudiante", "Versión estudiante",
        bool(student.get("instructions") and student.get("activities")),
        "La versión estudiante tiene instrucciones y actividades."
        if student else "Falta la versión estudiante o sus instrucciones.",
        level="warning",
    ))

    has_example = any(
        "ejemplo" in str(item.get("descripcion", "")).lower() for item in sequence
    )
    checks.append(_check(
        "ejemplo", "Ejemplo resuelto",
        has_example,
        "La secuencia incluye un ejemplo resuelto."
        if has_example else "Se recomienda incluir un ejemplo resuelto.",
        level="warning",
    ))

    malla = copilot_repo.active_doc(db, institution_id, "malla")
    sources = content.get("sources") or []
    if malla is None:
        checks.append(_check(
            "malla", "Cobertura curricular",
            False,
            "Pendiente de contrastar con la malla institucional.",
            level="warning",
            source={"type": "malla", "missing": True},
        ))
    else:
        checks.append(_check(
            "malla", "Cobertura curricular",
            bool(sources),
            f"Malla vigente: {malla.name} (v{malla.version}).",
            level="warning" if not sources else "blocking",
            source={"type": "malla", "name": malla.name, "version": malla.version},
        ))

    sie = copilot_repo.active_doc(db, institution_id, "sie")
    pei = copilot_repo.active_doc(db, institution_id, "pei")
    rules = []
    for rule in copilot_repo.active_rules(db, institution_id):
        rules.append({
            "code": rule.code, "name": rule.name,
            "severity": rule.severity, "version": rule.version,
        })
    source_refs = []
    for doc in (malla, sie, pei):
        if doc is not None:
            source_refs.append({
                "type": doc.doc_type, "name": doc.name,
                "version": doc.version,
            })
    checks.append(_check(
        "fuentes", "Fuentes institucionales",
        bool(source_refs),
        f"{len(source_refs)} fuente(s) vigente(s); {len(rules)} regla(s) SIE.",
        level="warning" if not source_refs else "blocking",
        source={"documents": source_refs, "rules": rules},
    ))

    blocking = [c for c in checks if c["status"] == "block"]
    warnings = [c for c in checks if c["status"] == "warning"]
    ready = not blocking
    result = {
        "ready": ready,
        "checked_at": __import__("datetime").datetime.utcnow().isoformat(),
        "checks": checks,
        "blocking": blocking,
        "warnings": warnings,
        "sources": source_refs,
        "rules": rules,
        "note": (
            "Verificación estructural y de fuentes; no evalúa calidad pedagógica "
            "ni reemplaza la revisión del docente."
        ),
    }
    draft.verification = result
    if ready and draft.status == "borrador":
        draft.status = "en_revision"
    return result
