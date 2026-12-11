"""Pantalla «Mis evidencias docentes» (diseño funcional §7-8, maqueta 4).

Alcance: evaluación anual de desempeño de docentes del Decreto Ley 1278 de 2002.
El avance documental NO es una calificación: no hay puntaje, ni porcentaje de
desempeño, ni valoración por IA. El evaluador conserva la decisión final.
"""
from __future__ import annotations

import logging
from datetime import date
from typing import Any, Dict, List, Optional

from sqlalchemy.orm import Session

from app.teacher_agent import context as ta_ctx
from app.teacher_agent.evidence_states import EVIDENCE_TO_REVIEW
from app.teacher_agent.models import TaDraft, TaEvidence, TaPlan

logger = logging.getLogger(__name__)

FUNCTIONAL = [
    "Dominio curricular", "Planeación y organización académica",
    "Pedagógica y didáctica", "Evaluación del aprendizaje", "Uso de recursos",
    "Seguimiento de procesos", "Comunicación institucional",
    "Interacción con la comunidad y el entorno",
]
BEHAVIORAL = [
    "Liderazgo", "Planeación y organización", "Trabajo en equipo",
    "Negociación y mediación", "Compromiso social e institucional", "Iniciativa",
]
AREA_OF = {
    "Dominio curricular": "académica", "Planeación y organización académica": "académica",
    "Pedagógica y didáctica": "académica", "Evaluación del aprendizaje": "académica",
    "Uso de recursos": "administrativa", "Seguimiento de procesos": "administrativa",
    "Comunicación institucional": "comunitaria",
    "Interacción con la comunidad y el entorno": "comunitaria",
}
SUPPORT_TYPES = [
    {"id": "registro_clase", "label": "Registro de clase", "kind": "trabajada",
     "ayuda": "Registro de que la clase o actividad sí se aplicó."},
    {"id": "muestra_trabajo", "label": "Muestra de trabajo", "kind": "trabajada",
     "ayuda": "Trabajo de estudiantes o producto del docente."},
    {"id": "resultado_observado", "label": "Resultado observado", "kind": "aprendizaje",
     "ayuda": "Resultado de aprendizaje observado con su instrumento."},
]
SUPPORT_KIND = {s["id"]: s["kind"] for s in SUPPORT_TYPES}

DISPLAY = {
    "vinculada": ("Vinculada", {"id": "revisar", "label": "Revisar"}),
    "falta_soporte": ("Falta soporte", {"id": "completar", "label": "Completar"}),
    "por_revisar": ("Por revisar", {"id": "abrir", "label": "Abrir"}),
    "validada": ("Validada", {"id": "ver", "label": "Ver"}),
}


def _display_state(row: TaEvidence) -> tuple[str, str]:
    """(estado de la matriz, motivo). Preparado no es trabajado."""
    if row.status == "validada":
        return "validada", "Validada por el responsable."
    if (row.kind or "trabajada") == "preparada":
        return "falta_soporte", "Documento preparado: falta registrar su aplicación y resultado."
    if row.status == "por_revisar":
        return "por_revisar", "Pendiente de revisión."
    if row.status == "vinculada":
        return "vinculada", "Soporte vinculado."
    if row.status == "devuelta":
        return "falta_soporte", "Devuelta con observaciones: completa el soporte."
    return "falta_soporte", "Sugerida: aún falta vincular el soporte."


def _match_reference(competence: str, refs: List[str]) -> Optional[str]:
    c = ta_ctx.fold(competence)
    if not c:
        return None
    for ref in refs:
        r = ta_ctx.fold(ref)
        if c == r or c in r or r in c:
            return ref
    return None


def evidence_criteria(db: Session, institution_id: str) -> Dict[str, Any]:
    doc = ta_ctx.document_status(db, institution_id, ["protocolo_evaluacion"])[0]
    loaded = doc["available"]
    return {
        "fuente": {
            "label": ("Protocolo institucional" if loaded
                      else "Decreto 1278 de 2002 – Guía 31 (referencia)"),
            "estado": "cargado" if loaded else "pendiente",
            "documento": doc,
            "nota": (None if loaded else
                     "El protocolo y las orientaciones de la entidad territorial para esta "
                     "vigencia aún no están cargados: los criterios de abajo son referencia "
                     "general, no los acordados."),
        },
        "marco": {
            "norma": "Decreto Ley 1278 de 2002; evaluación anual de desempeño (Decreto 3782 de 2007).",
            "pesos_referencia": {"funcional": 70, "comportamental": 30,
                                 "nota": "Pesos de referencia; MariAI no calcula puntajes."},
            "competencias_funcionales": [
                {"nombre": n, "area": AREA_OF[n]} for n in FUNCTIONAL
            ],
            "competencias_comportamentales": BEHAVIORAL,
            "comportamentales_nota": "Se concertan tres con el evaluador.",
        },
        "criterios_acordados": (
            (doc.get("meta") or {}).get("criterios")
            or (doc.get("meta") or {}).get("criteria") or []
        ) if loaded else [],
        "aviso": ("Los criterios y soportes concretos dependen de las contribuciones "
                  "concertadas con el evaluador; no son una lista obligatoria universal."),
    }


def build_panel(
    db: Session, *, institution_id: str, iddocente: int,
    anio: Optional[int] = None, today: Optional[date] = None,
) -> Dict[str, Any]:
    from app.teacher_agent.service import evidence_matrix

    today = today or ta_ctx.local_today()
    profile = ta_ctx.teacher_profile(db, iddocente)
    loads = ta_ctx.teacher_loads(db, iddocente)
    sel = ta_ctx.build_selectors(
        db, iddocente=iddocente, today=today, selected_period_id=None, loads=loads,
    )
    anio_label = anio or sel.get("seleccion", {}).get("anio_lectivo") or today.year
    rows: List[TaEvidence] = (
        db.query(TaEvidence)
        .filter(TaEvidence.institution_id == institution_id,
                TaEvidence.iddocente == iddocente)
        .order_by(TaEvidence.id.asc()).all()
    )
    refs_all = FUNCTIONAL + BEHAVIORAL
    by_ref: Dict[str, List[TaEvidence]] = {}
    extra: Dict[str, List[TaEvidence]] = {}
    for r in rows:
        ref = _match_reference(r.competence, refs_all)
        (by_ref if ref else extra).setdefault(ref or (r.competence or "Sin competencia"), []).append(r)

    matrix: List[Dict[str, Any]] = []

    def add_rows(name: str, tipo: str, evs: List[TaEvidence]) -> None:
        if not evs:
            matrix.append({
                "competencia": name, "tipo": tipo, "evidencia": "Sin soporte vinculado",
                "evidence_id": None, "estado_id": "falta_soporte",
                "estado": DISPLAY["falta_soporte"][0],
                "estado_real": None, "accion": dict(DISPLAY["falta_soporte"][1]),
                "detalle": "Aún no hay una evidencia para esta competencia.",
                "tipo_soporte": None,
            })
            return
        for e in evs:
            sid, why = _display_state(e)
            label, action = DISPLAY[sid]
            matrix.append({
                "competencia": name, "tipo": tipo,
                "evidencia": e.contribution or e.description or e.source_activity or "Evidencia sin título",
                "evidence_id": e.id, "estado_id": sid, "estado": label,
                "estado_real": e.status, "accion": dict(action), "detalle": why,
                "tipo_soporte": e.support_type, "kind": e.kind,
                "fuente": e.source_ref or e.file_ref,
            })

    for name in FUNCTIONAL:
        add_rows(name, "funcional", by_ref.get(name, []))
    for name in BEHAVIORAL:
        if name in by_ref:  # solo las comportamentales concertadas (con evidencia)
            add_rows(name, "comportamental", by_ref[name])
    for name, evs in extra.items():
        add_rows(name, "otra", evs)

    linked = sum(1 for e in rows if e.status in {"vinculada", "validada"} and (e.kind or "") != "preparada")
    to_review = sum(1 for e in rows if e.status in EVIDENCE_TO_REVIEW)
    to_complete = sum(1 for m in matrix if m["estado_id"] == "falta_soporte")

    contributions: Dict[tuple, Dict[str, Any]] = {}
    for e in rows:
        key = (e.competence or "", e.contribution or "")
        c = contributions.setdefault(key, {
            "competencia": e.competence, "contribucion": e.contribution,
            "criterios": [], "soportes": 0,
        })
        c["soportes"] += 1
        if e.criterion and e.criterion not in c["criterios"]:
            c["criterios"].append(e.criterion)

    pdd = [
        {"id": p.id, "titulo": p.title, "meta": p.goal, "estado": p.status,
         "fecha_revision": p.review_date.isoformat() if p.review_date else None}
        for p in db.query(TaPlan).filter(
            TaPlan.institution_id == institution_id, TaPlan.iddocente == iddocente,
            TaPlan.kind == "pdd").order_by(TaPlan.id.desc()).all()
    ]
    base = evidence_matrix(
        db, institution_id=institution_id, iddocente=iddocente, rows=rows,
    )
    missing = [
        {"competencia": m["competencia"], "tipo": m["tipo"], "motivo": m["detalle"]}
        for m in matrix if m["estado_id"] == "falta_soporte" and m["tipo"] != "otra"
    ]
    return {
        "contexto": {
            "anio": anio_label,
            "tipo_evaluacion": {
                "id": "anual", "label": "Evaluación anual",
                "opciones": [
                    {"id": "anual", "label": "Evaluación anual", "disponible": True},
                    {"id": "periodo_prueba", "label": "Período de prueba", "disponible": False,
                     "nota": "Requiere configuración y flujos propios."},
                    {"id": "ascenso", "label": "Ascenso o reubicación", "disponible": False,
                     "nota": "Requiere configuración y flujos propios."},
                ],
            },
            "docente": {"id": iddocente, "nombre": profile.get("nombre_completo"),
                        "estado": profile.get("estado")},
            "marco": "Portafolio de evidencias – Evaluación de desempeño docente (Decreto 1278)",
        },
        "pestanas": [
            {"id": "contribuciones", "label": "Contribuciones"},
            {"id": "evidencias", "label": "Evidencias"},
            {"id": "plan_desarrollo", "label": "Plan de desarrollo"},
        ],
        "metricas": {
            "soportes_vinculados": {"count": linked, "label": "soportes vinculados"},
            "por_revisar": {"count": to_review, "label": "por revisar"},
            "por_completar": {
                "count": to_complete, "label": "por completar",
                "definition": ("Competencias de la matriz que aún no tienen ningún soporte "
                               "vinculado."),
            },
        },
        "faltantes_resumen": {
            "count": len(missing) + len(base.get("missing", [])),
            "sin_soporte": len(missing),
            "brechas_de_calidad": len(base.get("missing", [])),
            "label": "Ver faltantes",
            "definition": ("Competencias sin soporte, más brechas de calidad (por ejemplo, falta "
                           "resultado observado o criterio) en competencias que ya tienen soporte "
                           "vinculado. Por eso puede ser mayor que «por completar»."),
        },
        "matriz": matrix,
        "contribuciones": list(contributions.values()),
        "plan_desarrollo": pdd,
        "faltantes": missing + [
            {"competencia": m["competence"], "tipo": m["competency_type"], "motivo": m["reason"]}
            for m in base.get("missing", [])
        ],
        "tipos_soporte": [
            {k: v for k, v in s.items() if k != "kind"} for s in SUPPORT_TYPES
        ],
        "acciones": {
            "vincular": {"method": "POST", "path": "/evidence/link"},
            "ver_criterios": {"method": "GET", "path": "/evidence/criteria"},
            "preparar_consolidado": {"method": "GET", "path": "/evidence/consolidated"},
            "ver_faltantes": {"method": "GET", "path": "/evidence/panel", "campo": "faltantes"},
            "exportar_matriz": {"method": "GET", "path": "/evidence/export", "fmt": "xlsx"},
        },
        "fuente_criterios": evidence_criteria(db, institution_id)["fuente"],
        "aviso": ("El avance documental no equivale a una calificación. No hay puntaje por IA: "
                  "la valoración y la decisión final son del evaluador."),
        "totales": base.get("totals"),
    }


def link_evidence(
    db: Session, *, institution_id: str, iddocente: int, support_type: str,
    competence: Optional[str] = None, contribution: str = "", criterion: str = "",
    description: str = "", source_activity: Optional[str] = None,
    file_ref: Optional[str] = None, observed_result: Optional[str] = None,
    evidence_id: Optional[int] = None, draft_id: Optional[int] = None,
    competency_type: str = "funcional",
) -> Dict[str, Any]:
    """Vincula un soporte de forma idempotente (reintentar no duplica filas)."""
    from app.teacher_agent.service import _evidence_out

    support_type = (support_type or "").strip().lower()
    if support_type not in SUPPORT_KIND:
        raise ValueError(
            "Tipo de soporte inválido. Usa: " + ", ".join(sorted(SUPPORT_KIND)) + "."
        )
    kind = SUPPORT_KIND[support_type]
    source_ref = None
    if draft_id is not None:
        draft = db.get(TaDraft, int(draft_id))
        if draft is None or draft.institution_id != institution_id or draft.iddocente != iddocente:
            raise ValueError("El borrador no existe o no pertenece a este docente.")
        source_ref = f"draft:{draft.id}"
        description = description or draft.title
        source_activity = source_activity or draft.title
        if support_type == "registro_clase" and draft.status != "ejecutado":
            raise ValueError(
                "Un borrador solo preparado no acredita su ejecución: registra primero "
                "la aplicación de la clase y su resultado."
            )
    if evidence_id is not None:
        row = db.get(TaEvidence, int(evidence_id))
        if row is None or row.institution_id != institution_id or row.iddocente != iddocente:
            raise ValueError("La evidencia no existe o no pertenece a este docente.")
        if row.status == "validada":
            raise ValueError(
                "Esta evidencia ya fue validada por la persona evaluadora: no se puede "
                "modificar su vínculo. Pide que la devuelva si necesita cambios."
            )
        if row.status in {"sugerida", "devuelta"}:
            row.status = "vinculada"
            row.reviewed_at = None
        row.support_type = support_type
        row.kind = kind if row.kind != "aprendizaje" else row.kind
        if source_ref:
            row.source_ref = source_ref
        if file_ref:
            row.file_ref = file_ref
        if observed_result:
            row.observed_result = observed_result
        db.flush()
        return {"evidence": _evidence_out(row), "created": False}

    competence = (competence or "").strip()
    if not competence:
        raise ValueError("Indica la competencia a la que se vincula el soporte.")
    ref_key = source_ref or file_ref or (source_activity or "") or (description or "")[:80]
    for existing in (
        db.query(TaEvidence)
        .filter(TaEvidence.institution_id == institution_id,
                TaEvidence.iddocente == iddocente,
                TaEvidence.support_type == support_type).all()
    ):
        same_ref = (existing.source_ref or existing.file_ref or existing.source_activity
                    or (existing.description or "")[:80]) == ref_key
        # Sin referencia no hay base para afirmar duplicado: se crea el soporte nuevo.
        if ref_key and same_ref and ta_ctx.fold(existing.competence) == ta_ctx.fold(competence):
            return {"evidence": _evidence_out(existing), "created": False,
                    "duplicate_prevented": True}
    row = TaEvidence(
        institution_id=institution_id, iddocente=iddocente, competence=competence,
        contribution=contribution, criterion=criterion, description=description,
        source_activity=source_activity, file_ref=file_ref, source_ref=source_ref,
        observed_result=observed_result, kind=kind, support_type=support_type,
        competency_type=competency_type, status="vinculada",
        evidence_date=ta_ctx.local_today(), author=str(iddocente),
    )
    db.add(row)
    db.flush()
    return {"evidence": _evidence_out(row), "created": True}
