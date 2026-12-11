"""Pantalla «Preparar mi clase» (diseño funcional §2-3, maqueta 2).

Vista estructurada del borrador (momentos, apoyos, documentos de referencia,
verificación) y ajustes por chips. Los ajustes son deterministas y no dependen
de la red: con o sin OpenAI el docente obtiene un cambio real y explicable.
Preparado no es trabajado: solo el registro de ejecución lo pasa a «trabajado».
"""
from __future__ import annotations

import copy
import logging
from datetime import date, datetime, timezone
from typing import Any, Dict, List, Optional

from sqlalchemy.orm import Session

from app.copilot import repo as copilot_repo
from app.teacher_agent import context as ta_ctx
from app.teacher_agent.models import TaDraft

logger = logging.getLogger(__name__)

STEPS = [
    {"id": "contexto", "numero": 1, "label": "Contexto"},
    {"id": "preparacion", "numero": 2, "label": "Preparación"},
    {"id": "revisar", "numero": 3, "label": "Revisar"},
]
ADJUSTMENTS = [
    {"id": "reforzar_saberes_previos", "label": "Reforzar saberes previos",
     "descripcion": "Amplía el Inicio con preguntas de diagnóstico."},
    {"id": "mas_practica_guiada", "label": "Más práctica guiada",
     "descripcion": "Da más tiempo y un problema graduado a la práctica guiada."},
    {"id": "continuar_segun_malla", "label": "Continuar según la malla",
     "descripcion": "Propone el siguiente tema de la malla institucional."},
]
SUPPORT_ACTIONS = {
    "apoyo_visual": "incluir_apoyo_visual",
    "practica_guiada": "mas_practica_guiada",
    "reto_adicional": "incluir_reto",
}
EXTRA_ADJUSTMENTS = {
    "incluir_apoyo_visual": "Incluir apoyo visual",
    "incluir_reto": "Incluir reto adicional",
}
STATUS_LABELS = {
    "borrador": ("Borrador", False),
    "en_revision": ("En revisión", False),
    "aprobado": ("Preparado (aún no trabajado)", True),
    "ejecutado": ("Trabajado", False),
}


def _moment_key(name: Any) -> str:
    return ta_ctx.fold(name)


def _malla_topics(db: Session, institution_id: str) -> List[str]:
    malla = copilot_repo.active_doc(db, institution_id, "malla")
    if malla is None:
        return []
    topics = (malla.meta or {}).get("topics") or []
    out = []
    for t in topics:
        name = str(t.get("tema") or t.get("topic") or "").strip() if isinstance(t, dict) else str(t)
        if name:
            out.append(name)
    return out


def reference_documents(db: Session, institution_id: str) -> List[Dict[str, Any]]:
    docs = ta_ctx.document_status(db, institution_id, ["malla", "plan_area", "sie"])
    for d in docs:
        if not d["available"]:
            d["contrasta"] = False
    return docs


def prepare_context(
    db: Session, *, institution_id: str, iddocente: int,
    period_id: Optional[int] = None, today: Optional[date] = None,
) -> Dict[str, Any]:
    from app.copilot import agent as copilot_agent
    from app.teacher_agent.day_extras import day_drafts

    today = today or ta_ctx.local_today()
    period = copilot_agent.resolve_teacher_period(db, iddocente, period_id)
    pid = int(period["id"]) if period else period_id
    selectors = ta_ctx.build_selectors(
        db, iddocente=iddocente, today=today, selected_period_id=pid,
    )
    drafts = day_drafts(db, institution_id=institution_id, iddocente=iddocente)
    docs = reference_documents(db, institution_id)
    topics = _malla_topics(db, institution_id)
    return {
        "contexto": selectors,
        "pasos": [dict(s, estado="actual" if s["id"] == "contexto" else "pendiente")
                  for s in STEPS],
        "ajustes": [
            dict(a, disponible=(a["id"] != "continuar_segun_malla" or bool(topics)),
                 motivo=(None if a["id"] != "continuar_segun_malla" or topics
                         else "Pendiente de contrastar con la malla institucional: no hay malla cargada."))
            for a in ADJUSTMENTS
        ],
        "documentos_referencia": docs,
        "temas_malla": topics,
        "estado_malla": "cargada" if topics or docs[0]["available"] else "pendiente",
        "borradores_abiertos": [
            {"id": d.id, "titulo": d.title, "estado": d.status, "version": d.version,
             "curso": ((d.content or {}).get("context") or {}).get("curso"),
             "tema": ((d.content or {}).get("context") or {}).get("tema")}
            for d in drafts if d.status in {"borrador", "en_revision"}
        ][:5],
        "aviso": ("Preparado no es trabajado: la clase solo pasa a «trabajada» cuando "
                  "registras su aplicación."),
    }


# ----------------------------------------------------------------- vista previa

def _supports(content: Dict[str, Any]) -> List[Dict[str, Any]]:
    prefs = ((content.get("evidence_pack") or {}).get("preferences")) or {}
    supports_txt = ta_ctx.fold(content.get("supports"))
    pref_support = ta_ctx.fold(prefs.get("apoyos"))
    adj_ids = {a.get("id") for a in (content.get("adjustments") or [])}
    seq = content.get("sequence") or []
    has_guided = any(
        _moment_key(s.get("momento")) == "practica guiada" and int(s.get("minutos") or 0) > 0
        for s in seq
    )
    has_reto = any(
        str(p.get("enunciado") or "").startswith("[Reto]")
        for s in seq for p in (s.get("problemas") or [])
    )
    visual = ("visual" in supports_txt or "visual" in pref_support
              or "incluir_apoyo_visual" in adj_ids
              or (content.get("generation") or {}).get("revision") == "add_visual")
    reto = ("reto" in pref_support or "incluir_reto" in adj_ids or has_reto
            or "reto adicional" in supports_txt)
    def item(sid: str, label: str, on: bool, detail_on: str, detail_off: str) -> Dict[str, Any]:
        return {"id": sid, "label": label,
                "estado": "incluido" if on else "por_incluir",
                "estado_label": "Incluido" if on else "Por incluir",
                "detalle": detail_on if on else detail_off,
                "accion": None if on else {"id": SUPPORT_ACTIONS[sid],
                                           "label": f"Incluir {label.lower()}"}}
    return [
        item("apoyo_visual", "Apoyo visual", visual,
             "La secuencia declara apoyos visuales para el tablero.",
             "Aún no hay apoyo visual en la secuencia."),
        item("practica_guiada", "Práctica guiada", has_guided,
             "Hay un momento de práctica guiada con tiempo asignado.",
             "La secuencia no tiene práctica guiada."),
        item("reto_adicional", "Reto adicional", reto,
             "Hay un reto para quienes avancen más rápido.",
             "Aún no hay un reto adicional."),
    ]


def _momentos(content: Dict[str, Any]) -> List[Dict[str, Any]]:
    seq = content.get("sequence") or []
    groups = {"Inicio": [], "Desarrollo": [], "Cierre": []}
    for s in seq:
        key = _moment_key(s.get("momento"))
        if key == "inicio":
            groups["Inicio"].append(s)
        elif key == "cierre":
            groups["Cierre"].append(s)
        else:
            groups["Desarrollo"].append(s)
    out = []
    for label, steps in groups.items():
        if not steps:
            continue
        minutes = sum(int(s.get("minutos") or 0) for s in steps)
        desc = " ".join(str(s.get("descripcion") or "").strip() for s in steps).strip()
        out.append({
            "id": ta_ctx.fold(label), "label": label, "minutos": minutes,
            "descripcion": desc,
            "detalle": [
                {"momento": s.get("momento"), "minutos": int(s.get("minutos") or 0),
                 "decir": s.get("decir"), "hacer": s.get("hacer") or [],
                 "problemas": s.get("problemas") or [],
                 "materiales": s.get("materiales") or []}
                for s in steps
            ],
        })
    return out


def draft_preview(
    db: Session, *, draft: TaDraft, institution_id: str,
) -> Dict[str, Any]:
    content = draft.content or {}
    ctx = content.get("context") or {}
    seq = content.get("sequence") or []
    total = sum(int(s.get("minutos") or 0) for s in seq)
    verification = draft.verification or {}
    state_label, prepared_not_worked = STATUS_LABELS.get(draft.status, (draft.status, False))
    verified = bool(verification)
    ready = bool(verification.get("ready"))
    steps = []
    for s in STEPS:
        if draft.status in {"aprobado", "ejecutado"}:
            st = "hecho"
        elif s["id"] == "contexto":
            st = "hecho"
        elif s["id"] == "preparacion":
            st = "hecho" if verified else "actual"
        else:
            st = "actual" if verified else "pendiente"
        steps.append(dict(s, estado=st))
    student = content.get("student_version") or {}
    docs = reference_documents(db, institution_id)
    limits = list(content.get("limits") or [])
    if not docs[0]["available"] and "Pendiente de contrastar con la malla institucional." not in limits:
        limits.append("Pendiente de contrastar con la malla institucional.")
    return {
        "draft_id": draft.id, "version": draft.version,
        "estado": draft.status, "estado_label": state_label,
        "preparado_no_trabajado": prepared_not_worked,
        "pasos": steps,
        "contexto": {
            "curso": ctx.get("curso"), "area": ctx.get("area"), "tema": ctx.get("tema"),
            "period_id": ctx.get("period_id"),
            "id_grado_asignatura": ctx.get("id_grado_asignatura"),
        },
        "titulo": content.get("title") or draft.title,
        "proposito": content.get("purpose"),
        "criterios_exito": content.get("success_criteria") or [],
        "sesiones": int(ctx.get("sesiones") or 1),
        "sesiones_fuente": "declarada" if ctx.get("sesiones") else "una clase generada",
        "minutos_totales": total,
        "minutos_declarados": ctx.get("duracion_min"),
        "pestanas": [
            {"id": "secuencia", "label": "Secuencia didáctica"},
            {"id": "guia_estudiante", "label": "Guía del estudiante"},
        ],
        "momentos": _momentos(content),
        "apoyos_accesibilidad": _supports(content),
        "guia_estudiante": {
            "titulo": student.get("title"), "proposito": student.get("purpose"),
            "instrucciones": student.get("instructions"),
            "actividades": student.get("activities") or [],
            "nota": ("Las respuestas esperadas y las observaciones sensibles "
                     "permanecen en la versión del docente."),
        },
        "evaluacion": content.get("evaluation") or {},
        "documentos_referencia": docs,
        "limites": limits,
        "fuentes": draft.source_refs or [],
        "ajustes_disponibles": ADJUSTMENTS,
        "ajustes_aplicados": content.get("adjustments") or [],
        "verificacion": {
            "realizada": verified, "lista": ready if verified else None,
            "checks": verification.get("checks") or [],
            "bloqueos": len(verification.get("blocking") or []),
            "avisos": len(verification.get("warnings") or []),
            "nota": verification.get("note"),
            "requerida_para_guardar": True,
        },
        "generacion": content.get("generation") or {},
        "acciones": {
            "editar": {"method": "POST", "path": f"/drafts/{draft.id}/actions"},
            "ajustar": {"method": "POST", "path": f"/drafts/{draft.id}/adjust"},
            "verificar": {"method": "POST", "path": f"/drafts/{draft.id}/verify"},
            "descargar_borrador": {"method": "GET", "path": f"/drafts/{draft.id}/download",
                                   "formatos": ["docx", "pdf"]},
            "revisar_y_guardar": {"method": "POST", "path": f"/drafts/{draft.id}/apply"},
            "registrar_ejecucion": {"method": "POST", "path": f"/drafts/{draft.id}/execution"},
        },
        "aviso": ("Un contenido preparado no es un contenido trabajado, y el aprendizaje "
                  "alcanzado requiere evidencia de evaluación."),
    }


# ---------------------------------------------------------------- ajustes (chips)

def _redistribute(seq: List[Dict[str, Any]], to_key: str, minutes: int,
                  from_keys: List[str]) -> int:
    """Mueve minutos entre momentos conservando el total. Devuelve lo movido."""
    target = next((s for s in seq if _moment_key(s.get("momento")) == to_key), None)
    if target is None:
        return 0
    moved = 0
    for fk in from_keys:
        src = next((s for s in seq if _moment_key(s.get("momento")) == fk), None)
        if src is None:
            continue
        spare = max(0, int(src.get("minutos") or 0) - 10)
        take = min(spare, minutes - moved)
        if take > 0:
            src["minutos"] = int(src.get("minutos") or 0) - take
            moved += take
        if moved >= minutes:
            break
    target["minutos"] = int(target.get("minutos") or 0) + moved
    return moved


def apply_adjustment(
    db: Session, *, draft: TaDraft, adjustment: str, institution_id: str,
) -> Dict[str, Any]:
    adjustment = (adjustment or "").strip().lower()
    valid = {a["id"] for a in ADJUSTMENTS} | set(EXTRA_ADJUSTMENTS)
    if adjustment not in valid:
        raise ValueError("Ajuste inválido. Usa: " + ", ".join(sorted(valid)) + ".")
    if draft.status in {"aprobado", "ejecutado"}:
        raise ValueError("El borrador ya está guardado: crea una nueva versión para ajustarlo.")
    content = copy.deepcopy(draft.content or {})
    seq: List[Dict[str, Any]] = list(content.get("sequence") or [])
    tema = ((content.get("context") or {}).get("tema")) or "el tema"
    summary = ""
    label = next((a["label"] for a in ADJUSTMENTS if a["id"] == adjustment),
                 EXTRA_ADJUSTMENTS.get(adjustment, adjustment))

    if adjustment == "continuar_segun_malla":
        topics = _malla_topics(db, institution_id)
        if not topics:
            return {
                "applied": False, "adjustment": adjustment,
                "message": ("No hay malla institucional cargada: no puedo continuar según la "
                            "malla. Queda pendiente de contrastar con la malla institucional."),
                "preview": draft_preview(db, draft=draft, institution_id=institution_id),
            }
        low = [ta_ctx.fold(t) for t in topics]
        cur = ta_ctx.fold(tema)
        idx = next((i for i, t in enumerate(low) if cur and (cur in t or t in cur)), -1)
        if idx + 1 >= len(topics):
            return {
                "applied": False, "adjustment": adjustment,
                "message": ("No encuentro un siguiente tema en la malla después de "
                            f"«{tema}». Revisa el tema o la malla."),
                "preview": draft_preview(db, draft=draft, institution_id=institution_id),
            }
        nxt = topics[idx + 1]
        ctx = dict(content.get("context") or {})
        ctx["tema"] = nxt
        content["context"] = ctx
        content["title"] = f"Secuencia didáctica: {nxt}"
        notes = list(content.get("teacher_notes") or [])
        notes.append(f"Tema siguiente según la malla: {nxt} (antes: {tema}). "
                     "Regenera o edita los problemas para el nuevo tema.")
        content["teacher_notes"] = notes
        summary = f"Tema cambiado a «{nxt}» según la malla; revisa los problemas."
        draft.title = content["title"]
    elif adjustment == "reforzar_saberes_previos":
        moved = _redistribute(seq, "inicio", 5, ["aplicacion", "exploracion"])
        found_inicio = False
        for s in seq:
            if _moment_key(s.get("momento")) == "inicio":
                found_inicio = True
                hacer = list(s.get("hacer") or [])
                hacer.append(f"Plantea 3 preguntas cortas de diagnóstico sobre lo que ya saben "
                             f"de los conceptos previos de {tema}; anota quién duda.")
                s["hacer"] = hacer
                probs = list(s.get("problemas") or [])
                probs.append({
                    "enunciado": f"Pregunta diagnóstica: ¿qué recuerdas de lo necesario para trabajar {tema}?",
                    "procedimiento": ["Responder con tus palabras", "Dar un ejemplo"],
                    "respuesta": "Respuesta abierta: el docente identifica vacíos para reforzar.",
                })
                s["problemas"] = probs
        if not found_inicio:
            return {
                "applied": False, "adjustment": adjustment, "label": label,
                "message": ("La secuencia no tiene un momento de Inicio que reforzar. "
                            "Edita la secuencia o regenera la clase."),
                "preview": draft_preview(db, draft=draft, institution_id=institution_id),
            }
        summary = (f"Se reforzó el Inicio con preguntas de diagnóstico"
                   f"{f' y +{moved} min' if moved else ''}.")
    elif adjustment in {"mas_practica_guiada", "incluir_practica_guiada"}:
        moved = _redistribute(seq, "practica guiada", 8, ["aplicacion", "exploracion"])
        found_practica = False
        for s in seq:
            if _moment_key(s.get("momento")) == "practica guiada":
                found_practica = True
                probs = list(s.get("problemas") or [])
                probs.append({
                    "enunciado": f"Problema {len(probs) + 1} (guiado) de {tema}, con la misma estructura pero datos nuevos.",
                    "procedimiento": ["Paso 1", "Paso 2", "Paso 3"],
                    "respuesta": "Resultado esperado del problema adicional.",
                })
                s["problemas"] = probs
                hacer = list(s.get("hacer") or [])
                hacer.append("Resuelve el problema adicional con el grupo y pide que expliquen cada paso.")
                s["hacer"] = hacer
        if not found_practica:
            return {
                "applied": False, "adjustment": adjustment, "label": label,
                "message": ("La secuencia no tiene un momento de Práctica guiada al cual "
                            "agregar ejercicios. Edita la secuencia o regenera la clase."),
                "preview": draft_preview(db, draft=draft, institution_id=institution_id),
            }
        content["practice"] = "Más práctica guiada con acompañamiento"
        summary = (f"Se agregó un problema graduado a la práctica guiada"
                   f"{f' y +{moved} min' if moved else ''}.")
    elif adjustment == "incluir_reto":
        placed = False
        for s in seq:
            if _moment_key(s.get("momento")) == "aplicacion":
                probs = list(s.get("problemas") or [])
                probs.append({
                    "enunciado": f"[Reto] Problema de {tema} para quienes avancen más rápido: justifica por qué descartas un procedimiento incorrecto.",
                    "procedimiento": ["Plantear", "Resolver", "Justificar"],
                    "respuesta": "Respuesta con justificación del procedimiento.",
                })
                s["problemas"] = probs
                placed = True
        sup = str(content.get("supports") or "").strip()
        content["supports"] = (sup + " " if sup else "") + "Reto adicional para quienes avancen más rápido."
        summary = ("Se incluyó un reto adicional en Aplicación." if placed
                   else "Se declaró un reto adicional en los apoyos.")
    elif adjustment == "incluir_apoyo_visual":
        from app.teacher_agent.class_prep import revise_sequence_content

        content = revise_sequence_content(content, kind="add_visual", payload={})
        content["context"] = content.get("context") or {}
        summary = "Se incluyó un apoyo visual para el tablero."
        seq = list(content.get("sequence") or [])

    if adjustment not in {"incluir_apoyo_visual"}:
        content["sequence"] = seq
    history = list(content.get("adjustments") or [])
    history.append({"id": adjustment, "label": label, "resumen": summary,
                    "version": int(draft.version or 1) + 1,
                    "applied_at": datetime.now(timezone.utc).isoformat()})
    content["adjustments"] = history
    draft.content = content
    draft.version = int(draft.version or 1) + 1
    # Cambió el contenido: la verificación previa deja de ser válida.
    draft.verification = {}
    if draft.status == "en_revision":
        draft.status = "borrador"
    db.flush()
    return {
        "applied": True, "adjustment": adjustment, "label": label, "resumen": summary,
        "preview": draft_preview(db, draft=draft, institution_id=institution_id),
    }
