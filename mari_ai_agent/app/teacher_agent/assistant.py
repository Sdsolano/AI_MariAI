"""Panel «Asistente MariAI»: sugerencias y bienvenida contextuales por pantalla,
historial con hora local y registro de qué información usó cada respuesta.

El mensaje de bienvenida se arma con datos reales (borradores, evidencias,
documentos cargados); nunca afirma algo que no esté respaldado en la BD.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from sqlalchemy.orm import Session

from app.teacher_agent import context as ta_ctx
from app.teacher_agent.evidence_states import EVIDENCE_TO_COMPLETE, EVIDENCE_TO_REVIEW
from app.teacher_agent.models import (
    TaAppointment, TaDraft, TaEvidence, TaMessage, TaPoaTask, TaSession, TaTask,
)

logger = logging.getLogger(__name__)

VIEWS = ("dia", "preparar", "seguimiento", "evidencias")

TOOL_LABELS = {
    "students_below_threshold": "Promedios del periodo",
    "low_grade_summary": "Notas bajas del periodo",
    "pending_by_activity": "Registros de notas pendientes",
    "missing_notes": "Registros de notas pendientes",
    "get_context": "Contexto del docente",
    "list_recommendations": "Recomendaciones guardadas",
    "teacher_activities": "Actividades de la planilla",
    "get_pdm": "Planes de mejoramiento",
    "get_sie": "SIE vigente",
}


def _used(source: str, detail: str, state: str = "usada") -> Dict[str, str]:
    return {"fuente": source, "detalle": detail, "estado": state}


def suggestions(
    db: Session, *, institution_id: str, iddocente: int, view: str,
) -> Dict[str, Any]:
    view = (view or "dia").strip().lower()
    if view not in VIEWS:
        raise ValueError("Vista inválida. Usa: " + ", ".join(VIEWS) + ".")
    drafts: List[TaDraft] = (
        db.query(TaDraft)
        .filter(TaDraft.institution_id == institution_id, TaDraft.iddocente == iddocente,
                TaDraft.kind == "secuencia")
        .order_by(TaDraft.id.desc()).limit(10).all()
    )
    latest = drafts[0] if drafts else None
    limits: List[str] = []
    used: List[Dict[str, str]] = []
    docs = {d["id"]: d for d in ta_ctx.document_status(
        db, institution_id, ["sie", "malla", "protocolo_evaluacion"])}

    if view == "dia":
        active = (
            db.query(TaTask)
            .filter(TaTask.institution_id == institution_id, TaTask.iddocente == iddocente,
                    TaTask.status.notin_(["cerrada", "descartada"])).count()
        )
        poa = (
            db.query(TaPoaTask)
            .filter(TaPoaTask.institution_id == institution_id, TaPoaTask.iddocente == iddocente,
                    TaPoaTask.status.notin_(["cerrada", "al_dia"])).count()
        )
        used += [_used("Prioridades de Mi día", f"{active} activa(s)"),
                 _used("POA", f"{poa} compromiso(s) pendiente(s)")]
        return {
            "view": view,
            "welcome": {"titulo": "¿Qué necesitas resolver hoy?",
                        "mensaje": ("Puedo ayudarte a preparar una clase, crear una guía o revisar "
                                    "tus pendientes.")},
            "sugerencias": [
                {"id": "preparar_clase", "label": "Preparar mi clase",
                 "prompt": "Ayúdame a preparar mi clase", "accion": {"screen": "preparar"}},
                {"id": "crear_guia", "label": "Crear una guía",
                 "prompt": "Quiero crear una guía para mis estudiantes",
                 "accion": {"screen": "preparar", "flow": "prepare_class"}},
                {"id": "revisar_pendientes", "label": "Revisar pendientes",
                 "prompt": "Muéstrame mis pendientes", "accion": {"screen": "seguimiento"}},
            ],
            "usa_informacion": used, "limites": limits,
        }

    if view == "preparar":
        malla = docs["malla"]
        used += [_used("Malla curricular",
                       malla["name"] or "no cargada",
                       "usada" if malla["available"] else "pendiente")]
        if not malla["available"]:
            limits.append("Pendiente de contrastar con la malla institucional.")
        if latest and latest.status in {"borrador", "en_revision"}:
            used.append(_used("Borrador de secuencia", f"{latest.title} · versión {latest.version}"))
            welcome = {"titulo": "Revisemos tu secuencia",
                       "mensaje": "Preparé una secuencia con apoyos. Revísala antes de guardar."}
        else:
            welcome = {"titulo": "¿Qué apoyo necesita tu grupo?",
                       "mensaje": "Elige un ajuste o cuéntame qué necesitas para tu clase."}
        return {
            "view": view, "welcome": welcome,
            "sugerencias": [
                {"id": "reforzar_saberes_previos", "label": "Reforzar saberes previos",
                 "prompt": "Quiero reforzar los saberes previos",
                 "accion": {"adjustment": "reforzar_saberes_previos"}},
                {"id": "mas_practica_guiada", "label": "Más práctica guiada",
                 "prompt": "Necesito más práctica guiada",
                 "accion": {"adjustment": "mas_practica_guiada"}},
                {"id": "continuar_segun_malla", "label": "Continuar según la malla",
                 "prompt": "Continuar con el siguiente tema de la malla",
                 "accion": {"adjustment": "continuar_segun_malla"},
                 "disponible": malla["available"]},
            ],
            "usa_informacion": used, "limites": limits,
        }

    if view == "seguimiento":
        sie = docs["sie"]
        used += [_used("SIE vigente", sie["name"] or "no cargado",
                       "usada" if sie["available"] else "pendiente"),
                 _used("Notas del periodo", "Calificaciones de tus cursos")]
        if not sie["available"]:
            limits.append("El SIE no está cargado: el umbral es una referencia local provisional.")
        return {
            "view": view,
            "welcome": {"titulo": "Primero revisemos los datos y los criterios del SIE.",
                        "mensaje": ("Puedo ayudarte a preparar un apoyo y revisar su resultado. "
                                    "Una nota vacía la trato como dato pendiente.")},
            "sugerencias": [
                {"id": "crear_plan_apoyo", "label": "Crear plan de apoyo",
                 "prompt": "Crear un plan de apoyo para el estudiante seleccionado",
                 "accion": {"endpoint": "/plans/prepare"}},
                {"id": "revisar_informacion", "label": "Revisar información",
                 "prompt": "Revisar la información y los registros pendientes",
                 "accion": {"endpoint": "/followup"}},
                {"id": "agendar_seguimiento", "label": "Agendar seguimiento",
                 "prompt": "Agendar un seguimiento con la familia",
                 "accion": {"screen": "agenda", "endpoint": "/appointments"}},
            ],
            "documentos": {"sie": sie},
            "usa_informacion": used, "limites": limits,
        }

    # evidencias
    ev = (
        db.query(TaEvidence)
        .filter(TaEvidence.institution_id == institution_id, TaEvidence.iddocente == iddocente)
        .all()
    )
    prot = docs["protocolo_evaluacion"]
    used += [_used("Carpeta de evidencias", f"{len(ev)} soporte(s)"),
             _used("Protocolo institucional", prot["name"] or "no cargado",
                   "usada" if prot["available"] else "pendiente")]
    if not prot["available"]:
        limits.append("Protocolo institucional y Guía 31 sin cargar: criterios acordados pendientes.")
    if latest and latest.status == "aprobado":
        welcome = {"titulo": "Tu guía está preparada.",
                   "mensaje": ("Falta registrar su aplicación y sus resultados. Un documento "
                               "preparado no acredita que se trabajó.")}
    elif not ev:
        welcome = {"titulo": "Aún no hay soportes en tu carpeta.",
                   "mensaje": ("Puedo acompañarte a vincular evidencias y a identificar los "
                               "soportes que completan tu portafolio.")}
    else:
        pending = sum(1 for e in ev if e.status in (*EVIDENCE_TO_COMPLETE, *EVIDENCE_TO_REVIEW))
        welcome = {"titulo": "Revisemos tu portafolio.",
                   "mensaje": f"Tienes {pending} soporte(s) por completar o revisar."}
    return {
        "view": view, "welcome": welcome,
        "sugerencias": [
            {"id": "vincular_registro_clase", "label": "Vincular registro de clase",
             "prompt": "Quiero vincular un registro de clase", "accion": {"support_type": "registro_clase"}},
            {"id": "vincular_muestra", "label": "Vincular muestra de trabajo",
             "prompt": "Quiero vincular una muestra de trabajo", "accion": {"support_type": "muestra_trabajo"}},
            {"id": "ver_criterios", "label": "Ver criterios acordados",
             "prompt": "Muéstrame los criterios acordados", "accion": {"endpoint": "/evidence/criteria"}},
        ],
        "usa_informacion": used, "limites": limits,
    }


# ----------------------------------------------------------------- historial

def _chat_session(
    db: Session, *, institution_id: str, iddocente: int, conversation_id: str,
    view: Optional[str], create: bool,
) -> Optional[TaSession]:
    rows = (
        db.query(TaSession)
        .filter(TaSession.institution_id == institution_id, TaSession.iddocente == iddocente)
        .order_by(TaSession.id.desc()).limit(80).all()
    )
    for r in rows:
        st = r.state or {}
        if st.get("flow") == "chat" and st.get("conversation_id") == conversation_id:
            return r
    if not create:
        return None
    row = TaSession(
        institution_id=institution_id, iddocente=iddocente,
        context={"view": view}, state={"flow": "chat", "conversation_id": conversation_id},
    )
    db.add(row)
    db.flush()
    return row


def info_used_from_turn(result: Dict[str, Any]) -> List[Dict[str, str]]:
    calls = result.get("function_calls_made") or []
    out: List[Dict[str, str]] = []
    seen = set()
    for c in calls:
        name = c if isinstance(c, str) else str((c or {}).get("name") or c)
        label = TOOL_LABELS.get(name, name.replace("_", " ").capitalize())
        if label in seen:
            continue
        seen.add(label)
        out.append(_used(label, "Consultada para esta respuesta"))
    for ev in (result.get("evidence") or [])[:5]:
        if isinstance(ev, dict):
            label = str(ev.get("fuente") or ev.get("source") or ev.get("tool") or "").strip()
            if label and label not in seen:
                seen.add(label)
                out.append(_used(label, str(ev.get("detalle") or ev.get("detail") or "")[:120]))
    if not out:
        out.append(_used("Conversación", "Sin consultar datos de tus cursos", "no_aplica"))
    return out


def log_turn(
    db: Session, *, institution_id: str, iddocente: int, conversation_id: str,
    view: Optional[str], user_message: str, assistant_message: str,
    info_used: List[Dict[str, str]], degraded: bool = False,
) -> Dict[str, Any]:
    session = _chat_session(
        db, institution_id=institution_id, iddocente=iddocente,
        conversation_id=conversation_id, view=view, create=True,
    )
    u = TaMessage(session_id=session.id, role="user", content=user_message,
                  options=[], evidence={"view": view})
    db.add(u)
    db.flush()
    a = TaMessage(session_id=session.id, role="assistant", content=assistant_message,
                  options=[], evidence={"view": view, "info_used": info_used, "degraded": degraded})
    db.add(a)
    db.flush()
    return {"conversation_id": conversation_id, "session_id": session.id,
            "user_message": _msg_out(u), "assistant_message": _msg_out(a)}


def _msg_out(m: TaMessage) -> Dict[str, Any]:
    ev = m.evidence or {}
    return {
        "id": m.id, "role": m.role, "content": m.content,
        "created_at": ta_ctx.utc_iso(m.created_at),
        "hora": ta_ctx.local_time_label(m.created_at),
        "view": ev.get("view"),
        "info_used": ev.get("info_used") or [],
        "degraded": bool(ev.get("degraded")),
    }


def chat_history(
    db: Session, *, institution_id: str, iddocente: int, conversation_id: str,
    limit: int = 50,
) -> Dict[str, Any]:
    session = _chat_session(
        db, institution_id=institution_id, iddocente=iddocente,
        conversation_id=conversation_id, view=None, create=False,
    )
    if session is None:
        return {"conversation_id": conversation_id, "messages": []}
    rows = (
        db.query(TaMessage).filter(TaMessage.session_id == session.id)
        .order_by(TaMessage.id.desc()).limit(max(1, min(limit, 200))).all()
    )
    return {"conversation_id": conversation_id,
            "messages": [_msg_out(m) for m in reversed(rows)]}


def fallback_answer(welcome: Dict[str, Any]) -> str:
    return (
        f"{welcome.get('titulo', '')} {welcome.get('mensaje', '')}\n\n"
        "Ahora mismo no puedo consultar el modelo de lenguaje; te respondo solo con los "
        "datos que ya tengo de tu cuenta. Puedes usar las acciones rápidas de la derecha."
    ).strip()
