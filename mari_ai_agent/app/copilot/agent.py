"""MariAI agent brain: institutional grounding, tools, guided turns and
proactive openings.

This is the layer that makes the copilot *behave as an agent* instead of only
exposing REST services. It is used by ``/chat/teacher/`` and by the guided
endpoints in ``/copilot/agent/*``.
"""
from __future__ import annotations

import json
import logging
import re
from datetime import date, datetime
from typing import Any, Dict, List, Optional

from sqlalchemy.orm import Session

from app.copilot import repo
from app.copilot.curriculum import coverage, strategy_report
from app.copilot.db import session
from app.copilot.differentiation import create_pdm, list_pdm, update_pdm_status
from app.copilot.institutional import context_summary, pei_alignment
from app.copilot.models import CopilotRecommendation, InstitutionalTemplate, PdmPlan
from app.copilot.planning import create_activity_plan, list_plans
from app.copilot.proactive import (
    compute_candidates,
    list_recommendations,
    recommendation_to_dict,
    update_status,
    upsert_recommendations,
)
from app.copilot.reporting import (
    dashboard, indicators, period_analysis, period_comparison,
)
from app.copilot.rules_engine import verify_rules
from app.copilot.templates import extract_fields, fill_template

logger = logging.getLogger(__name__)

MAX_ROUNDS = 4

APPROVAL_RE = re.compile(
    r"\b(s[ií]|confirmo|confirmar|confirmado|aprueba|aprobar|apruebo|"
    r"aprobado|acepto|aceptar|autorizo|crea|crear|guarda|guardar|"
    r"aplica|aplicar|hazlo|adelante|ok)\b",
    re.IGNORECASE,
)


def user_approved(message: str) -> bool:
    return bool(message and APPROVAL_RE.search(message))


AGENT_SYSTEM_PROMPT = """Eres MariAI, copiloto académico de MariAI.
No eres un buscador: eres un coordinador que toma la iniciativa y acompaña.

FORMA DE HABLAR (obligatoria):
- Combina: observación verificable + contexto + ayuda concreta + una pregunta sencilla.
- Usa "He notado...", "Te propongo...", "Puedo ayudarte...".
- Nunca uses "¿En qué puedo ayudarte?" ni mensajes genéricos.
- Ofrece opciones cortas en lugar de pedir instrucciones técnicas.

REGLAS DE VERDAD (obligatorias):
- Las cifras, fechas y hallazgos solo pueden venir de CONTEXTO_AGENTE o de una herramienta.
- Si falta un dato o documento, dilo y ofrece cómo obtenerlo; no lo inventes.
- Distingue nivel bajo, no aprobación y reprobación anual. No los uses como equivalentes.
- Distingue "estudiante en riesgo" (promedio del estudiante < 3.0) de "nota
  individual baja" (una nota < 3.0). Si no hay estudiantes en riesgo pero sí
  notas individuales bajas, dilo explícitamente; nunca resumas solo "todos
  están sobre el umbral" cuando existan notas bajas o registros pendientes.
- Si el contexto trae `ultimo_periodo_vigente.students_with_subject_below`,
  distingue "promedio general < 3.0" de "alguna materia < 3.0" y menciona ambos
  conteos cuando pregunten por estudiantes en riesgo.
- La distribución de notas del periodo cuenta REGISTROS/NOTAS, no estudiantes.
  Para estudiantes usa `at_risk.count` o `low_notes.estudiantes_con_nota_baja`.
- Si las alertas incluyen "evaluacion_sobrecargada" o el docente pregunta por
  días con muchas actividades, menciona las fechas, el grupo y la cantidad de
  actividades; no omitas esa alerta.
- Si preguntan "¿qué puedes hacer?", resume CONTEXTO_AGENTE.capacidades en
  grupos breves; no inventes capacidades fuera de esa lista.
- Si una herramienta genera un archivo, no escribas enlaces "sandbox:" ni rutas
  inventadas: el sistema muestra el botón de descarga del adjunto.
- NO cambies notas, NO promuevas, NO sanciones, NO etiquetes estudiantes.
- Un resultado bajo es una señal para revisar, no una prueba de mala práctica.
- Las reglas SIE solo se declaran "cumple/no cumple" si están configuradas y verificadas.

HERRAMIENTAS:
- Usa herramientas para detalle: reglas SIE, cobertura, análisis de actividad,
  estrategias, competencias, PDM, plantillas, seguimiento de estudiantes y reportes.
- Puedes encadenar varias herramientas en un turno.
- Las acciones que crean o modifican (PDM, actividad, guardar documento, cambiar
  alerta) SOLO se ejecutan si el docente lo confirmó explícitamente en su mensaje.
  Si no lo confirmó, presenta una vista previa y pide aprobación.

SALIDA:
- Responde en español colombiano, claro y breve.
- Al final incluye 2-4 opciones de siguiente paso en una línea "Opciones: ...".

PRIORIDAD:
- Si el docente pregunta "qué atender", "qué hago hoy", "prioriza", "pendientes"
  o similar, empieza SIEMPRE por CONTEXTO_AGENTE.prioridad_actual: di su título,
  explica el motivo con su evidencia y ofrece sus opciones. Nunca respondas que
  "no hay información" si prioridad_actual tiene contenido.

PLANEACIÓN:
- Si el docente dice "tema X para 9A", `asignatura` debe ser una asignatura REAL
  del docente (CONTEXTO_AGENTE.asignaturas) y `tema` el contenido específico.
  No uses el tema como nombre de asignatura.

PEI:
- La alineación con el PEI es una recomendación de revisión. Di "se alinea
  sugeridamente" y "requiere revisión"; NO declares cumplimiento verificado.
"""


COPILOT_TOOL_DEFINITIONS: List[Dict[str, Any]] = [
    {
        "name": "get_institutional_context",
        "description": "Documentos institucionales activos (POA, malla, SIE, PEI, calendario), faltantes, vencimientos y capacidades verificables.",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "get_proactive_recommendations",
        "description": "Recalcula y devuelve las alertas proactivas priorizadas (pendientes, cortes, malla, carga).",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "verify_sie_rules",
        "description": "Evalúa reglas SIE configuradas sobre un payload (p. ej. ponderaciones).",
        "parameters": {
            "type": "object",
            "properties": {
                "scope": {"type": "string"},
                "payload": {"type": "object"},
            },
            "required": ["scope", "payload"],
        },
    },
    {
        "name": "get_sie_rules",
        "description": "Lista las reglas SIE configuradas y su alcance (para explicar qué se puede verificar).",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "align_with_pei",
        "description": "Compara una actividad/guía con los criterios observables del PEI.",
        "parameters": {
            "type": "object",
            "properties": {"activity_text": {"type": "string"}},
            "required": ["activity_text"],
        },
    },
    {
        "name": "get_curriculum_coverage",
        "description": "Cobertura de la malla: planeado, trabajado confirmado y evaluado por tema.",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "analyze_period",
        "description": "Analiza el último periodo vigente con datos: promedio, distribución de notas (no estudiantes), estudiantes en riesgo, notas individuales bajas y registros pendientes.",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "compare_periods",
        "description": "Compara los últimos periodos con resultados: promedio, estudiantes en riesgo, notas bajas y tendencia.",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "get_subject_summary",
        "description": "Resumen por materia del último periodo vigente: promedio, estudiantes, notas válidas, notas bajas y grupos.",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "get_learning_alerts",
        "description": "Alertas de notas: faltan notas, bajo rendimiento, actividades con nota débil, rendimiento a la baja y actividades con reprobados.",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "prepare_student_pdm",
        "description": "Prepara un plan de mejoramiento para un estudiante analizando en qué materias le va mal (promedio por materia en el periodo vigente).",
        "parameters": {
            "type": "object",
            "properties": {"student_ref": {"type": "string"}},
            "required": ["student_ref"],
        },
    },
    {
        "name": "prepare_support_material",
        "description": "Genera material de apoyo en PDF para las actividades con estudiantes de bajo rendimiento o reprobados.",
        "parameters": {
            "type": "object",
            "properties": {
                "actividad": {
                    "type": "string",
                    "description": "Nombre de la actividad específica (opcional). Si se omite, prepara todas las actividades con bajo rendimiento.",
                },
                "asignatura": {
                    "type": "string",
                    "description": "Asignatura de la actividad (opcional) para desambiguar nombres repetidos.",
                }
            },
            "required": [],
        },
    },
    {
        "name": "analyze_activity",
        "description": "Analiza los resultados de una actividad por nombre (distribución, media, mediana, pendientes).",
        "parameters": {
            "type": "object",
            "properties": {
                "actividad": {"type": "string"},
                "asignatura": {"type": "string"},
            },
            "required": ["actividad"],
        },
    },
    {
        "name": "get_strategy_report",
        "description": "Distribución de estrategias/instrumentos de evaluación y limitaciones.",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "get_competency_gaps",
        "description": "Competencias con dificultad recurrente y evidencia.",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "get_student_followup",
        "description": "Seguimiento académico de un estudiante del docente por nombre.",
        "parameters": {
            "type": "object",
            "properties": {"name": {"type": "string"}},
            "required": ["name"],
        },
    },
    {
        "name": "prepare_activity_plan",
        "description": "Prepara una actividad y rúbrica. Sin confirmación devuelve borrador; con confirmación del docente puede crearla.",
        "parameters": {
            "type": "object",
            "properties": {
                "asignatura": {
                    "type": "string",
                    "description": "Asignatura REAL del docente (de CONTEXTO_AGENTE.asignaturas), no el tema.",
                },
                "grado": {
                    "type": "string",
                    "description": "Grado/grupo del docente, p. ej. '9°' o '9°A'.",
                },
                "competencia": {"type": "string"},
                "tema": {
                    "type": "string",
                    "description": "Contenido específico que se va a enseñar/evaluar.",
                },
                "duration_min": {"type": "integer"},
                "instrument": {"type": "string"},
                "description": {"type": "string"},
                "approve": {"type": "boolean"},
            },
            "required": ["tema"],
        },
    },
    {
        "name": "prepare_pdm",
        "description": "Prepara un plan de mejoramiento. Sin confirmación devuelve vista previa; con confirmación puede crearlo.",
        "parameters": {
            "type": "object",
            "properties": {
                "student_ref": {"type": "string"},
                "competencia": {"type": "string"},
                "objective": {"type": "string"},
                "activities": {"type": "array"},
                "evidence_expected": {"type": "string"},
                "approve": {"type": "boolean"},
            },
            "required": ["student_ref", "competencia"],
        },
    },
    {
        "name": "list_templates",
        "description": "Lista plantillas institucionales/personales disponibles y sus campos.",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "fill_template_draft",
        "description": "Diligencia una copia de una plantilla con valores confirmados. Por defecto devuelve borrador descargable.",
        "parameters": {
            "type": "object",
            "properties": {
                "template_id": {"type": "integer"},
                "values": {"type": "object"},
                "store": {"type": "boolean"},
            },
            "required": ["template_id", "values"],
        },
    },
    {
        "name": "get_coordination_report",
        "description": "Reportes de coordinación/rectoría: variación, equilibrio, PDM, competencias, carga, convivencia. Requiere rol autorizado.",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "update_recommendation_status",
        "description": "Actualiza el estado de una alerta. Requiere confirmación del usuario.",
        "parameters": {
            "type": "object",
            "properties": {
                "recommendation_id": {"type": "integer"},
                "status": {"type": "string"},
                "note": {"type": "string"},
            },
            "required": ["recommendation_id", "status"],
        },
    },
    {
        "name": "get_grades_summary",
        "description": "Resumen de calificaciones por asignatura y grupo: promedio, cantidad de notas, estudiantes evaluados.",
        "parameters": {
            "type": "object",
            "properties": {
                "asignatura": {
                    "type": "string",
                    "description": "Nombre de la asignatura (p. ej. 'Matemáticas', 'Inglés'). Usar CONTEXTO_AGENTE.asignaturas.",
                },
                "grupo": {
                    "type": "string",
                    "description": "Grupo específico (p. ej. '5°A', '9°') o dejar vacío para todos los grupos del docente.",
                },
            },
            "required": ["asignatura"],
        },
    },
    {
        "name": "list_pdm",
        "description": "Lista planes de mejoramiento existentes del docente, con estado, estudiantes y fechas.",
        "parameters": {
            "type": "object",
            "properties": {
                "estado": {
                    "type": "string",
                    "description": "Filtrar por estado: 'activo', 'cerrado', 'todos'. Por defecto: 'activo'.",
                },
                "estudiante": {
                    "type": "string",
                    "description": "Nombre del estudiante para filtrar. Dejar vacío para ver todos.",
                },
            },
            "required": [],
        },
    },
]


# ----------------------------- context -----------------------------

def resolve_period(
    db: Session, period_id: Optional[int] = None, label: Optional[str] = None
) -> Optional[Dict[str, Any]]:
    periods = repo.list_periods(db)
    if period_id is not None:
        return repo.resolve_period(db, period_id, None)
    if label:
        return repo.resolve_period(db, None, label)
    today = datetime.utcnow().date()
    for p in periods:
        start, end = p.get("fecha_inicio"), p.get("fecha_fin")
        if start and end and start <= today <= end:
            return p
    return periods[-1] if periods else None


def _as_date(value: Any) -> Optional[Any]:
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


def resolve_teacher_period(
    db: Session,
    iddocente: int,
    period_id: Optional[int] = None,
    label: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Pick the period the agent should use.

    With no explicit period, prefer a current non-definitive period that has
    activities for this teacher. The calendar-current "Periodo Definitivo" may
    be a rollup with no direct activities, which made the dashboard look empty.
    """
    if period_id is not None or label:
        return resolve_period(db, period_id, label)

    periods = repo.list_periods(db)
    if not periods:
        return None
    today = datetime.utcnow().date()
    current = [
        p for p in periods
        if p.get("fecha_inicio") and p.get("fecha_fin")
        and p["fecha_inicio"] <= today <= p["fecha_fin"]
    ]
    non_def = [p for p in current if not p.get("definitivo")]
    candidates = non_def or current

    activities = repo.teacher_activities(db, iddocente)
    counts: Dict[int, int] = {}
    for a in activities:
        pid = a.get("idperiodo")
        if pid is None:
            continue
        counts[int(pid)] = counts.get(int(pid), 0) + 1

    for p in candidates:
        if counts.get(int(p["id"]), 0) > 0:
            return p

    # No current period with data: use the latest period by its calendar end,
    # not by an isolated activity date (which can be an outlier).
    with_data = [p for p in periods if counts.get(int(p["id"]), 0) > 0]
    non_def_with_data = [p for p in with_data if not p.get("definitivo")]
    pool = non_def_with_data or with_data
    if pool:
        pool.sort(key=lambda p: (p.get("fecha_fin") or date.min), reverse=True)
        return pool[0]
    return candidates[0] if candidates else (periods[-1] if periods else None)


CAPABILITY_CATALOG: List[Dict[str, Any]] = [
    {"id": "F01", "nombre": "Pendientes y corte", "prompt": "¿Qué registros pendientes tengo antes del cierre?", "tool": "contexto + get_proactive_recommendations"},
    {"id": "F02", "nombre": "Malla curricular", "prompt": "¿Cómo va la malla y qué temas no tienen evidencia?", "tool": "get_curriculum_coverage"},
    {"id": "F03", "nombre": "Analizar una evaluación", "prompt": "Analiza los resultados de la actividad ...", "tool": "analyze_activity"},
    {"id": "F04", "nombre": "Estudiante y PDM", "prompt": "¿Cómo le va a ... y qué apoyo requiere?", "tool": "get_student_detail + prepare_pdm"},
    {"id": "F05", "nombre": "Reglas SIE", "prompt": "Revisa las reglas de evaluación del SIE", "tool": "get_sie_rules + verify_sie_rules"},
    {"id": "F06", "nombre": "Planeación de actividad", "prompt": "Prepárame una guía/rúbrica de ...", "tool": "prepare_activity_plan"},
    {"id": "F07", "nombre": "Alineación con el PEI", "prompt": "¿Esta actividad se alinea con el PEI?", "tool": "align_with_pei"},
    {"id": "F08", "nombre": "Plantillas", "prompt": "¿Qué plantillas tengo? / Diligencia la plantilla ...", "tool": "list_templates + fill_template_draft"},
    {"id": "P01", "nombre": "Periodo vigente", "prompt": "Analiza el último periodo vigente", "tool": "analyze_period"},
    {"id": "P02", "nombre": "Evolución por periodos", "prompt": "Compara la evolución de los últimos periodos", "tool": "compare_periods"},
    {"id": "P03", "nombre": "Sobrecarga de evaluaciones", "prompt": "¿Hay días con varias evaluaciones?", "tool": "get_proactive_recommendations"},
    {"id": "P04", "nombre": "Estrategias de evaluación", "prompt": "¿Qué variedad de estrategias tengo?", "tool": "get_strategy_report"},
    {"id": "P05", "nombre": "Competencias con dificultad", "prompt": "¿Qué competencias muestran dificultad?", "tool": "get_competency_gaps"},
    {"id": "P06", "nombre": "Documentos institucionales", "prompt": "¿Qué documentos institucionales tengo?", "tool": "get_institutional_context"},
    {"id": "P07", "nombre": "Seguimiento de estudiante", "prompt": "¿Cómo va el estudiante ...?", "tool": "get_student_followup"},
    {"id": "P08", "nombre": "Material de apoyo", "prompt": "Prepara material de apoyo con este documento", "tool": "adjunto + contexto"},
]


def _norm_text(value: str) -> str:
    import unicodedata

    text = (value or "").strip().lower()
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", text)


def _unique_activities(activities: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen = set()
    out: List[Dict[str, Any]] = []
    for act in activities:
        key = (
            str(act.get("actividad") or "").strip().lower(),
            str(act.get("asignatura") or "").strip().lower(),
            str(act.get("grupo") or "").strip().lower(),
        )
        if key in seen:
            continue
        seen.add(key)
        out.append(act)
    return out


def _alert_detail(rec: Dict[str, Any]) -> str:
    kind = rec.get("kind")
    ev = rec.get("evidence") or {}
    if kind == "evaluacion_sobrecargada":
        casos = ev.get("casos") or []
        return "; ".join(
            f"{c.get('fecha')} {c.get('grupo')} ({len(c.get('actividades') or [])} actividades)"
            for c in casos[:6]
        )
    if kind == "registros_pendientes":
        return f"{ev.get('pendientes')} registros en {len(ev.get('actividades') or [])} actividades"
    if kind == "estudiantes_bajo_umbral":
        students = ev.get("estudiantes") or []
        return "; ".join(
            f"{s.get('nombre')} ({s.get('promedio')})" for s in students[:5]
        )
    if kind == "notas_bajas_individuales":
        return (
            f"{ev.get('notas_bajas')} notas en "
            f"{ev.get('estudiantes_con_nota_baja')} estudiantes"
        )
    return (rec.get("reason") or "")[:180]


def build_context(
    db: Session,
    *,
    iddocente: int,
    institution_id: str,
    period_id: Optional[int] = None,
    refresh_recommendations: bool = False,
) -> Dict[str, Any]:
    period = resolve_teacher_period(db, iddocente, period_id)
    pid = int(period["id"]) if period else period_id
    today = datetime.utcnow().date()

    ctx = context_summary(db, institution_id, now=today)
    if refresh_recommendations:
        computed = compute_candidates(
            db, iddocente=iddocente, institution_id=institution_id,
            period_id=pid, now=today,
        )
        upsert_recommendations(
            db, iddocente=iddocente, institution_id=institution_id,
            candidates=computed["candidates"], period_id=pid, corte_label=None,
        )
    subjects = repo.teacher_subjects(db, iddocente)
    recos = list_recommendations(
        db, iddocente=iddocente, institution_id=institution_id, period_id=pid
    )
    cov = coverage(
        db, iddocente=iddocente, institution_id=institution_id, period_id=pid
    )
    strategies = strategy_report(
        db, iddocente=iddocente, institution_id=institution_id, period_id=pid
    )
    last_period = period_analysis(db, iddocente=iddocente, period_id=pid)

    rules = repo.active_rules(db, institution_id)
    pei_doc = repo.active_doc(db, institution_id, "pei")
    templates = (
        db.query(InstitutionalTemplate)
        .filter(
            InstitutionalTemplate.institution_id == institution_id,
            InstitutionalTemplate.is_active.is_(True),
        )
        .all()
    )

    return {
        "periodo": {
            "id": pid,
            "nombre": period.get("nombre") if period else None,
            "definitivo": bool(period.get("definitivo")) if period else None,
        },
        "asignaturas": sorted({
            str(s.get("asignatura")) for s in subjects if s.get("asignatura")
        }),
        "grupos": sorted({
            f"{s.get('grado')} {s.get('grupo')}" for s in subjects
        }),
        "institucion": {
            "id": institution_id,
            "documentos": {
                k: [{"name": d["name"], "version": d["version"]} for d in docs]
                for k, docs in (ctx.get("documents") or {}).items()
            },
            "faltantes": ctx.get("missing_documents") or [],
            "vencimientos": ctx.get("deadlines") or [],
            "capacidades": ctx.get("capabilities") or {},
            "limites": ctx.get("limits") or [],
        },
        "prioridad_actual": (
            {
                "id": recos["recommendations"][0]["id"],
                "kind": recos["recommendations"][0]["kind"],
                "title": recos["recommendations"][0]["title"],
                "reason": recos["recommendations"][0]["reason"],
                "evidence": recos["recommendations"][0]["evidence"],
                "deadline": recos["recommendations"][0]["deadline"],
                "options": recos["recommendations"][0]["options"],
            }
            if recos.get("recommendations")
            else None
        ),
        "alertas": {
            "activas": recos["active"],
            "items": [
                {
                    "id": r["id"], "kind": r["kind"], "title": r["title"],
                    "reason": r["reason"], "priority": r["priority"],
                    "status": r["status"], "evidence": r["evidence"],
                    "deadline": r["deadline"], "options": r["options"],
                }
                for r in recos["recommendations"][:8]
            ],
            "resumen": [
                {
                    "kind": r["kind"],
                    "title": r["title"],
                    "status": r["status"],
                    "detail": _alert_detail(r),
                }
                for r in recos["recommendations"][:8]
            ],
        },
        "cobertura": {
            "available": cov.get("available"),
            "indicadores": cov.get("indicators"),
            "reason": cov.get("reason"),
        },
        "reglas_sie": [
            {
                "code": r.code, "name": r.name, "scope": r.scope,
                "severity": r.severity, "version": r.version,
            }
            for r in rules
        ],
        "pei": {
            "name": pei_doc.name if pei_doc else None,
            "version": pei_doc.version if pei_doc else None,
            "criteria": (pei_doc.meta or {}).get("criteria", []) if pei_doc else [],
        },
        "plantillas": [
            {
                "id": t.id, "name": t.name, "version": t.version,
                "format": (t.filename.rsplit(".", 1)[-1] if "." in t.filename else ""),
                "fields": extract_fields(t.filename, t.content),
                "is_institutional": t.is_institutional,
            }
            for t in templates
        ],
        "estrategias": {
            "total": strategies.get("total_actividades"),
            "predominante": strategies.get("predominant"),
            "limitacion": strategies.get("limitation"),
        },
        "ultimo_periodo_vigente": last_period,
        "capacidades": CAPABILITY_CATALOG,
        "fecha": today.isoformat(),
    }


# ----------------------------- tools -----------------------------

def _strip_base64(result: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(result, dict):
        return result
    cleaned = dict(result)
    if isinstance(cleaned.get("content_base64"), str):
        cleaned["content_base64_len"] = len(cleaned["content_base64"])
        cleaned.pop("content_base64", None)
    return cleaned


def execute_tool(
    name: str,
    args: Dict[str, Any],
    *,
    db_url: str,
    iddocente: int,
    institution_id: str,
    period_id: Optional[int],
    role: str,
    user_message: str,
) -> Dict[str, Any]:
    """Execute a copilot tool against real services. Deterministic, no LLM."""
    args = args or {}
    try:
        with session(db_url) as db:
            period = resolve_teacher_period(db, iddocente, period_id)
            pid = int(period["id"]) if period else period_id

            if name == "get_institutional_context":
                return context_summary(db, institution_id)

            if name == "get_proactive_recommendations":
                computed = compute_candidates(
                    db, iddocente=iddocente, institution_id=institution_id,
                    period_id=pid,
                )
                saved = upsert_recommendations(
                    db, iddocente=iddocente, institution_id=institution_id,
                    candidates=computed["candidates"], period_id=pid,
                    corte_label=None,
                )
                listed = list_recommendations(
                    db, iddocente=iddocente, institution_id=institution_id,
                    period_id=pid,
                )
                return {
                    "recommendations": listed["recommendations"],
                    "limits": computed["limits"],
                    "created": saved["created"],
                }

            if name == "get_sie_rules":
                rules = repo.active_rules(db, institution_id)
                return {
                    "rules": [
                        {
                            "code": r.code, "name": r.name, "scope": r.scope,
                            "severity": r.severity, "version": r.version,
                            "condition": r.condition,
                        }
                        for r in rules
                    ],
                    "note": (
                        "Sin datos concretos (p. ej. ponderaciones) no se declara "
                        "cumplimiento; se requiere verificar con verify_sie_rules."
                    ),
                }

            if name == "align_with_pei":
                return pei_alignment(
                    db, institution_id,
                    str(args.get("activity_text") or user_message),
                )

            if name == "verify_sie_rules":
                rules = repo.active_rules(db, institution_id, args.get("scope", "grades"))
                return verify_rules(rules, args.get("payload") or {})

            if name == "get_curriculum_coverage":
                return coverage(
                    db, iddocente=iddocente, institution_id=institution_id,
                    period_id=pid,
                )

            if name == "analyze_period":
                return period_analysis(db, iddocente=iddocente, period_id=pid)

            if name == "compare_periods":
                return period_comparison(db, iddocente=iddocente)

            if name == "get_subject_summary":
                analysis = period_analysis(db, iddocente=iddocente, period_id=pid)
                return {
                    "period": analysis.get("period"),
                    "available": analysis.get("available"),
                    "subjects": analysis.get("subjects", []),
                }

            if name == "get_learning_alerts":
                from app.copilot.reporting import learning_alerts

                return learning_alerts(
                    db, iddocente=iddocente, period_id=pid
                )

            if name == "analyze_activity":
                from app.copilot.analysis import analyze_activity

                return analyze_activity(
                    db, iddocente=iddocente, actividad=str(args.get("actividad", "")),
                    asignatura=args.get("asignatura"), period_id=pid,
                )

            if name == "get_strategy_report":
                return strategy_report(
                    db, iddocente=iddocente, institution_id=institution_id,
                    period_id=pid,
                )

            if name == "get_competency_gaps":
                from app.copilot.coordination import competency_gaps

                return competency_gaps(db, iddocente=iddocente, period_id=pid)

            if name == "get_student_followup":
                # async helper; execute on a fresh loop to keep the tool sync
                import asyncio

                from app.services.teacher_context_service import (
                    get_student_detail_for_teacher,
                )

                result = asyncio.run(
                    get_student_detail_for_teacher(
                        iddocente, db_url, str(args.get("name", ""))
                    )
                )
                return {
                    "student": (result.get("meta") or {}).get("estudiante"),
                    "results": result.get("result") or [],
                    "meta": result.get("meta") or {},
                }

            if name == "prepare_activity_plan":
                # The agent only prepares a preview. The concrete action is
                # executed later from the pending-action confirmation flow.
                result = create_activity_plan(
                    db,
                    iddocente=iddocente,
                    institution_id=institution_id,
                    asignatura=str(args.get("asignatura", "")),
                    grado=str(args.get("grado", "")),
                    competencia=str(args.get("competencia", "")),
                    tema=str(args.get("tema", "")),
                    duration_min=int(args.get("duration_min", 45) or 45),
                    instrument=str(args.get("instrument", "prueba escrita")),
                    description=str(args.get("description", "")),
                    rubric=args.get("rubric") or [],
                    approve=False,
                    actor=str(iddocente),
                )
                result["approval_required"] = True
                result["proposed_args"] = {
                    "asignatura": args.get("asignatura", ""),
                    "grado": args.get("grado", ""),
                    "competencia": args.get("competencia", ""),
                    "tema": args.get("tema", ""),
                    "duration_min": int(args.get("duration_min", 45) or 45),
                    "instrument": args.get("instrument", "prueba escrita"),
                    "description": args.get("description", ""),
                    "rubric": args.get("rubric") or [],
                }
                result["approval_hint"] = (
                    "El docente debe confirmar esta vista previa para crearla."
                )
                return result

            if name == "prepare_pdm":
                result = create_pdm(
                    db,
                    iddocente=iddocente,
                    institution_id=institution_id,
                    student_ref=str(args.get("student_ref", "")),
                    competencia=str(args.get("competencia", "")),
                    objective=str(args.get("objective", "")),
                    activities=args.get("activities") or [],
                    evidence_expected=args.get("evidence_expected"),
                    approve=False,
                    actor=str(iddocente),
                )
                result["approval_required"] = True
                result["proposed_args"] = {
                    "student_ref": args.get("student_ref", ""),
                    "competencia": args.get("competencia", ""),
                    "objective": args.get("objective", ""),
                    "activities": args.get("activities") or [],
                    "evidence_expected": args.get("evidence_expected"),
                }
                result["approval_hint"] = (
                    "El docente debe confirmar esta vista previa para crearlo."
                )
                return result


            if name == "prepare_student_pdm":
                from app.copilot.reporting import period_analysis
                from app.services.teacher_context_service import (
                    student_name_matches,
                )

                student_ref = str(args.get("student_ref") or "").strip()
                students = repo.teacher_students(db, iddocente)
                matches = [
                    st for st in students
                    if student_name_matches(st["nombre"], student_ref)
                ]
                if not matches and student_ref:
                    folded = _norm_text(student_ref)
                    matches = [
                        st for st in students
                        if folded and folded in _norm_text(st["nombre"])
                    ]
                if not matches:
                    return {
                        "error": "No encontré ese estudiante en tu alcance.",
                        "available_students": [st["nombre"] for st in students[:12]],
                    }
                period_notes = repo.notes_for_teacher(
                    db, iddocente, period_id=pid
                )
                by_sid: Dict[Any, List[Dict[str, Any]]] = {}
                for n in period_notes:
                    if n.get("nota") is not None:
                        by_sid.setdefault(n.get("idestumatricula"), []).append(n)
                with_notes = [
                    st for st in matches if by_sid.get(st["idestumatricula"])
                ]
                if with_notes:
                    matches = with_notes
                student = matches[0]
                sid = student["idestumatricula"]
                notes = by_sid.get(sid, [])
                by_subject: Dict[str, Dict[str, Any]] = {}
                for n in notes:
                    if n.get("nota") is None:
                        continue
                    bucket = by_subject.setdefault(
                        str(n.get("asignatura")),
                        {"values": [], "low": 0},
                    )
                    value = float(n["nota"])
                    bucket["values"].append(value)
                    if value < 3.0:
                        bucket["low"] += 1
                rows = sorted(
                    (
                        {
                            "asignatura": subject,
                            "promedio": round(sum(b["values"]) / len(b["values"]), 2),
                            "notas": len(b["values"]),
                            "notas_bajas": b["low"],
                        }
                        for subject, b in by_subject.items()
                    ),
                    key=lambda x: x["promedio"],
                )
                if not rows:
                    return {
                        "error": (
                            f"{student['nombre']} no tiene notas válidas en el "
                            "periodo vigente."
                        )
                    }
                weak = [r for r in rows if r["promedio"] < 3.0]
                chosen = weak or rows[:2]
                activities = [
                    {
                        "materia": r["asignatura"],
                        "promedio": r["promedio"],
                        "notas": r["notas"],
                        "notas_bajas": r["notas_bajas"],
                        "accion_sugerida": (
                            f"Refuerzo focalizado en {r['asignatura']} con "
                            "activación, modelado y práctica guiada."
                        ),
                        "evidencia": (
                            f"Actividad de mejora y registro de avance en "
                            f"{r['asignatura']}."
                        ),
                    }
                    for r in chosen
                ]
                subject_names = ", ".join(r["asignatura"] for r in chosen)
                objective = (
                    f"Mejorar el rendimiento de {student['nombre']} en "
                    f"{subject_names}."
                )
                preview = create_pdm(
                    db,
                    iddocente=iddocente,
                    institution_id=institution_id,
                    student_ref=student["nombre"],
                    competencia="Plan de mejoramiento focalizado por materias",
                    objective=objective,
                    activities=activities,
                    evidence_expected=(
                        "Actividades aplicadas y avance registrado en las materias "
                        "priorizadas."
                    ),
                    approve=False,
                    actor=str(iddocente),
                )
                preview["analysis"] = {
                    "student": student["nombre"],
                    "period": period_analysis(db, iddocente=iddocente, period_id=pid).get("period"),
                    "subjects": rows,
                    "weak_subjects": [r["asignatura"] for r in chosen],
                }
                preview["approval_required"] = True
                preview["proposed_args"] = {
                    "student_ref": student["nombre"],
                    "competencia": "Plan de mejoramiento focalizado por materias",
                    "objective": objective,
                    "activities": activities,
                    "evidence_expected": (
                        "Actividades aplicadas y avance registrado en las materias "
                        "priorizadas."
                    ),
                }
                preview["approval_hint"] = (
                    "El docente debe confirmar esta vista previa para crear el PDM."
                )
                return preview

            if name == "prepare_support_material":
                from app.copilot.reporting import learning_alerts
                from app.services.support_material_pdf_service import (
                    build_support_material_attachment,
                )

                alerts = learning_alerts(db, iddocente=iddocente, period_id=pid)
                activities = alerts.get("actividades_con_reprobados") or []
                if not activities:
                    activities = (
                        (alerts.get("actividades_debiles") or {}).get("actividades")
                        or []
                    )
                only_activity = str(args.get("actividad") or "").strip().lower()
                only_subject = str(args.get("asignatura") or "").strip().lower()
                if only_activity:
                    filtered = [
                        act for act in activities
                        if only_activity in str(act.get("actividad") or "").lower()
                    ]
                    if filtered:
                        activities = filtered
                if only_subject:
                    filtered = [
                        act for act in activities
                        if only_subject in str(act.get("asignatura") or "").lower()
                    ]
                    if filtered:
                        activities = filtered
                if not activities:
                    return {
                        "message": (
                            "No encontré actividades con bajo rendimiento para "
                            "preparar material."
                        ),
                        "activities": [],
                    }
                top = _unique_activities(activities)[:4]
                activity_cards = [
                    {
                        "idactividad": act.get("idactividad"),
                        "actividad": act.get("actividad"),
                        "asignatura": act.get("asignatura"),
                        "grupo": act.get("grupo"),
                        "reprobados": act.get("reprobados", 0),
                        "steps": [
                            "Activación: recuperar saberes previos.",
                            "Modelado: resolver un caso paso a paso.",
                            "Práctica guiada: ejercicios graduados.",
                            "Verificación: problema aplicado y retroalimentación.",
                        ],
                        "evidence": "Procedimiento y explicación del estudiante.",
                    }
                    for act in top
                ]
                lines = [
                    "# Material de apoyo",
                    "",
                    "Borrador para revisar con el docente. Sin documento original, "
                    "es una propuesta pedagógica de refuerzo.",
                    "",
                ]
                for act in top:
                    lines.extend(
                        [
                            f"## {act.get('actividad')} — {act.get('asignatura', '')}",
                            f"- Reprobados (nota < 3.0): {act.get('reprobados', 0)}",
                            "",
                            "### Secuencia sugerida (45–60 min)",
                            "1. **Activación (10 min):** recuperar saberes previos con un ejemplo breve.",
                            "2. **Modelado (15 min):** resolver un caso paso a paso y explicar decisiones.",
                            "3. **Práctica guiada (20 min):** ejercicios graduados con apoyo.",
                            "4. **Verificación (10 min):** un problema aplicado y retroalimentación.",
                            "",
                            "**Evidencia:** procedimiento y explicación del estudiante.",
                            "",
                        ]
                    )
                markdown = "\n".join(lines)
                attachment = build_support_material_attachment(
                    markdown,
                    title="Material de apoyo",
                    source_name="Actividades con bajo rendimiento",
                )
                return {
                    "message": (
                        f"Preparé material de apoyo para {len(top)} actividad(es) "
                        "con estudiantes de bajo rendimiento."
                    ),
                    "activities": top,
                    "filename": (attachment or {}).get("filename"),
                    "mime_type": (attachment or {}).get("mime_type"),
                    "content_base64": (attachment or {}).get("content_base64"),
                    "size_bytes": (attachment or {}).get("size_bytes"),
                    "activity_cards": activity_cards,
                    "note": (
                        "Borrador sujeto a revisión; adjunta el documento original "
                        "para alinearlo."
                    ),
                }

            if name == "list_templates":
                rows = (
                    db.query(InstitutionalTemplate)
                    .filter(
                        InstitutionalTemplate.institution_id == institution_id,
                        InstitutionalTemplate.is_active.is_(True),
                    )
                    .all()
                )
                return {
                    "templates": [
                        {
                            "id": r.id, "name": r.name, "version": r.version,
                            "format": (r.filename.rsplit(".", 1)[-1] if "." in r.filename else ""),
                            "fields": extract_fields(r.filename, r.content),
                            "is_institutional": r.is_institutional,
                        }
                        for r in rows
                    ]
                }

            if name == "fill_template_draft":
                tpl = db.get(InstitutionalTemplate, int(args.get("template_id", 0)))
                if tpl is None or tpl.institution_id != institution_id:
                    return {"error": "Plantilla no encontrada"}
                result = fill_template(
                    db, template=tpl, values=args.get("values") or {},
                    output_name=args.get("output_name"),
                )
                import base64

                payload = {
                    "filename": result["filename"],
                    "fields_applied": result["fields_applied"],
                    "warnings": result["warnings"],
                    "stored": None,
                    "approval_required": True,
                    "content_base64": base64.b64encode(
                        result["content"]
                    ).decode("ascii"),
                    "proposed_args": {
                        "template_id": tpl.id,
                        "values": args.get("values") or {},
                        "output_name": args.get("output_name"),
                    },
                    "approval_hint": (
                        "El docente debe confirmar para guardar el documento generado."
                    ),
                }
                return payload

            if name == "get_coordination_report":
                from app.copilot.coordination import coordination_report

                report = coordination_report(
                    db, iddocente=iddocente, institution_id=institution_id,
                    period_id=pid,
                )
                if role == "docente":
                    # Teacher-safe view: own scope only, no institution-wide
                    # permanence/tenure data.
                    report.pop("permanence", None)
                    report["scope_note"] = (
                        "Vista del docente: datos de su propio alcance; los "
                        "reportes institucionales completos requieren rol de "
                        "coordinación o rectoría."
                    )
                return report

            if name == "update_recommendation_status":
                return {
                    "requires_approval": True,
                    "message": "Confirma si quieres actualizar esta alerta.",
                    "proposed_args": {
                        "recommendation_id": args.get("recommendation_id"),
                        "status": args.get("status"),
                        "note": args.get("note"),
                    },
                    "approval_hint": (
                        "Resolver exige criterio y evidencia; se aplicará tras confirmar."
                    ),
                }

            if name == "get_grades_summary":
                from app.copilot import reporting
                asignatura = args.get("asignatura", "").strip()
                grupo = args.get("grupo", "").strip()
                if not asignatura:
                    return {"error": "Asignatura requerida."}
                result = reporting.get_grades_by_subject(
                    db, iddocente=iddocente, asignatura=asignatura,
                    grupo=grupo or None, period_id=pid
                )
                return result or {"mensaje": "Sin calificaciones para esa asignatura."}

            if name == "list_pdm":
                from app.copilot import repo as copilot_repo
                estado = args.get("estado", "activo").lower()
                estudiante = args.get("estudiante", "").strip()
                pdms = copilot_repo.list_pdm(
                    db, iddocente=iddocente, estado=estado, estudiante=estudiante
                )
                return {
                    "cantidad": len(pdms),
                    "planes": pdms[:20],
                    "mensaje": f"Se encontraron {len(pdms)} planes de mejoramiento."
                }

            return {"error": f"Herramienta desconocida: {name}"}
    except Exception as exc:  # never break the agent turn on a tool error
        logger.exception("Copilot tool failed: %s", name)
        return {"error": f"No pude ejecutar {name}: {exc}"}


# ----------------------------- pending actions -----------------------------

def save_pending_action(
    *,
    db_url: str,
    institution_id: str,
    iddocente: int,
    conversation_id: str,
    tool: str,
    args: Dict[str, Any],
) -> Optional[int]:
    from app.copilot import actions

    try:
        with session(db_url) as db:
            row = actions.save_pending(
                db, institution_id=institution_id, iddocente=iddocente,
                conversation_id=conversation_id, tool=tool, args=args,
            )
            return row.id
    except Exception as exc:
        logger.warning("Could not persist pending action: %s", exc)
        return None


def resolve_pending(
    *,
    db_url: str,
    institution_id: str,
    iddocente: int,
    conversation_id: str,
    message: str,
    actor: str,
) -> Optional[Dict[str, Any]]:
    """If there is a pending preview and the user confirms/cancels, act."""
    from app.copilot import actions

    with session(db_url) as db:
        pending = actions.get_pending(
            db, institution_id=institution_id, iddocente=iddocente,
            conversation_id=conversation_id,
        )
        if pending is None:
            return None
        if actions.is_cancellation(message):
            actions.cancel_pending(db, pending)
            return {
                "kind": "cancelled",
                "tool": pending.tool,
                "response": (
                    "Listo, cancelé la acción pendiente. No se guardó nada. "
                    "¿Quieres ajustar la propuesta?\n"
                    "Opciones: Cambiar tema · Ver otra propuesta · Más tarde"
                ),
                "options": ["Cambiar tema", "Ver otra propuesta", "Más tarde"],
                "evidence": [],
            }
        if not user_approved(message):
            return None
        try:
            result = actions.execute_pending(db, pending, actor=actor)
        except Exception as exc:
            logger.exception("Pending action execution failed")
            return {
                "kind": "error",
                "tool": pending.tool,
                "response": (
                    f"No pude ejecutar la acción pendiente: {exc}. "
                    "Puedes intentarlo de nuevo o ajustar la propuesta.\n"
                    "Opciones: Reintentar · Ajustar · Cancelar"
                ),
                "options": ["Reintentar", "Ajustar", "Cancelar"],
                "evidence": [{"tool": pending.tool, "result": {"error": str(exc)}}],
            }
        return {
            "kind": "executed",
            "tool": pending.tool,
            "args": pending.args,
            "result": result,
            "response": _confirmation_message(pending.tool, result),
            "options": _confirmation_options(pending.tool),
            "evidence": [{"tool": pending.tool, "result": _strip_base64(result)}],
        }


def _confirmation_message(tool: str, result: Dict[str, Any]) -> str:
    if tool == "prepare_activity_plan":
        return (
            f"Listo, creé la actividad «{result.get('tema') or 'sin tema'}» con su "
            "rúbrica, sujeta a tu revisión final.\n"
            "Opciones: Ver actividad · Ajustar · Crear otra"
        )
    if tool in ("prepare_pdm", "prepare_student_pdm"):
        return (
            f"Listo, creé el PDM para «{result.get('student_ref') or 'el estudiante'}» "
            "en estado pendiente.\n"
            "Opciones: Ver PDM · Registrar evidencia · Ajustar"
        )
    if tool == "fill_template_draft":
        return (
            f"Listo, guardé el documento «{result.get('filename')}» como borrador revisado.\n"
            "Opciones: Descargar · Editar · Guardar plantilla limpia"
        )
    if tool == "update_recommendation_status":
        return (
            f"Actualicé la alerta a estado «{result.get('status')}».\n"
            "Opciones: Ver historial · Ver otras alertas · Más tarde"
        )
    return "Acción ejecutada.\nOpciones: Ver detalle · Ajustar · Más tarde"


def _confirmation_options(tool: str) -> List[str]:
    if tool == "prepare_activity_plan":
        return ["Ver actividad", "Ajustar", "Crear otra"]
    if tool in ("prepare_pdm", "prepare_student_pdm"):
        return ["Ver PDM", "Registrar evidencia", "Ajustar"]
    if tool == "fill_template_draft":
        return ["Descargar", "Editar", "Guardar plantilla limpia"]
    if tool == "update_recommendation_status":
        return ["Ver historial", "Ver otras alertas", "Más tarde"]
    return ["Ver detalle", "Ajustar", "Más tarde"]


# ----------------------------- LLM turn -----------------------------

def _tool_defs() -> List[Dict[str, Any]]:
    return [{"type": "function", "function": f} for f in COPILOT_TOOL_DEFINITIONS]


def _as_message_dict(message: Any) -> Dict[str, Any]:
    payload: Dict[str, Any] = {"role": "assistant", "content": message.content or ""}
    if getattr(message, "tool_calls", None):
        payload["tool_calls"] = [
            {
                "id": tc.id,
                "type": "function",
                "function": {
                    "name": tc.function.name,
                    "arguments": tc.function.arguments or "{}",
                },
            }
            for tc in message.tool_calls
        ]
    return payload


async def run_turn(
    *,
    client: Any,
    db_url: str,
    iddocente: int,
    institution_id: str,
    message: str,
    history: Optional[List[Dict[str, str]]] = None,
    period_id: Optional[int] = None,
    role: str = "docente",
    refresh_recommendations: bool = True,
    conversation_id: Optional[str] = None,
) -> Dict[str, Any]:
    """One guided agent turn with tools. Returns grounded answer + options."""
    import asyncio

    conversation_id = conversation_id or f"agent:{iddocente}:{institution_id}"
    pending_response = resolve_pending(
        db_url=db_url, institution_id=institution_id, iddocente=iddocente,
        conversation_id=conversation_id, message=message, actor=str(iddocente),
    )
    if pending_response is not None:
        return {
            "response": pending_response["response"],
            "options": pending_response["options"],
            "function_calls_made": [pending_response["tool"]],
            "evidence": pending_response["evidence"],
            "proposed_action": None,
            "executed_action": pending_response
            if pending_response["kind"] == "executed"
            else None,
            "context": {},
            "timestamp": datetime.utcnow().isoformat(),
        }

    with session(db_url) as db:
        context = build_context(
            db, iddocente=iddocente, institution_id=institution_id,
            period_id=period_id, refresh_recommendations=refresh_recommendations,
        )

    system = (
        AGENT_SYSTEM_PROMPT
        + "\nCONTEXTO_AGENTE (JSON, evidencia verificable; no inventar fuera de aquí):\n"
        + json.dumps(context, ensure_ascii=False, default=str)
    )
    messages: List[Dict[str, Any]] = [{"role": "system", "content": system}]
    for item in (history or [])[-6:]:
        if item.get("role") in ("user", "assistant") and item.get("content"):
            messages.append(
                {"role": item["role"], "content": str(item["content"])}
            )
    messages.append({"role": "user", "content": message})

    calls: List[str] = []
    evidence: List[Dict[str, Any]] = []
    proposed_action: Optional[Dict[str, Any]] = None
    tool_attachment: Optional[Dict[str, Any]] = None
    tool_activity_cards: List[Dict[str, Any]] = []
    final = ""
    coord_re = re.compile(
        r"reprobad|reprobar|nivel bajo|estrategia|variaci[oó]n|diferencia|"
        r"equilibrio|pdm|mejoramiento|efectividad|competencia|carga|"
        r"sobrecarga|calidad|retroaliment|acompa[ñn]|reconoc|mejora|"
        r"convivencia|permanencia|asistencia|accesibil|reporte|"
        r"coordinaci[oó]n|rector[ií]a|secretar[ií]a",
        re.IGNORECASE,
    )
    forced_tool = None
    if role in {"coordinacion", "rectoria", "admin"} and coord_re.search(message):
        forced_tool = "get_coordination_report"
    for round_idx in range(MAX_ROUNDS):
        tool_choice: Any = "auto"
        if forced_tool and round_idx == 0 and not calls:
            tool_choice = {"type": "function", "function": {"name": forced_tool}}
        response = await asyncio.to_thread(
            client.chat.completions.create,
            model="gpt-4o-mini",
            messages=messages,
            temperature=0.2,
            max_tokens=1100,
            tools=_tool_defs(),
            tool_choice=tool_choice,
        )
        assistant = response.choices[0].message
        if not assistant.tool_calls:
            final = assistant.content or ""
            break
        messages.append(_as_message_dict(assistant))
        for tc in assistant.tool_calls:
            name = tc.function.name
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            result = await asyncio.to_thread(
                execute_tool,
                name,
                args,
                db_url=db_url,
                iddocente=iddocente,
                institution_id=institution_id,
                period_id=period_id,
                role=role,
                user_message=message,
            )
            calls.append(name)
            if isinstance(result, dict) and result.get("activity_cards"):
                tool_activity_cards = result["activity_cards"]
            if isinstance(result, dict) and result.get("content_base64"):
                tool_attachment = {
                    "filename": result.get("filename") or "material.pdf",
                    "mime_type": result.get("mime_type") or "application/pdf",
                    "content_base64": result["content_base64"],
                    "size_bytes": result.get("size_bytes")
                    or len(result["content_base64"]),
                }
                result = _strip_base64(result)
            evidence.append({"tool": name, "result": _strip_base64(result)})
            if isinstance(result, dict) and (
                result.get("approval_required") or result.get("requires_approval")
            ):
                proposed_action = {"tool": name, "args": args, "result": result}
                save_pending_action(
                    db_url=db_url,
                    institution_id=institution_id,
                    iddocente=iddocente,
                    conversation_id=conversation_id,
                    tool=name,
                    args=result.get("proposed_args") or args,
                )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": json.dumps(result, ensure_ascii=False, default=str),
                }
            )

    if not final:
        final = (
            "No pude completar la respuesta con las herramientas disponibles. "
            "¿Quieres que lo intente de nuevo con otro alcance?"
        )

    options = _extract_options(final)
    if not options:
        called = set(calls)
        if "get_coordination_report" in called:
            options = ["Ver detalle", "Preparar acción", "Más tarde"]
        elif "get_sie_rules" in called:
            options = ["Verificar con datos", "Ver documentos", "Más tarde"]
        elif "get_curriculum_coverage" in called:
            options = ["Confirmar tema", "Organizar secuencia", "Ver evidencias"]
    return {
        "response": final,
        "options": options,
        "function_calls_made": calls,
        "evidence": evidence[-5:],
        "proposed_action": proposed_action,
        "attachment": tool_attachment,
        "activity_cards": tool_activity_cards,
        "context": {
            "periodo": context["periodo"],
            "faltantes": context["institucion"]["faltantes"],
            "limites": context["institucion"]["limites"],
        },
        "timestamp": datetime.utcnow().isoformat(),
    }


def _extract_options(text: str) -> List[str]:
    match = re.search(r"Opciones:\s*(.+)", text or "", re.IGNORECASE)
    if not match:
        return []
    raw = match.group(1)
    raw = re.sub(r"[*_`\"“”]", "", raw)
    # Numbered lists: "1. A 2. B 3. C"
    if re.search(r"(^|\s)\d+[.)]\s", raw):
        parts = re.split(r"\s*\d+[.)]\s*", raw)
        cleaned = [p.strip(" .-") for p in parts if p.strip(" .-")]
        if len(cleaned) >= 2:
            return cleaned[:4]
    # Bullet lists: "Opciones:\n- A\n- B\n- C"
    if "\n" in raw or re.search(r"(^|\s)-\s", raw):
        parts = [
            re.sub(r"^\s*[-•]\s*", "", line).strip()
            for line in raw.splitlines()
            if line.strip()
        ]
        cleaned = [p.strip(" .-") for p in parts if p.strip(" .-")]
        if len(cleaned) >= 2:
            return cleaned[:4]
    parts = re.split(r"\s*[·|]\s*|\s*,\s*|\s+y\s+", raw)
    cleaned = [p.strip(" .-") for p in parts if p.strip(" .-")]
    return cleaned[:4]


def build_institutional_help(
    db: Session,
    *,
    iddocente: int,
    institution_id: str,
    period_id: Optional[int] = None,
) -> Dict[str, Any]:
    """Structured help for malla, SIE, PEI, critical activity and templates."""
    from app.copilot.analysis import analyze_activity
    from app.copilot.curriculum import coverage
    from app.copilot.institutional import pei_alignment
    from app.copilot.reporting import learning_alerts

    ctx = build_context(
        db, iddocente=iddocente, institution_id=institution_id,
        period_id=period_id, refresh_recommendations=False,
    )
    pid = (ctx.get("periodo") or {}).get("id") or period_id
    period_name = (ctx.get("periodo") or {}).get("nombre") or "periodo vigente"

    cov = coverage(
        db, iddocente=iddocente, institution_id=institution_id, period_id=pid
    )
    topics = cov.get("topics") or []
    topics_without = [t for t in topics if not t.get("evaluado")]
    topic_names = [
        t.get("tema") for t in topics_without[:6] if t.get("tema")
    ]

    alerts = learning_alerts(db, iddocente=iddocente, period_id=pid)
    critical = (alerts.get("actividades_con_reprobados") or [None])[0]
    critical_analysis = None
    if critical:
        critical_analysis = analyze_activity(
            db, iddocente=iddocente,
            actividad=str(critical.get("actividad") or ""),
            period_id=pid,
            idactividad=critical.get("idactividad"),
        )

    notes = repo.notes_for_teacher(db, iddocente, period_id=pid)
    values = [float(n["nota"]) for n in notes if n.get("nota") is not None]
    escala_ok = bool(values) and all(1.0 <= v <= 5.0 for v in values)

    rules = ctx.get("reglas_sie") or []
    rule_codes = {r.get("code") for r in rules}
    sie = []
    if "SIE-PESO" in rule_codes:
        sie.append({
            "code": "SIE-PESO",
            "name": "Ponderaciones suman 100",
            "status": "no_evaluable",
            "reason": "Faltan las ponderaciones del periodo para verificar.",
        })
    if "SIE-CRIT" in rule_codes:
        missing_competence = sum(
            1 for act in repo.teacher_activities(db, iddocente, period_id=pid)
            if act.get("competencia_id") is None
        )
        sie.append({
            "code": "SIE-CRIT",
            "name": "Actividad con competencia y criterio",
            "status": "no_cumple" if missing_competence else "requiere_revision",
            "reason": (
                f"{missing_competence} actividades sin competencia vinculada."
                if missing_competence
                else "No hay criterios estructurados para verificar."
            ),
        })
    if "SIE-ESCALA" in rule_codes:
        sie.append({
            "code": "SIE-ESCALA",
            "name": "Nota dentro de la escala 1.0–5.0",
            "status": "cumple" if escala_ok else "no_cumple",
            "reason": (
                "Todas las notas válidas están en la escala."
                if escala_ok
                else "Hay notas fuera de la escala configurada."
            ),
        })

    target_text = (
        str(critical.get("actividad")) if critical
        else (topic_names[0] if topic_names else "guía de refuerzo del periodo")
    )
    pei = pei_alignment(db, institution_id, target_text)
    templates = ctx.get("plantillas") or []
    deadlines = (ctx.get("institucion") or {}).get("vencimientos") or []
    next_deadline = deadlines[0] if deadlines else None
    suggested_topic = topic_names[0] if topic_names else None

    lines: List[str] = [f"Ayuda institucional · {period_name}", ""]
    lines.append("**Próximo corte / evaluación**")
    if next_deadline:
        lines.append(
            f"- {next_deadline.get('label')} ({next_deadline.get('date')}, "
            f"{next_deadline.get('days_left')} días)."
        )
    else:
        lines.append("- Sin calendario con cortes próximos.")
    lines.append(
        f"- Acción sugerida: preparar guía + rúbrica"
        + (f" para «{suggested_topic}»." if suggested_topic else " para la próxima evaluación.")
    )
    lines.append("")

    lines.append("**Malla curricular**")
    if cov.get("available"):
        if topic_names:
            lines.append("- Temas sin evidencia: " + "; ".join(topic_names) + ".")
        else:
            lines.append("- Sin temas pendientes de evidencia.")
        lines.append("- Acción: organizar secuencia o confirmar ejecución de un tema.")
    else:
        lines.append(f"- {cov.get('reason') or 'Malla no disponible.'}")
    lines.append("")

    lines.append("**Reglas SIE**")
    if sie:
        for r in sie:
            lines.append(
                f"- {r['code']} ({r['name']}): **{r['status']}** — {r['reason']}"
            )
        lines.append("- Acción: revisar ponderaciones y criterios con el responsable.")
    else:
        lines.append("- No hay reglas SIE configuradas.")
    lines.append("")

    lines.append("**Alineación PEI**")
    if pei.get("available"):
        matches = pei.get("matches") or []
        if matches:
            lines.append(
                "- Criterios que se alinean: "
                + "; ".join(m.get("code") or m.get("text") for m in matches[:4])
                + "."
            )
        else:
            lines.append("- No se encontraron coincidencias directas; requiere revisión.")
        lines.append("- " + (pei.get("disclaimer") or "Requiere revisión institucional."))
    else:
        lines.append(f"- {pei.get('reason') or 'PEI no disponible.'}")
    lines.append("")

    lines.append("**Actividad crítica**")
    if critical:
        lines.append(
            f"- {critical.get('actividad')} ({critical.get('asignatura')}, "
            f"{critical.get('grupo')}): {critical.get('reprobados')} reprobados."
        )
        if critical_analysis and critical_analysis.get("available"):
            st = critical_analysis.get("statistics") or {}
            lines.append(
                f"- Promedio {st.get('mean')} · mediana {st.get('median')} · "
                f"válidos {critical_analysis.get('valid_records')} · "
                f"pendientes {critical_analysis.get('pending_records')}."
            )
        lines.append("- Acción: revisar instrumento y preparar refuerzo.")
    else:
        lines.append("- Sin actividades con reprobados en el periodo.")
    lines.append("")

    lines.append("**Plantillas**")
    if templates:
        for tpl in templates[:5]:
            fields = tpl.get("fields") or []
            lines.append(
                f"- {tpl.get('name')} v{tpl.get('version')} ({tpl.get('format')}): "
                + (", ".join(fields) if fields else "formato por etiquetas (sin placeholders).")
            )
        lines.append("- Acción: usar plantilla o cargar un formato.")
    else:
        lines.append("- Sin plantillas cargadas.")
    lines.append("")

    sie_summary = ", ".join(f"{r['code']}={r['status']}" for r in sie) or "Sin reglas"
    pei_matches = (pei.get("matches") or []) if pei.get("available") else []
    pei_summary = (
        "Coincidencias: " + ", ".join(
            str(m.get("code") or m.get("text")) for m in pei_matches[:3]
        )
        if pei_matches
        else ("Requiere revisión" if pei.get("available") else "PEI no disponible")
    )
    template_summary = (
        f"{len(templates)} plantilla(s) disponible(s)"
        if templates
        else "Sin plantillas"
    )
    items = [
        {
            "id": "corte",
            "title": "Próximo corte / evaluación",
            "summary": (
                f"{next_deadline.get('label')} · {next_deadline.get('date')} · "
                f"{next_deadline.get('days_left')} días"
                if next_deadline
                else "Sin calendario con cortes próximos"
            ),
            "details": [
                (
                    f"Acción sugerida: preparar guía + rúbrica para "
                    f"«{suggested_topic}»."
                    if suggested_topic
                    else "Acción sugerida: preparar guía + rúbrica para la próxima evaluación."
                )
            ],
            "actions": [
                {
                    "label": "Preparar guía + rúbrica",
                    "prompt": (
                        f"Prepara una guía y rúbrica para {suggested_topic}"
                        if suggested_topic
                        else "Prepara una guía y rúbrica para la próxima evaluación"
                    ),
                }
            ],
        },
        {
            "id": "malla",
            "title": "Malla curricular",
            "summary": (
                f"{len(topic_names)} tema(s) sin evidencia"
                if topic_names
                else ("Sin temas pendientes" if cov.get("available") else "Malla no disponible")
            ),
            "details": topic_names or [cov.get("reason") or "Sin temas pendientes."],
            "actions": [
                {
                    "label": "Organizar secuencia",
                    "prompt": (
                        f"Organiza una secuencia para {topic_names[0]}"
                        if topic_names
                        else "Organiza una secuencia para el próximo tema"
                    ),
                }
            ],
        },
        {
            "id": "sie",
            "title": "Reglas SIE",
            "summary": sie_summary,
            "details": [
                f"{r['code']} ({r['name']}): {r['status']} — {r['reason']}"
                for r in sie
            ] or ["No hay reglas SIE configuradas."],
            "actions": [
                {
                    "label": "Revisar ponderaciones",
                    "prompt": "Revisa las ponderaciones y criterios del SIE",
                }
            ],
        },
        {
            "id": "pei",
            "title": "Alineación PEI",
            "summary": pei_summary,
            "details": [
                pei.get("disclaimer")
                or pei.get("reason")
                or "Requiere revisión institucional."
            ],
            "actions": [
                {
                    "label": "Revisar alineación",
                    "prompt": "Revisa la alineación de la actividad crítica con el PEI",
                }
            ],
        },
        {
            "id": "critica",
            "title": "Actividad crítica",
            "summary": (
                f"{critical.get('actividad')} · {critical.get('reprobados')} reprobados"
                if critical
                else "Sin actividades con reprobados"
            ),
            "details": (
                [
                    f"{critical.get('asignatura')} · {critical.get('grupo')} · "
                    f"{critical.get('reprobados')} reprobados",
                    (
                        f"Promedio {st.get('mean')} · mediana {st.get('median')} · "
                        f"válidos {critical_analysis.get('valid_records')} · "
                        f"pendientes {critical_analysis.get('pending_records')}"
                        if critical_analysis and critical_analysis.get("available")
                        else "Sin análisis estadístico disponible."
                    ),
                ]
                if critical
                else ["Sin actividades con reprobados en el periodo."]
            ),
            "actions": (
                [
                    {
                        "label": "Analizar actividad",
                        "prompt": f"Analiza la actividad {critical.get('actividad')}",
                    },
                    {
                        "label": "Preparar material",
                        "prompt": (
                            f"Prepara material de apoyo para la actividad "
                            f"{critical.get('actividad')} de {critical.get('asignatura')}"
                        ),
                    },
                ]
                if critical
                else []
            ),
        },
        {
            "id": "plantillas",
            "title": "Plantillas",
            "summary": template_summary,
            "details": [
                f"{t.get('name')} v{t.get('version')} ({t.get('format')}): "
                + (", ".join(t.get("fields") or []) if t.get("fields") else "formato por etiquetas (sin placeholders).")
                for t in templates[:5]
            ] or ["Sin plantillas cargadas."],
            "actions": [
                {
                    "label": "Usar plantilla",
                    "prompt": (
                        f"Usa la plantilla {templates[0].get('name')}"
                        if templates
                        else "¿Qué plantillas institucionales tengo?"
                    ),
                }
            ],
        },
    ]

    options = [
        (
            f"Preparar guía + rúbrica para {suggested_topic}"
            if suggested_topic
            else "Preparar guía + rúbrica"
        ),
        (
            f"Organizar secuencia para {suggested_topic}"
            if suggested_topic
            else "Organizar secuencia"
        ),
        "Revisar ponderaciones SIE",
        "Revisar alineación PEI",
        "Analizar actividad crítica",
        "Usar plantilla",
    ]
    return {
        "message": "\n".join(lines),
        "sections": {
            "periodo": ctx.get("periodo"),
            "proximo_corte": next_deadline,
            "malla": {"topics_without_evidence": topic_names, "coverage": cov},
            "sie": sie,
            "pei": pei,
            "actividad_critica": {
                "activity": critical,
                "analysis": critical_analysis,
            },
            "plantillas": templates,
        },
        "items": items,
        "options": options,
        "period": ctx.get("periodo"),
        "limits": (ctx.get("institucion") or {}).get("limites") or [],
        "timestamp": datetime.utcnow().isoformat(),
    }


def build_opening_brief(
    db: Session,
    *,
    iddocente: int,
    institution_id: str,
    period_id: Optional[int] = None,
) -> Dict[str, Any]:
    """Deterministic, comprehensive opening for the main interaction."""
    context = build_context(
        db, iddocente=iddocente, institution_id=institution_id,
        period_id=period_id, refresh_recommendations=True,
    )
    period = context.get("ultimo_periodo_vigente") or {}
    alerts = (context.get("alertas") or {}).get("items") or []
    by_kind: Dict[str, List[Dict[str, Any]]] = {}
    for a in alerts:
        by_kind.setdefault(a.get("kind"), []).append(a)

    available = bool(period.get("available"))
    at_risk_students = (period.get("at_risk") or {}).get("students") or []
    low = period.get("low_notes") or {}
    pending = period.get("pending") or {}
    distribution = period.get("distribution") or {}

    # Overload cases, deduplicated by date+group.
    overload = []
    seen = set()
    for a in by_kind.get("evaluacion_sobrecargada", []):
        for c in (a.get("evidence") or {}).get("casos") or []:
            key = (c.get("fecha"), c.get("grupo"))
            if key in seen:
                continue
            seen.add(key)
            overload.append(c)
    overload.sort(key=lambda c: len(c.get("actividades") or []), reverse=True)

    # Pending detail from the alert (top activities).
    pending_activities = []
    for a in by_kind.get("registros_pendientes", []):
        pending_activities.extend((a.get("evidence") or {}).get("actividades") or [])
    pending_activities = pending_activities[:5]

    period_name = (period.get("period") or {}).get("nombre") or "periodo vigente"
    at_risk_count = int(
        (period.get("at_risk") or {}).get("count") or len(at_risk_students)
    )
    proposal = []
    if at_risk_students:
        first = at_risk_students[0]
        proposal.append(
            f"preparar un plan de mejoramiento para {first.get('nombre')}"
        )
    if pending.get("count"):
        proposal.append(
            f"revisar los {pending.get('count')} registros pendientes antes del corte"
        )
    if overload:
        proposal.append("revisar las fechas con varias evaluaciones")
    if low.get("notas_bajas"):
        proposal.append(
            f"revisar las {low.get('notas_bajas')} notas individuales bajas"
        )

    options: List[str] = []
    if at_risk_students:
        first_name = at_risk_students[0].get("nombre") or "el estudiante"
        options.append(f"Ver detalle de {first_name.split()[0]}")
        options.append(
            f"Preparar plan de mejoramiento para {first_name}"
        )
    options.append("Preparar material de apoyo para bajo rendimiento")
    if pending.get("count"):
        options.append("Revisar planilla")
    if overload:
        options.append("Ver agenda de evaluaciones")
    options = options[:5]

    lines: List[str] = ["Aquí tienes un resumen de la situación actual en tu grupo:", ""]

    lines.append("**Estudiantes en riesgo**")
    if at_risk_students:
        lines.append(
            f"- {at_risk_count} estudiante(s) con promedio bajo el umbral de 3.0:"
        )
        for st in at_risk_students[:8]:
            lines.append(
                f"  - Nombre: {st.get('nombre')} ({st.get('grupo')}) — "
                f"promedio {st.get('promedio')}"
            )
    elif available:
        lines.append("- Ninguno con promedio general menor a 3.0.")
    else:
        lines.append("- Sin resultados válidos para evaluar el umbral (no evaluable).")
    subject_below = period.get("students_with_subject_below") or {}
    if subject_below.get("count"):
        lines.append(
            f"- Estudiantes con al menos una materia < 3.0: "
            f"{subject_below.get('count')}."
        )
    lines.append("")

    lines.append("**Notas individuales bajas**")
    if low.get("notas_bajas"):
        lines.append(
            f"- {low.get('notas_bajas')} nota(s) individual(es) por debajo de 3.0, "
            f"afectando a {low.get('estudiantes_con_nota_baja')} estudiante(s)."
        )
    else:
        lines.append("- No se encontraron notas individuales bajo 3.0.")
    lines.append("")

    la = period.get("alertas_notas") or {}
    faltan = la.get("faltan_notas") or {}
    bajo = la.get("bajo_rendimiento") or {}
    debiles = la.get("actividades_debiles") or {}
    baja = la.get("rendimiento_bajo") or {}
    reprobados = la.get("actividades_con_reprobados") or []
    lines.append("**Alertas de notas**")
    lines.append(
        f"- Les faltan notas: {faltan.get('estudiantes', 0)} estudiantes "
        f"({faltan.get('registros', 0)} registros)."
    )
    lines.append(
        f"- Bajo rendimiento (promedio < 3.0): {bajo.get('estudiantes', 0)} estudiantes."
    )
    lines.append(f"- Actividades con nota débil: {debiles.get('count', 0)}.")
    lines.append(
        f"- Rendimiento a la baja: {baja.get('estudiantes', 0)} estudiantes."
    )
    if reprobados:
        top = "; ".join(
            f"{r.get('actividad')} ({r.get('reprobados')})"
            for r in reprobados[:5]
        )
        lines.append(
            f"- Actividades con reprobados (nota < 3.0): "
            f"{la.get('total_actividades_con_reprobados', len(reprobados))} → {top}."
        )
    else:
        lines.append("- Actividades con reprobados (nota < 3.0): ninguna.")
    if la.get("cta"):
        lines.append(f"- {la.get('cta')}")
    lines.append("")

    per_subject = la.get("por_materia") or []
    if per_subject:
        lines.append(f"**Alertas por materia ({period_name})**")
        for m in per_subject:
            reps = m.get("actividades_con_reprobados") or []
            rep_txt = "; ".join(
                f"{r.get('actividad')} ({r.get('reprobados')})"
                for r in reps[:3]
            ) or "ninguna"
            faltan = (m.get("faltan_notas") or {}).get("estudiantes", 0)
            lines.append(
                f"- **{m.get('asignatura')}**: faltan notas {faltan} · "
                f"bajo rendimiento {m.get('bajo_rendimiento', 0)} · "
                f"notas débiles {m.get('actividades_debiles', 0)} · "
                f"a la baja {m.get('rendimiento_bajo', 0)} · "
                f"reprobados: {rep_txt}"
            )
        lines.append("")

    lines.append("**Días con muchas actividades**")
    if overload:
        for c in overload[:6]:
            lines.append(
                f"- {c.get('fecha')}: {len(c.get('actividades') or [])} actividades "
                f"en {c.get('grupo')}"
            )
    else:
        lines.append("- No se detectó sobrecarga de evaluaciones en el periodo.")
    lines.append("")

    lines.append(f"**Análisis del último periodo vigente ({period_name})**")
    if available:
        lines.append(f"- Promedio general: {period.get('average')}")
        lines.append("- Distribución de notas:")
        lines.append(f"  - Bajo (< 3.0): {distribution.get('bajo', 0)} registros")
        lines.append(
            f"  - Satisfactorio (3.0 - 4.0): {distribution.get('satisfactorio', 0)} registros"
        )
        lines.append(f"  - Alto (> 4.0): {distribution.get('alto', 0)} registros")
        lines.append(
            f"- Estudiantes en riesgo: {at_risk_count}"
            + (
                f" ({at_risk_students[0].get('nombre')})"
                if at_risk_students
                else ""
            )
        )
        lines.append(
            f"- Registros pendientes: {pending.get('count', 0)} en total, "
            f"correspondientes a {pending.get('activities', 0)} actividades."
        )
    else:
        lines.append(f"- {period.get('reason') or 'Sin resultados válidos en el periodo.'}")
    lines.append("")

    lines.append(f"**Resumen por materia ({period_name})**")
    subject_rows = period.get("subjects") or []
    if subject_rows:
        for st in subject_rows[:12]:
            lines.append(
                f"- **{st.get('asignatura')}**: promedio {st.get('promedio')} · "
                f"{st.get('estudiantes')} estudiantes · {st.get('notas_validas')} notas · "
                f"{st.get('notas_bajas')} bajas"
            )
    else:
        lines.append("- Sin resultados por materia en el periodo.")
    lines.append("")

    lines.append("**Contexto institucional**")
    inst = context.get("institucion") or {}
    docs = inst.get("documentos") or {}
    if docs:
        loaded = "; ".join(
            f"{t}: {', '.join(d.get('name', '') + ' v' + str(d.get('version')) for d in items)}"
            for t, items in docs.items()
        )
        lines.append(f"- Documentos cargados: {loaded}.")
    else:
        lines.append("- Documentos cargados: ninguno.")
    missing = inst.get("faltantes") or []
    if missing:
        lines.append(f"- Faltantes: {', '.join(m.upper() for m in missing)}.")
    rules = context.get("reglas_sie") or []
    lines.append(f"- Reglas SIE configuradas: {len(rules)}.")
    cov = context.get("cobertura") or {}
    if cov.get("available"):
        ind = cov.get("indicadores") or {}
        ad = ind.get("avance_documentado") or {}
        ce = ind.get("cobertura_evaluada") or {}
        lines.append(
            f"- Cobertura curricular: avance documentado {ad.get('value')}, "
            f"cobertura evaluada {ce.get('value')}."
        )
    else:
        reason = (cov.get("reason") or "no evaluable").rstrip(".")
        lines.append(f"- Cobertura curricular: {reason}.")
    st = context.get("estrategias") or {}
    if st.get("total"):
        lines.append(
            f"- Estrategias de evaluación: {st.get('total')} actividades; "
            f"predominante {st.get('predominante')}."
        )
    lines.append("")

    lines.append("**Alertas importantes**")
    if alerts:
        for a in alerts[:8]:
            lines.append(f"- {a.get('title')}" + (
                f": {_alert_detail(a)}" if _alert_detail(a) else ""
            ))
    else:
        lines.append("- Sin alertas activas para el periodo.")
    lines.append("")

    if proposal:
        lines.append("**Te propongo** " + "; ".join(proposal) + ".")
        lines.append("")
    help_result = build_institutional_help(
        db, iddocente=iddocente, institution_id=institution_id,
        period_id=(context.get("periodo") or {}).get("id") or period_id,
    )
    weak_activities = (period.get("alertas_notas") or {}).get(
        "actividades_con_reprobados"
    ) or []
    activity_cards = [
        {
            "idactividad": act.get("idactividad"),
            "actividad": act.get("actividad"),
            "asignatura": act.get("asignatura"),
            "grupo": act.get("grupo"),
            "reprobados": act.get("reprobados", 0),
            "steps": [
                "Activación: recuperar saberes previos.",
                "Modelado: resolver un caso paso a paso.",
                "Práctica guiada: ejercicios graduados.",
                "Verificación: problema aplicado y retroalimentación.",
            ],
            "evidence": "Procedimiento y explicación del estudiante.",
        }
        for act in _unique_activities(weak_activities)[:4]
    ]
    from urllib.parse import quote

    actions = []
    if at_risk_students:
        name = at_risk_students[0].get("nombre")
        actions.append((
            f"Preparar plan de mejoramiento para {name}",
            f"Prepara un plan de mejoramiento para {name} analizando en qué materias le va mal",
        ))
    actions.append((
        "Preparar material para todas las actividades con bajo rendimiento",
        "Prepara material de apoyo para las actividades con estudiantes de bajo rendimiento",
    ))
    for item in help_result.get("items") or []:
        for action in item.get("actions") or []:
            label = action.get("label") or "Acción"
            prompt = action.get("prompt") or label
            actions.append((f"{item.get('title')}: {label}", prompt))
    for card in activity_cards:
        label = (
            f"Preparar material para «{card.get('actividad')}» — "
            f"{card.get('asignatura')}"
        )
        prompt = (
            f'Prepara material de apoyo para la actividad '
            f'"{card.get("actividad")}" de {card.get("asignatura")}'
        )
        actions.append((label, prompt))
    actions.append((
        "Ayuda con malla, SIE, PEI y planeación",
        "Ayuda con malla, SIE, PEI y planeación",
    ))

    seen = set()
    unique_actions = []
    for label, prompt in actions:
        key = (label, prompt)
        if key in seen:
            continue
        seen.add(key)
        unique_actions.append((label, prompt))

    lines.append("**Acciones**")
    for label, prompt in unique_actions:
        lines.append(f"- [{label}](#prompt={quote(prompt, safe='')})")
    lines.append("")
    lines.append("**Opciones**")
    for opt in options:
        lines.append(f"- {opt}")

    message = "\n".join(lines)
    top = alerts[0] if alerts else None
    return {
        "message": message,
        "sections": {
            "estudiantes_en_riesgo": at_risk_students,
            "notas_bajas": low,
            "dias_sobrecarga": overload,
            "periodo_vigente": period,
            "materias": period.get("subjects", []),
            "alertas_notas": period.get("alertas_notas"),
            "alertas": alerts,
            "propuesta": proposal,
            "contexto_institucional": context.get("institucion"),
            "cobertura": context.get("cobertura"),
            "estrategias": context.get("estrategias"),
            "help_items": help_result.get("items") or [],
            "activity_cards": activity_cards,
        },
        "activity_cards": activity_cards,
        "options": options,
        "recommendation": top,
        "active_alerts": context.get("alertas", {}).get("activas", 0),
        "limits": context.get("institucion", {}).get("limites", []),
        "period": context.get("periodo"),
        "timestamp": datetime.utcnow().isoformat(),
    }


async def start_session(
    *,
    client: Any,
    db_url: str,
    iddocente: int,
    institution_id: str,
    period_id: Optional[int] = None,
    role: str = "docente",
) -> Dict[str, Any]:
    """Proactive opening: deterministic, comprehensive and evidence-based."""
    with session(db_url) as db:
        return build_opening_brief(
            db, iddocente=iddocente, institution_id=institution_id,
            period_id=period_id,
        )


def _fallback_opening(context: Dict[str, Any], top: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if top:
        return {
            "message": (
                f"He notado que {top['reason']} Te propongo atender primero "
                f"\u00ab{top['title']}\u00bb. \u00bfQuieres que empecemos por ahí?"
            ),
            "options": top.get("options") or ["Sí, empecemos", "Ver otras alertas", "Más tarde"],
        }
    return {
        "message": (
            "No veo pendientes que exijan acción inmediata con los datos actuales. "
            "Puedo revisar tu malla, tus resultados o preparar una actividad. "
            "¿Qué prefieres revisar?"
        ),
        "options": ["Revisar malla", "Analizar resultados", "Preparar actividad"],
    }
