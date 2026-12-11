"""Preparación de clase con datos reales del docente + generación IA.

Usa asignaturas/grupos del docente, logros, evidencias de grado-asignatura,
actividades recientes y notas bajas. Si falta API o falla el modelo, cae a
una secuencia estructurada alimentada por esos datos (no plantilla vacía).
"""
from __future__ import annotations

import json
import logging
import os
import re
from typing import Any, Dict, List, Optional

from sqlalchemy import text
from sqlalchemy.orm import Session

from app.copilot import repo as copilot_repo
from app.teacher_agent import context as ta_ctx
from app.teacher_agent.service import resolve_sie_policy

logger = logging.getLogger(__name__)

_OPENAI_CLIENTS: Dict[str, Any] = {}


def _openai_client(api_key: str):
    client = _OPENAI_CLIENTS.get(api_key)
    if client is None:
        from openai import OpenAI

        client = OpenAI(api_key=api_key)
        _OPENAI_CLIENTS[api_key] = client
    return client

PURPOSE_LABELS = {
    "comprender": "Comprender y explicar el tema con palabras propias",
    "resolver": "Resolver problemas del tema con procedimiento justificado",
    "aplicar": "Aplicar el tema en una situación real del contexto escolar",
}
PRACTICE_LABELS = {
    "practica_guiada": "Más práctica guiada con acompañamiento",
    "ejemplos": "Más ejemplos resueltos antes de la práctica independiente",
    "aplicacion": "Más aplicación a situaciones nuevas",
}
SUPPORT_LABELS = {
    "visual": "Apoyos visuales (esquemas, imágenes, organizadores)",
    "lectura": "Lectura accesible y consignas simplificadas",
    "reto": "Reto adicional para quienes avancen más rápido",
}
INSTRUMENT_LABELS = {
    "rubrica": "Rúbrica",
    "lista": "Lista de cotejo",
}


def _tokens(value: Any) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]{2,}", ta_ctx.fold(value))}


def _match_score(haystack: str, needle: str) -> int:
    h, n = ta_ctx.fold(haystack), ta_ctx.fold(needle)
    if not n or not h:
        return 0
    if n == h:
        return 100
    if n in h or h in n:
        return 80
    overlap = _tokens(h) & _tokens(n)
    if not overlap:
        return 0
    return 40 + min(40, 10 * len(overlap))


def _pick_subjects(
    subjects: List[Dict[str, Any]], *, area: str, curso: str
) -> List[Dict[str, Any]]:
    scored: List[tuple[int, Dict[str, Any]]] = []
    for subject in subjects:
        area_score = _match_score(subject.get("asignatura") or "", area)
        curso_blob = f"{subject.get('grado') or ''} {subject.get('grupo') or ''}"
        curso_score = max(
            _match_score(curso_blob, curso),
            _match_score(subject.get("grado") or "", curso),
            _match_score(subject.get("grupo") or "", curso),
        )
        score = area_score * 2 + curso_score
        if area and area_score == 0 and curso_score == 0:
            continue
        if score > 0:
            scored.append((score, subject))
    scored.sort(key=lambda item: (-item[0], str(item[1].get("asignatura") or "")))
    if scored:
        best = scored[0][0]
        return [row for score, row in scored if score >= max(40, best - 20)][:6]
    # Sin match fuerte: devolver asignaturas del área si existe; si no, las primeras.
    if area:
        by_area = [
            s for s in subjects
            if _match_score(s.get("asignatura") or "", area) >= 40
        ]
        if by_area:
            return by_area[:6]
    return subjects[:4]


def _fetch_logros(
    db: Session, ga_ids: List[int], period_id: Optional[int], limit: int = 8
) -> List[Dict[str, Any]]:
    if not ga_ids:
        return []

    def _query(restrict_period: bool) -> List[Dict[str, Any]]:
        sql = """
            SELECT l.id, l.titulo, l.nombre, l.orden, l.idperiodo, l.idgradoasignatura
            FROM acad_logros l
            WHERE l.idgradoasignatura = ANY(:ga_ids)
              AND COALESCE(l.estado, 'on') = 'on'
        """
        params: Dict[str, Any] = {"ga_ids": ga_ids, "limit": limit}
        if restrict_period and period_id is not None:
            sql += " AND (l.idperiodo = :period_id OR l.idperiodo IS NULL)"
            params["period_id"] = period_id
        sql += " ORDER BY l.orden NULLS LAST, l.id DESC LIMIT :limit"
        with db.begin_nested():
            rows = db.execute(text(sql), params).mappings().all()
        return [dict(r) for r in rows]

    try:
        rows = _query(True)
        if rows or period_id is None:
            return rows
        # Período vigente sin logros: usar los de la asignación en cualquier período.
        return _query(False)
    except Exception:
        logger.exception("No se pudieron leer logros")
        return []


def _fetch_evidencias(
    db: Session, ga_ids: List[int], period_id: Optional[int], limit: int = 8
) -> List[Dict[str, Any]]:
    if not ga_ids:
        return []

    def _query(restrict_period: bool) -> List[Dict[str, Any]]:
        sql = """
            SELECT e.id, e.nombre, e.descripcion, e.orden, e.idperiodo, e.idgradoasignatura
            FROM acad_evidencias_gradosasignaturas e
            WHERE e.idgradoasignatura = ANY(:ga_ids)
        """
        params: Dict[str, Any] = {"ga_ids": ga_ids, "limit": limit}
        if restrict_period and period_id is not None:
            sql += " AND (e.idperiodo = :period_id OR e.idperiodo IS NULL)"
            params["period_id"] = period_id
        sql += " ORDER BY e.orden NULLS LAST, e.id DESC LIMIT :limit"
        with db.begin_nested():
            rows = db.execute(text(sql), params).mappings().all()
        return [dict(r) for r in rows]

    try:
        rows = _query(True)
        if rows or period_id is None:
            return rows
        return _query(False)
    except Exception:
        logger.exception("No se pudieron leer evidencias de grado-asignatura")
        return []


def _performance_snapshot(
    db: Session,
    *,
    iddocente: int,
    period_id: Optional[int],
    asignatura: str,
    ga_ids: List[int],
    threshold: float = 3.0,
) -> Dict[str, Any]:
    notes = copilot_repo.notes_for_teacher(db, iddocente, period_id=period_id)
    if not notes and period_id is not None:
        notes = copilot_repo.notes_for_teacher(db, iddocente, period_id=None)

    def _filter(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        out = []
        for note in rows:
            if asignatura and _match_score(note.get("asignatura") or "", asignatura) < 40:
                continue
            out.append(note)
        return out

    filtered = _filter(notes)
    if not filtered and notes and asignatura:
        filtered = notes
    values = [float(n["nota"]) for n in filtered if n.get("nota") is not None]
    low = [n for n in filtered if n.get("nota") is not None and float(n["nota"]) < threshold]
    activities = {}
    for note in filtered:
        act = str(note.get("actividad") or "").strip()
        if not act:
            continue
        bucket = activities.setdefault(act, {"count": 0, "low": 0, "sum": 0.0})
        bucket["count"] += 1
        bucket["sum"] += float(note["nota"])
        if float(note["nota"]) < threshold:
            bucket["low"] += 1
    top_activities = sorted(
        (
            {
                "actividad": name,
                "promedio": round(data["sum"] / data["count"], 2) if data["count"] else None,
                "notas": data["count"],
                "bajas": data["low"],
            }
            for name, data in activities.items()
        ),
        key=lambda row: (-row["bajas"], row["promedio"] or 0),
    )[:5]
    return {
        "notas_validas": len(values),
        "promedio": round(sum(values) / len(values), 2) if values else None,
        "notas_bajas": len(low),
        "estudiantes_con_nota_baja": len({
            n.get("idestumatricula") for n in low if n.get("idestumatricula") is not None
        }),
        "actividades_recientes": top_activities,
    }


def build_class_evidence_pack(
    db: Session,
    *,
    iddocente: int,
    institution_id: str,
    context: Dict[str, Any],
    answers: Dict[str, Any],
) -> Dict[str, Any]:
    subjects = copilot_repo.teacher_subjects(db, iddocente)
    area = str(context.get("area") or context.get("asignatura") or "").strip()
    curso = str(context.get("curso") or context.get("grado") or "").strip()
    tema = str(context.get("tema") or "").strip()
    period_id = context.get("period_id") or answers.get("period_id")
    try:
        period_id = int(period_id) if period_id is not None else None
    except (TypeError, ValueError):
        period_id = None

    ga_hint = context.get("id_grado_asignatura") or answers.get("id_grado_asignatura")
    try:
        ga_hint = int(ga_hint) if ga_hint is not None else None
    except (TypeError, ValueError):
        ga_hint = None

    if ga_hint is not None:
        matched = [
            s for s in subjects
            if int(s.get("id_grado_asignatura") or 0) == ga_hint
        ] or _pick_subjects(subjects, area=area, curso=curso)
    else:
        matched = _pick_subjects(subjects, area=area, curso=curso)
    ga_ids = [int(s["id_grado_asignatura"]) for s in matched if s.get("id_grado_asignatura")]
    primary = matched[0] if matched else {}
    resolved_area = primary.get("asignatura") or area or "área por definir"
    resolved_curso = (
        f"{primary.get('grado') or ''} {primary.get('grupo') or ''}".strip()
        or curso
        or "grupo por definir"
    )

    logros = _fetch_logros(db, ga_ids, period_id)
    evidencias = _fetch_evidencias(db, ga_ids, period_id)
    recent_acts = [
        {
            "idactividad": a.get("idactividad"),
            "descripcion": a.get("descripcion"),
            "asignatura": a.get("asignatura"),
            "grado": a.get("grado"),
            "grupo": a.get("grupo"),
            "fechafin": str(a.get("fechafin_actividad") or ""),
        }
        for a in copilot_repo.teacher_activities(db, iddocente, period_id=period_id)
        if not resolved_area
        or _match_score(a.get("asignatura") or "", resolved_area) >= 40
    ][-8:]

    performance = _performance_snapshot(
        db,
        iddocente=iddocente,
        period_id=period_id,
        asignatura=resolved_area,
        ga_ids=ga_ids,
        threshold=float(resolve_sie_policy(db, institution_id)["threshold"]),
    )

    cov = None
    try:
        from app.copilot.curriculum import coverage

        cov = coverage(
            db, iddocente=iddocente, institution_id=institution_id, period_id=period_id
        )
    except Exception:
        logger.exception("Cobertura curricular no disponible")

    topic_hits = []
    if cov and cov.get("available"):
        for topic in cov.get("topics") or []:
            score = max(
                _match_score(topic.get("tema") or "", tema),
                _match_score(topic.get("competencia") or "", tema),
            )
            if score >= 40:
                topic_hits.append({**topic, "_score": score})
        topic_hits.sort(key=lambda row: -row["_score"])
        topic_hits = topic_hits[:5]

    sources = []
    if matched:
        sources.append({
            "type": "asignacion",
            "name": f"{resolved_area} · {resolved_curso}",
            "detail": f"{len(matched)} carga(s) del docente",
        })
    if logros:
        sources.append({
            "type": "logros",
            "name": "Logros del grado-asignatura",
            "detail": f"{len(logros)} logro(s)",
        })
    if evidencias:
        sources.append({
            "type": "evidencias",
            "name": "Evidencias de aprendizaje",
            "detail": f"{len(evidencias)} evidencia(s)",
        })
    if performance.get("notas_validas"):
        sources.append({
            "type": "desempeno",
            "name": "Notas del período",
            "detail": (
                f"promedio {performance.get('promedio')} · "
                f"{performance.get('estudiantes_con_nota_baja')} con nota < 3"
            ),
        })
    if cov and cov.get("available"):
        sources.append({
            "type": "malla",
            "name": cov.get("malla"),
            "version": cov.get("malla_version"),
            "detail": cov.get("source"),
        })

    limits = []
    if not matched:
        limits.append("No encontré una carga exacta para ese curso/área; usé lo disponible del docente.")
    if not logros:
        limits.append("Sin logros cargados para esa asignación en el período.")
    if not evidencias:
        limits.append("Sin evidencias de grado-asignatura para contrastar.")
    if not (cov and cov.get("available")):
        limits.append("Sin malla institucional activa en copilot; pendiente de contrastar.")
    if not performance.get("notas_validas"):
        limits.append("Sin notas válidas del grupo para diagnosticar dificultades.")

    return {
        "resolved": {
            "curso": resolved_curso,
            "area": resolved_area,
            "tema": tema or "la próxima clase",
            "duracion_min": int(context.get("duracion_min") or 90),
            "period_id": period_id,
            "id_grado_asignatura": primary.get("id_grado_asignatura"),
            "matched_loads": [
                {
                    "id_grado_asignatura": s.get("id_grado_asignatura"),
                    "asignatura": s.get("asignatura"),
                    "grado": s.get("grado"),
                    "grupo": s.get("grupo"),
                }
                for s in matched
            ],
        },
        "preferences": {
            "proposito": PURPOSE_LABELS.get(
                str(answers.get("proposito") or ""), str(answers.get("proposito") or "")
            ),
            "secuencia": PRACTICE_LABELS.get(
                str(answers.get("secuencia") or ""), str(answers.get("secuencia") or "")
            ),
            "apoyos": SUPPORT_LABELS.get(
                str(answers.get("apoyos") or ""), str(answers.get("apoyos") or "")
            ),
            "evaluacion": INSTRUMENT_LABELS.get(
                str(answers.get("evaluacion") or ""), str(answers.get("evaluacion") or "")
            ),
        },
        "logros": [
            {
                "titulo": row.get("titulo"),
                "texto": row.get("nombre"),
            }
            for row in logros
        ],
        "evidencias": [
            {
                "nombre": row.get("nombre"),
                "descripcion": row.get("descripcion"),
            }
            for row in evidencias
        ],
        "actividades_recientes": recent_acts,
        "desempeno": performance,
        "malla_temas": [
            {
                "tema": t.get("tema"),
                "competencia": t.get("competencia"),
                "evaluado": t.get("evaluado"),
                "trabajado_confirmado": t.get("trabajado_confirmado"),
            }
            for t in topic_hits
        ],
        "sources": sources,
        "limits": limits,
    }


def data_summary(sources: Any) -> Dict[str, Any]:
    """Qué datos académicos respaldan el borrador (logros, evidencias o NOTAS).

    Las notas del período son datos reales: el pie ya no debe decir que no hay
    datos cuando solo faltan logros/evidencias.
    """
    kinds = sorted({
        str(s.get("type")) for s in (sources or [])
        if isinstance(s, dict) and s.get("type") in {"logros", "evidencias", "desempeno"}
    })
    has = bool(kinds)
    return {
        "has_academic_data": has,
        "kinds": kinds,
        "note": (
            "Se usaron datos académicos de tu institución (" + ", ".join(kinds) + "). "
            "Las limitaciones indicadas pueden afectar la completitud; revisa y adapta."
            if has else
            "No encontré logros, evidencias ni notas para esta clase. Revisa y adapta."
        ),
    }


def _allocate_minutes(total: int) -> Dict[str, int]:
    total = max(30, min(240, int(total or 90)))
    parts = {
        "Inicio": 0.12,
        "Exploración": 0.22,
        "Práctica guiada": 0.30,
        "Aplicación": 0.24,
        "Cierre": 0.12,
    }
    minutes = {k: max(5, int(total * ratio)) for k, ratio in parts.items()}
    drift = total - sum(minutes.values())
    minutes["Práctica guiada"] = max(5, minutes["Práctica guiada"] + drift)
    return minutes


def _fallback_sequence(pack: Dict[str, Any]) -> Dict[str, Any]:
    resolved = pack["resolved"]
    prefs = pack["preferences"]
    tema = resolved["tema"]
    area = resolved["area"]
    curso = resolved["curso"]
    minutes = _allocate_minutes(resolved["duracion_min"])
    logro = (pack.get("logros") or [{}])[0]
    evidencia = (pack.get("evidencias") or [{}])[0]
    weak = pack.get("desempeno") or {}
    weak_note = ""
    if weak.get("estudiantes_con_nota_baja"):
        weak_note = (
            f" Hay {weak['estudiantes_con_nota_baja']} estudiante(s) con notas bajo 3; "
            "prioriza andamiaje y verificación en la práctica guiada."
        )
    purpose = prefs.get("proposito") or f"Comprender y aplicar {tema}"
    instrument = prefs.get("evaluacion") or "Rúbrica"
    support = prefs.get("apoyos") or "Apoyo visual"
    logro_text = (logro.get("texto") or logro.get("titulo") or "").strip()
    evidencia_text = (evidencia.get("descripcion") or evidencia.get("nombre") or "").strip()

    sequence = [
        {
            "momento": "Inicio",
            "minutos": minutes["Inicio"],
            "decir": (
                f"«Buenos días. Hoy vamos a trabajar {tema}. "
                f"Antes de empezar, digan con sus palabras qué creen que es {tema} "
                f"y en qué situación de la vida real lo han visto.»"
            ),
            "hacer": [
                "Escribe el tema en el tablero.",
                "Escucha 3 respuestas y anota palabras clave.",
                "Corrige solo si hay un error conceptual grave.",
            ],
            "problemas": [],
            "respuestas_esperadas": [
                f"Ideas previas del grupo sobre {tema} (completas o parciales).",
            ],
            "errores_comunes": [
                "Confundir el tema con otro contenido cercano del área.",
            ],
            "descripcion": (
                f"Activar saberes previos de {tema} en {curso} ({area}).{weak_note}"
            ),
        },
        {
            "momento": "Exploración",
            "minutos": minutes["Exploración"],
            "decir": (
                f"«Miren este ejemplo. Voy a resolverlo en voz alta y ustedes "
                f"copian el procedimiento. Al final me dicen qué paso fue clave.»"
            ),
            "hacer": [
                "Resuelve un ejemplo completo en el tablero, paso a paso.",
                "Señala el criterio o logro que se está trabajando.",
                "Pide a 2 estudiantes que reformulen el procedimiento.",
            ],
            "problemas": [
                {
                    "enunciado": (
                        f"Ejemplo resuelto de {tema} adaptado a {curso}. "
                        "Incluye datos concretos y pregunta clara."
                    ),
                    "procedimiento": [
                        "Identificar datos.",
                        "Aplicar el procedimiento del tema.",
                        "Verificar la respuesta.",
                    ],
                    "respuesta": "Completar con el valor/resultado del ejemplo.",
                }
            ],
            "respuestas_esperadas": [
                "El estudiante nombra el paso clave del procedimiento.",
            ],
            "errores_comunes": [
                "Saltar la verificación final.",
            ],
            "descripcion": (
                f"Presentar {tema} con un ejemplo resuelto"
                + (f" ligado al logro: {logro_text[:160]}" if logro_text else "")
                + "."
            ),
        },
        {
            "momento": "Práctica guiada",
            "minutos": minutes["Práctica guiada"],
            "decir": (
                f"«Ahora resolvemos juntos. Yo pongo el problema, ustedes proponen "
                f"el siguiente paso. Si se traban, usamos {support.lower()}.»"
            ),
            "hacer": [
                "Proyecta o escribe 2 problemas graduados.",
                "Resuelve el primero con el grupo; el segundo lo intentan en parejas.",
                "Circula y corrige errores en el momento.",
            ],
            "problemas": [
                {
                    "enunciado": f"Problema 1 (guiado) de {tema} con datos numéricos concretos.",
                    "procedimiento": ["Paso 1", "Paso 2", "Paso 3"],
                    "respuesta": "Resultado esperado del problema 1.",
                },
                {
                    "enunciado": f"Problema 2 (parejas) de {tema}, un poco más exigente.",
                    "procedimiento": ["Paso 1", "Paso 2", "Paso 3"],
                    "respuesta": "Resultado esperado del problema 2.",
                },
            ],
            "respuestas_esperadas": [
                "Procedimiento completo y respuesta correcta en ambos problemas.",
            ],
            "errores_comunes": [
                "Copiar el resultado sin justificar.",
            ],
            "descripcion": (
                f"{prefs.get('secuencia') or 'Práctica guiada'} con problemas concretos de {tema}."
            ),
        },
        {
            "momento": "Aplicación",
            "minutos": minutes["Aplicación"],
            "decir": (
                f"«Este problema lo resuelven ustedes. Al terminar, explican en una "
                f"frase por qué su procedimiento funciona.»"
            ),
            "hacer": [
                "Entrega o escribe la situación aplicada.",
                "Cronometra el trabajo individual o en duplas.",
                "Elige 2 productos para socializar.",
            ],
            "problemas": [
                {
                    "enunciado": (
                        f"Situación aplicada de {tema}"
                        + (
                            f" orientada a la evidencia «{evidencia_text[:100]}»"
                            if evidencia_text
                            else " del contexto escolar"
                        )
                        + "."
                    ),
                    "procedimiento": ["Analizar", "Aplicar", "Justificar"],
                    "respuesta": "Resultado + justificación breve.",
                }
            ],
            "respuestas_esperadas": [
                "Respuesta correcta con justificación oral o escrita.",
            ],
            "errores_comunes": [
                "Dar solo el número sin explicación.",
            ],
            "descripcion": f"Situación aplicada de {tema} con justificación.",
        },
        {
            "momento": "Cierre",
            "minutos": minutes["Cierre"],
            "decir": (
                f"«Cierren el cuaderno un momento. ¿Qué aprendimos hoy de {tema}? "
                f"Una idea y un error que ya no vamos a repetir.»"
            ),
            "hacer": [
                "Recoge 3 aportes.",
                "Resume el propósito en una frase.",
                "Indica la tarea o evidencia a registrar.",
            ],
            "problemas": [],
            "respuestas_esperadas": [
                f"Reformulación del aprendizaje: {purpose}.",
            ],
            "errores_comunes": [],
            "descripcion": f"Cierre y registro del avance hacia: {purpose}.",
        },
    ]

    criteria = [
        f"Explica con sus palabras {tema}.",
        f"Resuelve una situación aplicada de {tema}.",
        "Justifica el procedimiento usado.",
    ]
    if logro_text:
        criteria.insert(0, f"Avanza hacia el logro: {logro_text[:160]}")

    return {
        "title": f"Secuencia didáctica: {tema}",
        "purpose": f"Que el estudiante logre {purpose} en {tema} ({area}, {curso}).",
        "success_criteria": criteria[:4],
        "sequence": sequence,
        "supports": support,
        "practice": prefs.get("secuencia") or "práctica guiada",
        "evaluation": {
            "instrument": instrument,
            "criteria": [
                {
                    "criterio": f"Comprensión de {tema}",
                    "niveles": ["Bajo", "Básico", "Alto", "Superior"],
                },
                {
                    "criterio": "Aplicación y justificación",
                    "niveles": ["Bajo", "Básico", "Alto", "Superior"],
                },
            ],
        },
        "teacher_notes": [
            "Respuestas esperadas y observaciones sensibles solo para el docente.",
            (
                f"Datos usados: {len(pack.get('logros') or [])} logro(s), "
                f"{len(pack.get('evidencias') or [])} evidencia(s), "
                f"{(pack.get('desempeno') or {}).get('notas_validas', 0)} nota(s)."
            ),
            *(pack.get("limits") or [])[:2],
        ],
        "student_version": {
            "title": f"Guía de aprendizaje: {tema}",
            "purpose": f"Practicar y explicar {tema}.",
            "instructions": (
                "Copia el ejemplo, resuelve los ejercicios con el procedimiento "
                "completo y escribe una frase justificando tu respuesta."
            ),
            "activities": [
                item.get("enunciado")
                for step in sequence
                for item in (step.get("problemas") or [])
                if item.get("enunciado")
            ][:4]
            or [
                f"Ejemplo guiado de {tema}",
                f"Problema guiado de {tema}",
                f"Situación aplicada de {tema}",
            ],
        },
        "generation": {"mode": "fallback_datos", "model": None},
    }


def _normalize_sequence_steps(steps: Any, fallback: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    if not isinstance(steps, list) or not steps:
        return fallback
    out: List[Dict[str, Any]] = []
    for index, step in enumerate(steps):
        if not isinstance(step, dict):
            continue
        base = fallback[index] if index < len(fallback) else {}
        problemas = step.get("problemas") or step.get("problems") or base.get("problemas") or []
        if isinstance(problemas, str):
            problemas = [{"enunciado": problemas, "procedimiento": [], "respuesta": ""}]
        clean_problems = []
        for problem in problemas:
            if isinstance(problem, str):
                clean_problems.append(
                    {"enunciado": problem, "procedimiento": [], "respuesta": ""}
                )
                continue
            if not isinstance(problem, dict):
                continue
            clean_problems.append(
                {
                    "enunciado": problem.get("enunciado") or problem.get("prompt") or "",
                    "procedimiento": problem.get("procedimiento")
                    or problem.get("pasos")
                    or [],
                    "respuesta": problem.get("respuesta")
                    or problem.get("respuesta_esperada")
                    or "",
                }
            )
        decir = step.get("decir") or step.get("script") or base.get("decir") or ""
        hacer = step.get("hacer") or step.get("acciones") or base.get("hacer") or []
        if isinstance(hacer, str):
            hacer = [hacer]
        descripcion = step.get("descripcion") or ""
        if not descripcion:
            bits = []
            if decir:
                bits.append(str(decir))
            if clean_problems:
                bits.append(
                    "Problemas: "
                    + "; ".join(
                        p.get("enunciado") for p in clean_problems if p.get("enunciado")
                    )
                )
            descripcion = " ".join(bits) or base.get("descripcion") or ""
        out.append(
            {
                "momento": step.get("momento") or base.get("momento") or f"Momento {index + 1}",
                "minutos": int(step.get("minutos") or base.get("minutos") or 10),
                "decir": decir,
                "hacer": list(hacer),
                "problemas": clean_problems,
                "respuestas_esperadas": step.get("respuestas_esperadas")
                or base.get("respuestas_esperadas")
                or [],
                "errores_comunes": step.get("errores_comunes")
                or base.get("errores_comunes")
                or [],
                "materiales": step.get("materiales") or base.get("materiales") or [],
                "descripcion": descripcion,
            }
        )
    return out or fallback


def _openai_sequence(pack: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    api_key = os.environ.get("API_KEY") or os.environ.get("OPENAI_API_KEY") or ""
    if not api_key:
        return None

    resolved = pack["resolved"]
    prefs = pack["preferences"]
    payload = {
        "clase": resolved,
        "preferencias_docente": prefs,
        "logros": pack.get("logros") or [],
        "evidencias": pack.get("evidencias") or [],
        "desempeno": pack.get("desempeno") or {},
        "actividades_recientes": pack.get("actividades_recientes") or [],
        "malla_temas": pack.get("malla_temas") or [],
        "limites": pack.get("limits") or [],
    }
    system = (
        "Eres un coach de aula colombiano. Tu producto NO es un resumen pedagógico: "
        "es un guion listo para ejecutar. El docente debe poder dar la clase sin "
        "inventar nada: qué decir (texto entre comillas), qué escribir en el tablero, "
        "qué problemas poner (con datos numéricos o situaciones concretas), el "
        "procedimiento, la respuesta esperada y los errores típicos. "
        "Prohibido el lenguaje vago («se trabajan ejercicios», «se guía al grupo», "
        "«se socializa»). Usa español claro de aula. No inventes nombres de "
        "estudiantes ni normas institucionales ausentes. Responde SOLO JSON válido."
    )
    user = (
        "Con este paquete, genera una clase ejecutable minuto a minuto.\n"
        f"{json.dumps(payload, ensure_ascii=False)}\n\n"
        "Devuelve JSON con estas claves:\n"
        "{\n"
        '  "title": str,\n'
        '  "purpose": str,\n'
        '  "success_criteria": [str],\n'
        '  "sequence": [\n'
        "    {\n"
        '      "momento": "Inicio|Exploración|Práctica guiada|Aplicación|Cierre",\n'
        '      "minutos": int,\n'
        '      "decir": "texto literal que el docente lee o dice",\n'
        '      "hacer": ["acción concreta 1", "acción concreta 2"],\n'
        '      "materiales": ["tablero", "..."],\n'
        '      "problemas": [\n'
        "        {\n"
        '          "enunciado": "problema completo con datos concretos",\n'
        '          "procedimiento": ["paso 1", "paso 2", "paso 3"],\n'
        '          "respuesta": "resultado esperado y breve justificación"\n'
        "        }\n"
        "      ],\n"
        '      "respuestas_esperadas": ["qué debe decir/hacer el estudiante"],\n'
        '      "errores_comunes": ["error típico y cómo corregirlo"],\n'
        '      "descripcion": "resumen de una línea"\n'
        "    }\n"
        "  ],\n"
        '  "supports": str,\n'
        '  "practice": str,\n'
        '  "evaluation": {"instrument": str, "criteria": [{"criterio": str, "niveles": [str]}]},\n'
        '  "teacher_notes": [str],\n'
        '  "student_version": {\n'
        '    "title": str, "purpose": str, "instructions": str,\n'
        '    "activities": ["enunciados listos para la guía del estudiante"]\n'
        "  }\n"
        "}\n\n"
        "Reglas duras:\n"
        "1) Exactamente 5 momentos; la suma de minutos = duracion_min.\n"
        "2) En Exploración, Práctica guiada y Aplicación DEBE haber problemas "
        "completos (no plantillas). Si el tema es matemático, usa números reales; "
        "si es de otra área, usa situaciones concretas con nombres genéricos "
        "(compañero A/B, barrio, colegio).\n"
        "3) «decir» debe ir como guion oral, en segunda persona o entre comillas.\n"
        "4) Incluye respuestas esperadas para el docente (clave de respuestas).\n"
        "5) Si hay logros/evidencias/notas bajas, úsalos en el guion.\n"
        "6) student_version.activities debe repetir los enunciados de los problemas."
    )
    try:
        client = _openai_client(api_key)
        response = client.chat.completions.create(
            model=os.environ.get("TEACHER_AGENT_MODEL") or "gpt-4o-mini",
            temperature=0.35,
            max_tokens=4500,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        )
        raw = response.choices[0].message.content or "{}"
        data = json.loads(raw)
        if not isinstance(data, dict) or not data.get("sequence"):
            return None
        data["generation"] = {
            "mode": "openai",
            "model": response.model,
        }
        return data
    except Exception:
        logger.exception("Falló la generación IA de la secuencia")
        return None


def generate_sequence_content(pack: Dict[str, Any]) -> Dict[str, Any]:
    generated = _openai_sequence(pack)
    base = _fallback_sequence(pack)
    if not generated:
        return base

    out = dict(base)
    for key in (
        "title", "purpose", "success_criteria", "supports",
        "practice", "evaluation", "teacher_notes", "student_version",
    ):
        if generated.get(key):
            out[key] = generated[key]
    out["sequence"] = _normalize_sequence_steps(
        generated.get("sequence"), base.get("sequence") or []
    )
    # Si la guía del estudiante viene vacía, arma desde los problemas.
    student = dict(out.get("student_version") or {})
    activities = student.get("activities") or []
    if not activities:
        student["activities"] = [
            problem.get("enunciado")
            for step in out["sequence"]
            for problem in (step.get("problemas") or [])
            if problem.get("enunciado")
        ][:5]
        out["student_version"] = student
    out["generation"] = generated.get("generation") or {"mode": "openai"}
    return out


REVISION_PROMPTS = {
    "add_visual": (
        "Reescribe la clase para que el docente tenga apoyos visuales ejecutables: "
        "qué dibujar/escribir en el tablero (esquemas, tablas, flechas), "
        "materiales concretos (cartulina, reglas, imágenes impresas) y "
        "en «supports» describe el organizador visual paso a paso. "
        "No digas solo «usar imágenes»: especifica el dibujo y cuándo mostrarlo."
    ),
    "change_difficulty": (
        "Reescribe los problemas, consignas y andamiaje según el nivel pedido. "
        "Si es más fácil: números más simples, pistas, ejemplo resuelto previo y "
        "menos pasos. Si es más difícil: datos compuestos, reto extra y menos pistas. "
        "Mantén el mismo tema, curso y duración total."
    ),
    "adaptar_imprimir": (
        "Adapta la guía para imprimir y usar sin internet: elimina dependencias "
        "digitales, deja consignas listas para hoja impresa, separa claramente "
        "la versión del estudiante (solo enunciados) y la del docente (clave). "
        "En «supports» indica recortes/anexos imprimibles. Marca en teacher_notes "
        "que es versión printable."
    ),
    "edit": (
        "Aplica exactamente las ediciones pedidas por el docente sobre la secuencia "
        "actual. Conserva lo que no pidió cambiar. Mantén JSON válido y 5 momentos."
    ),
}


def _fallback_revise(
    content: Dict[str, Any], *, kind: str, payload: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Transformación local si OpenAI no está disponible."""
    out = json.loads(json.dumps(content or {}))
    sequence = list(out.get("sequence") or [])
    payload = payload or {}
    notes = list(out.get("teacher_notes") or [])
    student = dict(out.get("student_version") or {})

    if kind == "add_visual":
        out["supports"] = (
            "Organizador visual en tablero: 1) título del tema, 2) esquema de 3 "
            "cajas (dato → procedimiento → conclusión), 3) ejemplo resuelto con "
            "flechas, 4) checklist de cierre para que el estudiante lo copie."
        )
        for step in sequence:
            mats = list(step.get("materiales") or [])
            for item in ("tablero con esquema", "marcadores de color", "hoja de apoyo visual"):
                if item not in mats:
                    mats.append(item)
            step["materiales"] = mats
            hacer = list(step.get("hacer") or [])
            visual_action = (
                "Dibuja/escribe en el tablero el esquema del momento y pide que "
                "lo copien antes de continuar."
            )
            if visual_action not in hacer:
                hacer.insert(0, visual_action)
            step["hacer"] = hacer
        notes.append("Versión con apoyos visuales explícitos para el tablero.")
    elif kind == "change_difficulty":
        level = str(payload.get("difficulty") or "adaptada").lower()
        out["difficulty"] = level
        for step in sequence:
            for problem in step.get("problemas") or []:
                enunciado = str(problem.get("enunciado") or "")
                if "fácil" in level or level in {"baja", "facil", "easier"}:
                    problem["enunciado"] = (
                        f"[Nivel guiado] {enunciado} "
                        "(Pista: identifica primero los datos conocidos y el dato pedido.)"
                    )
                    proc = list(problem.get("procedimiento") or [])
                    if "Revisa el ejemplo del tablero antes de empezar." not in proc:
                        proc.insert(0, "Revisa el ejemplo del tablero antes de empezar.")
                    problem["procedimiento"] = proc
                elif "difícil" in level or level in {"alta", "dificil", "harder", "reto"}:
                    problem["enunciado"] = (
                        f"[Reto] {enunciado} "
                        "Además justifica por qué descartas un procedimiento incorrecto."
                    )
                else:
                    problem["enunciado"] = (
                        f"[Adaptado] {enunciado} "
                        "Incluye una pista opcional al final si el grupo lo necesita."
                    )
        notes.append(f"Dificultad ajustada a: {level}.")
    elif kind == "adaptar_imprimir":
        out["printable"] = True
        out["supports"] = (
            "Anexo imprimible: hoja del estudiante con consignas numeradas, "
            "espacio de respuesta y checklist de autoevaluación. Sin enlaces ni apps."
        )
        for step in sequence:
            mats = [
                m for m in (step.get("materiales") or [])
                if not re.search(r"internet|video|link|app|pantalla|proyector", str(m), re.I)
            ]
            if "hoja impresa" not in mats:
                mats.append("hoja impresa")
            if "lápiz" not in mats:
                mats.append("lápiz")
            step["materiales"] = mats or ["hoja impresa", "lápiz"]
            decir = str(step.get("decir") or "")
            if decir and "hoja" not in decir.lower():
                step["decir"] = decir + " Trabajamos en la hoja impresa; no necesitamos internet."
        activities = []
        for step in sequence:
            for problem in step.get("problemas") or []:
                if problem.get("enunciado"):
                    activities.append(str(problem["enunciado"]))
            if not (step.get("problemas") or []) and step.get("descripcion"):
                activities.append(str(step["descripcion"]))
        student["instructions"] = (
            "Trabaja en silencio sobre la hoja. Escribe el procedimiento completo. "
            "No uses celular ni internet."
        )
        if activities:
            student["activities"] = activities[:6]
        notes.append("Versión imprimible sin dependencia de internet.")
    elif kind == "edit":
        instruction = str(payload.get("instruction") or "").strip()
        if instruction:
            notes.append(f"Pedido del docente (sin IA): {instruction[:240]}")
        if payload.get("title"):
            out["title"] = payload["title"]
            student["title"] = payload["title"]
        if payload.get("purpose"):
            out["purpose"] = payload["purpose"]
            student["purpose"] = payload["purpose"]
        if isinstance(payload.get("sequence"), list) and payload["sequence"]:
            sequence = payload["sequence"]

    out["sequence"] = sequence
    out["teacher_notes"] = notes
    out["student_version"] = student
    out["generation"] = {
        **(out.get("generation") or {}),
        "mode": "fallback_revise",
        "revision": kind,
    }
    return out


def revise_sequence_content(
    content: Dict[str, Any],
    *,
    kind: str,
    payload: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Regenera la secuencia/guía según una acción del docente."""
    payload = payload or {}
    kind = (kind or "").strip().lower()
    if kind not in REVISION_PROMPTS:
        return _fallback_revise(content, kind=kind or "edit", payload=payload)

    # Edición estructural explícita: aplicar campos sin llamar al modelo.
    if kind == "edit" and isinstance(payload.get("sequence"), list) and not payload.get("instruction"):
        return _fallback_revise(content, kind="edit", payload=payload)

    api_key = os.environ.get("API_KEY") or os.environ.get("OPENAI_API_KEY") or ""
    if not api_key:
        return _fallback_revise(content, kind=kind, payload=payload)

    current = {
        "title": content.get("title"),
        "purpose": content.get("purpose"),
        "success_criteria": content.get("success_criteria") or [],
        "sequence": content.get("sequence") or [],
        "supports": content.get("supports"),
        "practice": content.get("practice"),
        "evaluation": content.get("evaluation") or {},
        "teacher_notes": content.get("teacher_notes") or [],
        "student_version": content.get("student_version") or {},
        "context": content.get("context") or {},
        "difficulty": content.get("difficulty"),
        "printable": content.get("printable"),
    }
    revision_text = REVISION_PROMPTS[kind]
    if kind == "change_difficulty":
        revision_text += f" Nivel solicitado: {payload.get('difficulty') or 'adaptada'}."
    if kind == "edit" and payload.get("instruction"):
        revision_text += f" Pedido del docente: {payload.get('instruction')}"

    system = (
        "Eres un coach de aula. Revisas una secuencia ya existente y la reescribes "
        "completa en JSON. Conserva curso/área/tema/duración. Responde SOLO JSON "
        "válido con la misma forma de la secuencia ejecutable."
    )
    user = (
        f"Acción de revisión: {kind}\n"
        f"Instrucción: {revision_text}\n\n"
        f"Secuencia actual:\n{json.dumps(current, ensure_ascii=False)}\n\n"
        "Devuelve JSON con: title, purpose, success_criteria, sequence (5 momentos "
        "con momento/minutos/decir/hacer/materiales/problemas/respuestas_esperadas/"
        "errores_comunes/descripcion), supports, practice, evaluation, teacher_notes, "
        "student_version {title, purpose, instructions, activities}."
    )
    try:
        client = _openai_client(api_key)
        response = client.chat.completions.create(
            model=os.environ.get("TEACHER_AGENT_MODEL") or "gpt-4o-mini",
            temperature=0.35,
            max_tokens=4500,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        )
        raw = response.choices[0].message.content or "{}"
        data = json.loads(raw)
        if not isinstance(data, dict) or not data.get("sequence"):
            return _fallback_revise(content, kind=kind, payload=payload)

        out = dict(content or {})
        for key in (
            "title", "purpose", "success_criteria", "supports",
            "practice", "evaluation", "teacher_notes", "student_version",
        ):
            if data.get(key) is not None:
                out[key] = data[key]
        out["sequence"] = _normalize_sequence_steps(
            data.get("sequence"), content.get("sequence") or []
        )
        if kind == "change_difficulty":
            out["difficulty"] = payload.get("difficulty") or "adaptada"
        if kind == "adaptar_imprimir":
            out["printable"] = True
        if kind == "edit":
            if payload.get("title"):
                out["title"] = payload["title"]
            if payload.get("purpose"):
                out["purpose"] = payload["purpose"]
        student = dict(out.get("student_version") or {})
        if not (student.get("activities") or []):
            student["activities"] = [
                problem.get("enunciado")
                for step in out["sequence"]
                for problem in (step.get("problemas") or [])
                if problem.get("enunciado")
            ][:6]
            out["student_version"] = student
        out["generation"] = {
            "mode": "openai_revise",
            "model": response.model,
            "revision": kind,
        }
        return out
    except Exception:
        logger.exception("Falló la revisión IA de la secuencia (%s)", kind)
        return _fallback_revise(content, kind=kind, payload=payload)
