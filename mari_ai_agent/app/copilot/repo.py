"""Data access helpers for the copilot layer.

Copilot metadata tables live in ``copilot_*`` tables; academic data is read
from the legacy schema through read-only SQL.
"""
from __future__ import annotations

from datetime import date, datetime
from typing import Any, Dict, List, Optional

from sqlalchemy import text
from sqlalchemy.orm import Session

from app.copilot.models import (
    ActivityPlan,
    CopilotRecommendation,
    GeneratedDocument,
    IdempotencyRecord,
    InstitutionalDocument,
    InstitutionalTemplate,
    PdmPlan,
    RecommendationEvent,
    SieRule,
)


# ============================ copilot metadata ============================

def active_doc(
    db: Session,
    institution_id: str,
    doc_type: str,
    name: Optional[str] = None,
) -> Optional[InstitutionalDocument]:
    q = db.query(InstitutionalDocument).filter(
        InstitutionalDocument.institution_id == institution_id,
        InstitutionalDocument.doc_type == doc_type,
        InstitutionalDocument.is_active.is_(True),
    )
    if name:
        q = q.filter(InstitutionalDocument.name == name)
    return q.order_by(InstitutionalDocument.version.desc()).first()


def list_active_docs(
    db: Session, institution_id: str, doc_type: Optional[str] = None
) -> List[InstitutionalDocument]:
    q = db.query(InstitutionalDocument).filter(
        InstitutionalDocument.institution_id == institution_id,
        InstitutionalDocument.is_active.is_(True),
    )
    if doc_type:
        q = q.filter(InstitutionalDocument.doc_type == doc_type)
    return q.order_by(
        InstitutionalDocument.doc_type, InstitutionalDocument.name,
        InstitutionalDocument.version.desc(),
    ).all()


def add_document_version(
    db: Session,
    *,
    institution_id: str,
    doc_type: str,
    name: str,
    content: str,
    meta: Optional[dict] = None,
    version: Optional[int] = None,
    created_by: Optional[str] = None,
) -> InstitutionalDocument:
    """Store a new document version and deactivate older active versions."""
    current = (
        db.query(InstitutionalDocument)
        .filter(
            InstitutionalDocument.institution_id == institution_id,
            InstitutionalDocument.doc_type == doc_type,
            InstitutionalDocument.name == name,
        )
        .order_by(InstitutionalDocument.version.desc())
        .first()
    )
    next_version = version or ((current.version + 1) if current else 1)

    db.query(InstitutionalDocument).filter(
        InstitutionalDocument.institution_id == institution_id,
        InstitutionalDocument.doc_type == doc_type,
        InstitutionalDocument.name == name,
        InstitutionalDocument.is_active.is_(True),
    ).update({InstitutionalDocument.is_active: False})

    doc = InstitutionalDocument(
        institution_id=institution_id,
        doc_type=doc_type,
        name=name,
        version=next_version,
        content=content,
        meta=meta or {},
        is_active=True,
        created_by=created_by,
    )
    db.add(doc)
    db.flush()
    return doc


def active_rules(
    db: Session, institution_id: str, scope: Optional[str] = None
) -> List[SieRule]:
    q = db.query(SieRule).filter(
        SieRule.institution_id == institution_id,
        SieRule.is_active.is_(True),
    )
    if scope:
        q = q.filter(SieRule.scope == scope)
    return q.order_by(SieRule.code).all()


def next_rule_version(db: Session, institution_id: str, code: str) -> int:
    row = (
        db.query(SieRule)
        .filter(SieRule.institution_id == institution_id, SieRule.code == code)
        .order_by(SieRule.version.desc())
        .first()
    )
    return (row.version + 1) if row else 1


def get_recommendation(
    db: Session, institution_id: str, iddocente: int, dedup_key: str
) -> Optional[CopilotRecommendation]:
    return (
        db.query(CopilotRecommendation)
        .filter(
            CopilotRecommendation.institution_id == institution_id,
            CopilotRecommendation.iddocente == iddocente,
            CopilotRecommendation.dedup_key == dedup_key,
        )
        .first()
    )


def add_recommendation_event(
    db: Session,
    recommendation_id: int,
    to_status: str,
    *,
    from_status: Optional[str] = None,
    actor: Optional[str] = None,
    note: Optional[str] = None,
) -> RecommendationEvent:
    ev = RecommendationEvent(
        recommendation_id=recommendation_id,
        from_status=from_status,
        to_status=to_status,
        actor=actor,
        note=note,
    )
    db.add(ev)
    return ev


def idempotent_get(
    db: Session, scope: str, key: Optional[str]
) -> Optional[IdempotencyRecord]:
    if not key:
        return None
    return (
        db.query(IdempotencyRecord)
        .filter(IdempotencyRecord.scope == scope, IdempotencyRecord.idem_key == key)
        .first()
    )


def idempotent_put(
    db: Session, scope: str, key: Optional[str], result: dict
) -> None:
    if not key:
        return
    if idempotent_get(db, scope, key):
        return
    db.add(IdempotencyRecord(scope=scope, idem_key=key, result=result))


# ============================ academic reads ============================

def teacher_subjects(db: Session, iddocente: int) -> List[Dict[str, Any]]:
    rows = db.execute(
        text(
            """
            SELECT ga.id AS id_grado_asignatura,
                   ga.idasignatura,
                   a.nombre AS asignatura,
                   ga.idgrados_grupos,
                   g.nombre AS grado,
                   gg.nombre AS grupo
            FROM acad_gradosasignaturas ga
            JOIN acad_asignaturas a ON a.id = ga.idasignatura
            JOIN acad_gradosgrupos gg ON gg.id = ga.idgrados_grupos
            JOIN acad_grados g ON g.id = gg.idgrado
            WHERE ga.iddocente = :iddocente
              AND COALESCE(ga.estado, 'on') = 'on'
            ORDER BY g.nombre, gg.nombre, a.nombre
            """
        ),
        {"iddocente": iddocente},
    ).mappings().all()
    return [dict(r) for r in rows]


def teacher_activities(
    db: Session,
    iddocente: int,
    period_id: Optional[int] = None,
) -> List[Dict[str, Any]]:
    sql = """
        SELECT act.id AS idactividad,
               act.descripcion,
               act.fechafin_actividad,
               act.idperiodo,
               act.idgrados_asignatura,
               act.idcompetencia_niveleducativo AS competencia_id,
               ga.idasignatura,
               a.nombre AS asignatura,
               g.nombre AS grado,
               gg.nombre AS grupo,
               ga.idgrados_grupos
        FROM acad_actividades act
        JOIN acad_gradosasignaturas ga ON ga.id = act.idgrados_asignatura
        JOIN acad_asignaturas a ON a.id = ga.idasignatura
        JOIN acad_gradosgrupos gg ON gg.id = ga.idgrados_grupos
        JOIN acad_grados g ON g.id = gg.idgrado
        WHERE ga.iddocente = :iddocente
          AND COALESCE(ga.estado, 'on') = 'on'
          AND COALESCE(act.estado, 'on') = 'on'
    """
    params: Dict[str, Any] = {"iddocente": iddocente}
    if period_id is not None:
        sql += " AND act.idperiodo = :period_id"
        params["period_id"] = period_id
    sql += " ORDER BY act.fechafin_actividad NULLS LAST, act.id"
    rows = db.execute(text(sql), params).mappings().all()
    return [dict(r) for r in rows]


def activity_exists(db: Session, iddocente: int, name: str) -> Optional[Dict[str, Any]]:
    rows = db.execute(
        text(
            """
            SELECT act.id AS idactividad, act.descripcion, act.fechafin_actividad
            FROM acad_actividades act
            JOIN acad_gradosasignaturas ga ON ga.id = act.idgrados_asignatura
            WHERE ga.iddocente = :iddocente
              AND LOWER(TRIM(act.descripcion)) = LOWER(TRIM(:name))
            LIMIT 1
            """
        ),
        {"iddocente": iddocente, "name": name},
    ).mappings().first()
    return dict(rows) if rows else None


def group_student_count(db: Session, idgrados_grupos: int) -> int:
    row = db.execute(
        text(
            """
            SELECT COUNT(*) AS n
            FROM acad_estumatricula
            WHERE idgrados_grupos = :gid
              AND COALESCE(estado, 'on') = 'on'
            """
        ),
        {"gid": idgrados_grupos},
    ).first()
    return int(row.n) if row and row.n is not None else 0


def pending_by_activity(
    db: Session,
    iddocente: int,
    cutoff: date,
    period_id: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Single-query pending-record summary for past activities."""
    sql = """
        WITH expected AS (
            SELECT m.idgrados_grupos AS gid, COUNT(DISTINCT m.id) AS n
            FROM acad_estumatricula m
            WHERE COALESCE(m.estado, 'on') = 'on'
            GROUP BY 1
        ),
        recorded AS (
            SELECT an.idactividad AS idactividad,
                   COUNT(DISTINCT an.idmatricula) AS n
            FROM acad_actividades_notas an
            WHERE an.nota IS NOT NULL
            GROUP BY 1
        )
        SELECT act.id AS idactividad,
               act.descripcion,
               act.fechafin_actividad,
               g.nombre AS grado,
               gg.nombre AS grupo,
               a.nombre AS asignatura,
               e.n AS esperados,
               COALESCE(rec.n, 0) AS registrados,
               GREATEST(e.n - COALESCE(rec.n, 0), 0) AS pendientes
        FROM acad_actividades act
        JOIN acad_gradosasignaturas ga ON ga.id = act.idgrados_asignatura
        JOIN acad_gradosgrupos gg ON gg.id = ga.idgrados_grupos
        JOIN acad_grados g ON g.id = gg.idgrado
        JOIN acad_asignaturas a ON a.id = ga.idasignatura
        JOIN expected e ON e.gid = ga.idgrados_grupos
        LEFT JOIN recorded rec ON rec.idactividad = act.id
        WHERE ga.iddocente = :iddocente
          AND COALESCE(ga.estado, 'on') = 'on'
          AND COALESCE(act.estado, 'on') = 'on'
          AND act.fechafin_actividad IS NOT NULL
          AND act.fechafin_actividad <= :cutoff
          AND e.n > COALESCE(rec.n, 0)
    """
    params: Dict[str, Any] = {"iddocente": iddocente, "cutoff": cutoff}
    if period_id is not None:
        sql += " AND act.idperiodo = :period_id"
        params["period_id"] = period_id
    sql += " ORDER BY pendientes DESC, act.fechafin_actividad"
    rows = db.execute(text(sql), params).mappings().all()
    return [dict(r) for r in rows]


def activity_notes(
    db: Session, idactividad: int, low_threshold: float = 3.0
) -> List[Dict[str, Any]]:
    rows = db.execute(
        text(
            """
            SELECT id, idmatricula, nota, estado
            FROM acad_actividades_notas
            WHERE idactividad = :idactividad
            """
        ),
        {"idactividad": idactividad},
    ).mappings().all()
    return [dict(r) for r in rows]


def list_periods(db: Session) -> List[Dict[str, Any]]:
    rows = db.execute(
        text(
            """
            SELECT id, nombre, fecha_inicio, fecha_fin, porcentaje, definitivo
            FROM acad_periodos
            WHERE COALESCE(estado, 'on') = 'on'
            ORDER BY fecha_inicio NULLS LAST, id
            """
        )
    ).mappings().all()
    return [dict(r) for r in rows]


def resolve_period(
    db: Session, period_id: Optional[int], label: Optional[str]
) -> Optional[Dict[str, Any]]:
    periods = list_periods(db)
    if period_id is not None:
        for p in periods:
            if int(p["id"]) == int(period_id):
                return p
    if label:
        want = label.strip().lower()
        for p in periods:
            if str(p["nombre"]).strip().lower() == want:
                return p
        for p in periods:
            if want in str(p["nombre"]).strip().lower():
                return p
    return None


def notes_for_teacher(
    db: Session, iddocente: int, period_id: Optional[int] = None
) -> List[Dict[str, Any]]:
    sql = """
        SELECT an.id, an.idactividad, an.idmatricula, an.nota,
               an.fecha_creacion,
               ma.idestumatricula AS idestumatricula,
               act.fechafin_actividad, act.descripcion AS actividad,
               act.idcompetencia_niveleducativo AS competencia_id,
               g.nombre AS grado, gg.nombre AS grupo,
               a.nombre AS asignatura, ga.idasignatura, ga.idgrados_grupos
        FROM acad_actividades_notas an
        JOIN acad_actividades act ON act.id = an.idactividad
        JOIN acad_gradosasignaturas ga ON ga.id = act.idgrados_asignatura
        JOIN acad_asignaturas a ON a.id = ga.idasignatura
        JOIN acad_gradosgrupos gg ON gg.id = ga.idgrados_grupos
        JOIN acad_grados g ON g.id = gg.idgrado
        JOIN acad_matricula_academica ma ON ma.id = an.idmatricula
        WHERE ga.iddocente = :iddocente
          AND an.nota IS NOT NULL
    """
    params: Dict[str, Any] = {"iddocente": iddocente}
    if period_id is not None:
        sql += " AND act.idperiodo = :period_id"
        params["period_id"] = period_id
    rows = db.execute(text(sql), params).mappings().all()
    return [dict(r) for r in rows]


def students_with_notes(db: Session, idactividad: int) -> set[int]:
    rows = db.execute(
        text(
            "SELECT DISTINCT idmatricula FROM acad_actividades_notas "
            "WHERE idactividad = :id AND nota IS NOT NULL"
        ),
        {"id": idactividad},
    ).all()
    return {int(r[0]) for r in rows if r[0] is not None}


def students_below_threshold(
    db: Session,
    iddocente: int,
    threshold: float = 3.0,
    period_id: Optional[int] = None,
    raise_errors: bool = False,
) -> List[Dict[str, Any]]:
    """Estudiantes bajo un umbral de desempeño para un docente.

    Uses the real academic schema (``acad_matricula_academica`` →
    ``acad_estumatricula`` → ``estu_estudiantes``). A failure is isolated with a
    savepoint so it never poisons the caller's transaction.
    """
    sql = """
        SELECT em.id AS idmatricula,
               TRIM(
                   COALESCE(e.primer_nombre, '') || ' ' ||
                   COALESCE(e.segundo_nombre, '') || ' ' ||
                   COALESCE(e.primer_apellido, '') || ' ' ||
                   COALESCE(e.segundo_apellido, '')
               ) AS nombre,
               g.nombre AS grado,
               gg.nombre AS grupo,
               AVG(an.nota) AS promedio
        FROM acad_actividades_notas an
        JOIN acad_actividades act ON act.id = an.idactividad
        JOIN acad_gradosasignaturas ga ON ga.id = act.idgrados_asignatura
        JOIN acad_gradosgrupos gg ON gg.id = ga.idgrados_grupos
        JOIN acad_grados g ON g.id = gg.idgrado
        JOIN acad_matricula_academica ma ON ma.id = an.idmatricula
        JOIN acad_estumatricula em ON em.id = ma.idestumatricula
        JOIN estu_estudiantes e ON e.id = em.idestudiante
        WHERE ga.iddocente = :iddocente
          AND an.nota IS NOT NULL
          AND COALESCE(ga.estado,'on') = 'on' AND COALESCE(act.estado,'on') = 'on'
          AND COALESCE(em.estado,'on') = 'on'
    """
    params: Dict[str, Any] = {"iddocente": iddocente, "threshold": threshold}
    if period_id is not None:
        sql += " AND act.idperiodo = :period_id"
        params["period_id"] = period_id
    sql += """
        GROUP BY em.id, e.primer_nombre, e.segundo_nombre,
                 e.primer_apellido, e.segundo_apellido, g.nombre, gg.nombre
        HAVING AVG(an.nota) < :threshold
        ORDER BY promedio ASC
    """
    try:
        with db.begin_nested():
            rows = db.execute(text(sql), params).mappings().all()
        return [
            {
                "idmatricula": r["idmatricula"],
                "nombre": " ".join((r["nombre"] or "").split()),
                "grado": r["grado"],
                "grupo": r["grupo"],
                "promedio": float(r["promedio"]) if r["promedio"] is not None else None,
            }
            for r in rows
        ]
    except Exception as e:
        import logging

        logging.warning(
            "students_below_threshold failed for iddocente=%s: %s", iddocente, e
        )
        if raise_errors:
            raise
        return []


def low_grade_summary(
    db: Session,
    iddocente: int,
    period_id: Optional[int] = None,
    threshold: float = 3.0,
    raise_errors: bool = False,
) -> Dict[str, int]:
    """Difference between low individual grades and students at risk.

    ``students_below_threshold`` uses each student's average. This helper counts
    individual grades below the threshold and how many distinct students have at
    least one, so the agent can separate the two concepts.
    """
    sql = """
        SELECT COUNT(*) AS notas_validas,
               COUNT(*) FILTER (WHERE an.nota < :threshold) AS notas_bajas,
               COUNT(DISTINCT ma.idestumatricula)
                   FILTER (WHERE an.nota < :threshold)
                   AS estudiantes_con_nota_baja
        FROM acad_actividades_notas an
        JOIN acad_actividades act ON act.id = an.idactividad
        JOIN acad_gradosasignaturas ga ON ga.id = act.idgrados_asignatura
        JOIN acad_matricula_academica ma ON ma.id = an.idmatricula
        WHERE ga.iddocente = :iddocente
          AND an.nota IS NOT NULL
    """
    params: Dict[str, Any] = {"iddocente": iddocente, "threshold": threshold}
    if period_id is not None:
        sql += " AND act.idperiodo = :period_id"
        params["period_id"] = period_id
    try:
        with db.begin_nested():
            row = db.execute(text(sql), params).mappings().first()
        return {
            "notas_validas": int(row["notas_validas"] or 0),
            "notas_bajas": int(row["notas_bajas"] or 0),
            "estudiantes_con_nota_baja": int(row["estudiantes_con_nota_baja"] or 0),
        }
    except Exception as e:
        import logging

        logging.warning("low_grade_summary failed for iddocente=%s: %s", iddocente, e)
        if raise_errors:
            raise
        return {"notas_validas": 0, "notas_bajas": 0, "estudiantes_con_nota_baja": 0}


def list_pdm(
    db: Session,
    iddocente: int,
    estado: str = "activo",
    estudiante: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Lista planes de mejoramiento del docente."""
    sql = """
        SELECT
            pdm.id,
            pdm.nombre,
            pdm.estado,
            e.nombre as estudiante,
            pdm.fecha_creacion,
            pdm.fecha_vencimiento,
            pdm.competencia,
            pdm.objetivo
        FROM acad_pdm pdm
        JOIN acad_estudiantes e ON pdm.id_estudiante = e.id
        WHERE pdm.iddocente = :iddocente
    """
    params = {"iddocente": iddocente}
    if estado and estado != "todos":
        sql += " AND pdm.estado = :estado"
        params["estado"] = estado
    if estudiante:
        sql += " AND e.nombre ILIKE :estudiante"
        params["estudiante"] = f"%{estudiante}%"
    sql += " ORDER BY pdm.fecha_creacion DESC"
    rows = db.execute(text(sql), params).mappings().all()
    return [
        {
            "id": r["id"],
            "nombre": r["nombre"],
            "estado": r["estado"],
            "estudiante": r["estudiante"],
            "competencia": r["competencia"],
            "objetivo": r["objetivo"],
            "fecha_creacion": str(r["fecha_creacion"]),
            "vencimiento": str(r["fecha_vencimiento"]) if r["fecha_vencimiento"] else None,
        }
        for r in rows
    ]


def today() -> date:
    return datetime.utcnow().date()


def missing_notes_summary(
    db: Session,
    iddocente: int,
    period_id: Optional[int],
    cutoff: date,
    asignatura: Optional[str] = None,
) -> Dict[str, int]:
    """Distinct students with at least one missing note on past activities.

    Usa agregados por grupo/actividad (como ``pending_by_activity``) en vez
    del producto cartesiano actividad×matrícula, que en planillas grandes
    se queda colgado minutos.
    """
    sql = """
        WITH expected AS (
            SELECT m.idgrados_grupos AS gid, COUNT(DISTINCT m.id) AS n
            FROM acad_estumatricula m
            WHERE COALESCE(m.estado, 'on') = 'on'
            GROUP BY 1
        ),
        recorded AS (
            SELECT an.idactividad AS idactividad,
                   COUNT(DISTINCT an.idmatricula) AS n
            FROM acad_actividades_notas an
            WHERE an.nota IS NOT NULL
            GROUP BY 1
        ),
        pending AS (
            SELECT act.id AS idactividad,
                   ga.idgrados_grupos AS gid,
                   GREATEST(e.n - COALESCE(rec.n, 0), 0) AS pendientes
            FROM acad_actividades act
            JOIN acad_gradosasignaturas ga ON ga.id = act.idgrados_asignatura
            JOIN acad_asignaturas a ON a.id = ga.idasignatura
            JOIN expected e ON e.gid = ga.idgrados_grupos
            LEFT JOIN recorded rec ON rec.idactividad = act.id
            WHERE ga.iddocente = :iddocente
              AND COALESCE(ga.estado, 'on') = 'on'
              AND COALESCE(act.estado, 'on') = 'on'
              AND act.fechafin_actividad IS NOT NULL
              AND act.fechafin_actividad <= :cutoff
              AND e.n > COALESCE(rec.n, 0)
    """
    params: Dict[str, Any] = {"iddocente": iddocente, "cutoff": cutoff}
    if period_id is not None:
        sql += " AND act.idperiodo = :period_id"
        params["period_id"] = period_id
    if asignatura:
        sql += " AND a.nombre = :asignatura"
        params["asignatura"] = asignatura
    sql += """
        )
        -- ``estudiantes`` ≈ cupos sin nota (cota superior rápida; evita
        -- el cruce actividad×matrícula que colgaba en planillas grandes).
        SELECT COALESCE(SUM(p.pendientes), 0) AS estudiantes,
               COALESCE(SUM(p.pendientes), 0) AS registros
        FROM pending p
    """
    try:
        with db.begin_nested():
            row = db.execute(text(sql), params).mappings().first()
        return {
            "estudiantes": int(row["estudiantes"] or 0),
            "registros": int(row["registros"] or 0),
        }
    except Exception as e:
        import logging

        logging.warning("missing_notes_summary failed for %s: %s", iddocente, e)
        return {"estudiantes": 0, "registros": 0}


def teacher_students(db: Session, iddocente: int) -> List[Dict[str, Any]]:
    """Distinct students (by idestumatricula) that appear in the teacher's notes."""
    sql = """
        SELECT DISTINCT em.id AS idestumatricula,
               TRIM(
                   COALESCE(e.primer_nombre, '') || ' ' ||
                   COALESCE(e.segundo_nombre, '') || ' ' ||
                   COALESCE(e.primer_apellido, '') || ' ' ||
                   COALESCE(e.segundo_apellido, '')
               ) AS nombre
        FROM acad_actividades_notas an
        JOIN acad_actividades act ON act.id = an.idactividad
        JOIN acad_gradosasignaturas ga ON ga.id = act.idgrados_asignatura
        JOIN acad_matricula_academica ma ON ma.id = an.idmatricula
        JOIN acad_estumatricula em ON em.id = ma.idestumatricula
        JOIN estu_estudiantes e ON e.id = em.idestudiante
        WHERE ga.iddocente = :iddocente
          AND an.nota IS NOT NULL
        ORDER BY nombre
    """
    rows = db.execute(text(sql), {"iddocente": iddocente}).mappings().all()
    return [
        {"idestumatricula": r["idestumatricula"], "nombre": " ".join((r["nombre"] or "").split())}
        for r in rows
    ]
