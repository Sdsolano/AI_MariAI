"""MariAI copilot endpoints: institutional context, proactive alerts,
curriculum, analysis, PDM, planning, templates and institutional reports.
"""
from __future__ import annotations

import base64
import logging
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from app.copilot import repo
from app.copilot.differentiation import create_pdm, list_pdm, update_pdm_status
from app.copilot.db import session
from app.copilot.institutional import (
    context_summary,
    create_document,
    normalize_doc_type,
    pei_alignment,
)
from app.copilot.models import (
    CopilotRecommendation,
    InstitutionalTemplate,
    NotificationDraft,
    PdmPlan,
)
from app.copilot.permissions import (
    assert_can_publish_institutional,
    assert_can_read_teacher,
    assert_can_report,
    assert_can_write,
    resolve_actor,
)
from app.copilot.planning import create_activity_plan, list_plans
from app.copilot.proactive import (
    compute_candidates,
    list_recommendations,
    recommendation_to_dict,
    update_status,
    upsert_recommendations,
)
from app.copilot.analysis import analyze_activity, feedback_draft
from app.copilot.curriculum import (
    classify_activity,
    confirm_evidence,
    coverage,
    strategy_report,
)
from app.copilot.reporting import (
    create_notification_draft,
    dashboard,
    finalize_notification,
    indicators,
    period_analysis,
    prepare_package,
    register_radicado,
)
from app.copilot.rules_engine import verify_rules
from app.copilot.schemas import (
    AccessibilityRequest,
    ActivityPlanCreate,
    AgentChatRequest,
    AgentStartRequest,
    AnalysisRequest,
    CurriculumClassifyRequest,
    CurriculumConfirmRequest,
    CurriculumRequest,
    FeedbackRequest,
    IndicatorsRequest,
    InstitutionalDocumentCreate,
    NotificationDraftCreate,
    NotificationDraftUpdate,
    PdmCreate,
    PdmUpdate,
    PeriodAnalysisRequest,
    PeiAlignmentRequest,
    ProactiveRequest,
    RadicadoCreate,
    RecommendationUpdate,
    ReportPackageRequest,
    RuleCreate,
    RuleVerifyRequest,
    TemplateFillRequest,
)
from app.copilot.templates import (
    add_template,
    extract_fields,
    fill_template,
    list_templates,
    store_generated,
)
from app.services.document_extract_service import extract_text_from_upload

logger = logging.getLogger(__name__)
router = APIRouter()


def _actor(payload) -> Any:
    return resolve_actor(
        getattr(payload, "user_id", ""),
        getattr(payload, "role", "docente"),
        getattr(payload, "institution_id", "default"),
    )


def _bad(exc: Exception) -> HTTPException:
    return HTTPException(status_code=400, detail=str(exc))


# ============================== institutional ==============================

@router.post("/institutional/documents")
def upload_institutional_document(payload: InstitutionalDocumentCreate):
    actor = _actor(payload)
    assert_can_publish_institutional(actor)
    try:
        with session(payload.db_url) as db:
            return create_document(
                db,
                institution_id=actor.institution_id,
                doc_type=normalize_doc_type(payload.doc_type),
                name=payload.name,
                content=payload.content,
                meta=payload.meta,
                version=payload.version,
                created_by=payload.created_by or actor.user_id,
            )
    except ValueError as e:
        raise _bad(e) from e


@router.post("/institutional/documents/upload")
async def upload_institutional_document_multipart(
    db_url: str = Form(...),
    doc_type: str = Form(...),
    name: str = Form(...),
    user_id: str = Form(""),
    role: str = Form("docente"),
    institution_id: str = Form("default"),
    version: Optional[int] = Form(None),
    meta: Optional[str] = Form(None),
    content: Optional[str] = Form(None),
    created_by: Optional[str] = Form(None),
    file: Optional[UploadFile] = File(None),
):
    actor = resolve_actor(user_id, role, institution_id)
    assert_can_publish_institutional(actor)
    import json as _json

    meta_dict: Dict[str, Any] = {}
    if meta:
        try:
            meta_dict = _json.loads(meta)
        except ValueError as e:
            raise _bad(ValueError("meta debe ser JSON válido")) from e

    text = (content or "").strip()
    if file is not None:
        raw = await file.read()
        try:
            text = await extract_text_from_upload(raw, file.filename or "documento")
        except ValueError as e:
            raise _bad(e) from e
        text = text[0] if isinstance(text, tuple) else text
        name = name or (file.filename or "documento")

    try:
        with session(db_url) as db:
            doc = create_document(
                db,
                institution_id=actor.institution_id,
                doc_type=normalize_doc_type(doc_type),
                name=name,
                content=text,
                meta=meta_dict,
                version=version,
                created_by=created_by or actor.user_id,
            )
    except ValueError as e:
        raise _bad(e) from e
    return doc


@router.get("/institutional/documents")
def list_institutional_documents(
    db_url: str,
    institution_id: str = "default",
    doc_type: Optional[str] = None,
):
    with session(db_url) as db:
        docs = repo.list_active_docs(db, institution_id, doc_type)
        return {
            "documents": [
                {
                    "id": d.id,
                    "doc_type": d.doc_type,
                    "name": d.name,
                    "version": d.version,
                    "meta": d.meta,
                    "created_at": d.created_at.isoformat() if d.created_at else None,
                }
                for d in docs
            ]
        }


@router.get("/institutional/context")
def institutional_context(
    db_url: str,
    institution_id: str = "default",
):
    with session(db_url) as db:
        return context_summary(db, institution_id)


@router.post("/institutional/pei/alignment")
def align_with_pei(db_url: str, payload: PeiAlignmentRequest):
    with session(db_url) as db:
        return pei_alignment(db, payload.institution_id, payload.activity_text)


@router.post("/institutional/pei/alignment/query")
def align_with_pei_query(
    db_url: str = Form(...),
    institution_id: str = Form("default"),
    activity_text: str = Form(...),
):
    with session(db_url) as db:
        return pei_alignment(db, institution_id, activity_text)


# ============================== SIE rules ==============================

@router.post("/rules")
def create_rule(db_url: str, payload: RuleCreate):
    actor = _actor(payload)
    assert_can_publish_institutional(actor)
    from app.copilot.models import SieRule

    try:
        with session(db_url) as db:
            version = payload.version or repo.next_rule_version(
                db, actor.institution_id, payload.code
            )
            # Deactivate previous versions of the same code.
            db.query(SieRule).filter(
                SieRule.institution_id == actor.institution_id,
                SieRule.code == payload.code,
                SieRule.is_active.is_(True),
            ).update({SieRule.is_active: False})
            row = SieRule(
                institution_id=actor.institution_id,
                code=payload.code,
                name=payload.name,
                scope=payload.scope,
                condition=payload.condition,
                exceptions=payload.exceptions,
                severity=payload.severity,
                requires_evidence=payload.requires_evidence,
                version=version,
                source_document_id=payload.source_document_id,
                is_active=True,
            )
            db.add(row)
            db.flush()
            return {
                "id": row.id,
                "code": row.code,
                "name": row.name,
                "scope": row.scope,
                "version": row.version,
                "severity": row.severity,
            }
    except ValueError as e:
        raise _bad(e) from e


@router.get("/rules")
def get_rules(db_url: str, institution_id: str = "default", scope: Optional[str] = None):
    with session(db_url) as db:
        rules = repo.active_rules(db, institution_id, scope)
        return {
            "rules": [
                {
                    "id": r.id,
                    "code": r.code,
                    "name": r.name,
                    "scope": r.scope,
                    "condition": r.condition,
                    "severity": r.severity,
                    "version": r.version,
                }
                for r in rules
            ]
        }


@router.post("/rules/verify")
def verify_sie_rules(db_url: str, payload: RuleVerifyRequest):
    actor = _actor(payload)
    with session(db_url) as db:
        rules = repo.active_rules(db, actor.institution_id, payload.scope)
        return verify_rules(rules, payload.payload)


# ============================== proactive ==============================

@router.post("/recommendations/proactive")
def proactive_panel(payload: ProactiveRequest):
    actor = _actor(payload)
    assert_can_read_teacher(actor, payload.iddocente)
    with session(payload.db_url) as db:
        analysis_status = "ok"
        try:
            computed = compute_candidates(
                db,
                iddocente=payload.iddocente,
                institution_id=actor.institution_id,
                period_id=payload.period_id,
                corte_label=payload.corte_label,
                now=payload.now,
            )
        except Exception as exc:  # analysis failures must not block the panel
            logger.exception("Proactive analysis failed: %s", exc)
            analysis_status = "parcial"
            computed = {
                "candidates": [],
                "limits": [
                    "El análisis no pudo completarse; se muestran las alertas ya "
                    "registradas. Puedes continuar con el trabajo autorizado."
                ],
                "capabilities": {},
                "context": {},
                "generated_at": __import__("datetime").datetime.utcnow().isoformat(),
            }
        saved = upsert_recommendations(
            db,
            iddocente=payload.iddocente,
            institution_id=actor.institution_id,
            candidates=computed["candidates"],
            period_id=payload.period_id,
            corte_label=payload.corte_label,
        )
        listed = list_recommendations(
            db, iddocente=payload.iddocente,
            institution_id=actor.institution_id,
            period_id=payload.period_id,
        )
        return {
            "recommendations": listed["recommendations"],
            "counts": listed["counts"],
            "active": listed["active"],
            "limits": computed["limits"],
            "capabilities": computed["capabilities"],
            "context": computed["context"],
            "generated_at": computed["generated_at"],
            "saved_this_call": saved["created"],
            "updated_this_call": saved["updated"],
            "reopened_this_call": saved["reopened"],
            "analysis_status": analysis_status,
        }


@router.get("/recommendations")
def get_recommendations(
    db_url: str,
    iddocente: int,
    user_id: str = "",
    role: str = "docente",
    institution_id: str = "default",
    include_closed: bool = False,
    period_id: Optional[int] = None,
):
    actor = resolve_actor(user_id or str(iddocente), role, institution_id)
    assert_can_read_teacher(actor, iddocente)
    with session(db_url) as db:
        return list_recommendations(
            db,
            iddocente=iddocente,
            institution_id=actor.institution_id,
            include_closed=include_closed,
            period_id=period_id,
        )


def _get_reco(db, rec_id: int, actor) -> CopilotRecommendation:
    rec = db.get(CopilotRecommendation, rec_id)
    if rec is None or rec.institution_id != actor.institution_id:
        raise HTTPException(status_code=404, detail="Recomendación no encontrada")
    return rec


@router.patch("/recommendations/{rec_id}")
def change_recommendation(rec_id: int, db_url: str, payload: RecommendationUpdate):
    actor = _actor(payload)
    assert_can_write(actor)
    with session(db_url) as db:
        rec = _get_reco(db, rec_id, actor)
        assert_can_read_teacher(actor, rec.iddocente)
        try:
            update_status(
                db, rec=rec, new_status=payload.status,
                actor=actor.user_id, note=payload.note,
            )
        except ValueError as e:
            raise _bad(e) from e
        return recommendation_to_dict(rec)


@router.get("/recommendations/{rec_id}/history")
def recommendation_history(rec_id: int, db_url: str, institution_id: str = "default"):
    from app.copilot.models import RecommendationEvent

    with session(db_url) as db:
        rec = db.get(CopilotRecommendation, rec_id)
        if rec is None or rec.institution_id != institution_id:
            raise HTTPException(status_code=404, detail="Recomendación no encontrada")
        events = (
            db.query(RecommendationEvent)
            .filter(RecommendationEvent.recommendation_id == rec_id)
            .order_by(RecommendationEvent.created_at)
            .all()
        )
        return {
            "recommendation_id": rec_id,
            "events": [
                {
                    "from_status": e.from_status,
                    "to_status": e.to_status,
                    "actor": e.actor,
                    "note": e.note,
                    "created_at": e.created_at.isoformat() if e.created_at else None,
                }
                for e in events
            ],
        }


# ============================== curriculum ==============================

@router.post("/curriculum/coverage")
def curriculum_coverage(payload: CurriculumRequest):
    actor = _actor(payload)
    assert_can_read_teacher(actor, payload.iddocente)
    with session(payload.db_url) as db:
        return coverage(
            db,
            iddocente=payload.iddocente,
            institution_id=actor.institution_id,
            period_id=payload.period_id,
        )


@router.post("/curriculum/confirm")
def curriculum_confirm(db_url: str, payload: CurriculumConfirmRequest):
    actor = _actor(payload)
    assert_can_write(actor)
    assert_can_read_teacher(actor, payload.iddocente)
    with session(db_url) as db:
        try:
            return confirm_evidence(
                db,
                iddocente=payload.iddocente,
                institution_id=actor.institution_id,
                topic=payload.topic,
                competencia=payload.competencia,
                stage=payload.stage,
                evidence=payload.evidence,
                confirmed_by=actor.user_id,
            )
        except ValueError as e:
            raise _bad(e) from e


@router.post("/curriculum/classify")
def curriculum_classify(db_url: str, payload: CurriculumClassifyRequest):
    actor = _actor(payload)
    assert_can_write(actor)
    assert_can_read_teacher(actor, payload.iddocente)
    with session(db_url) as db:
        return classify_activity(
            db,
            iddocente=payload.iddocente,
            institution_id=actor.institution_id,
            idactividad=payload.idactividad,
            strategy=payload.strategy,
            instrument=payload.instrument,
            competencia=payload.competencia,
            weight=payload.weight,
            confirmed_by=actor.user_id,
        )


@router.get("/curriculum/strategies")
def curriculum_strategies(
    db_url: str,
    iddocente: int,
    user_id: str = "",
    role: str = "docente",
    institution_id: str = "default",
    period_id: Optional[int] = None,
):
    actor = resolve_actor(user_id or str(iddocente), role, institution_id)
    assert_can_read_teacher(actor, iddocente)
    with session(db_url) as db:
        return strategy_report(
            db, iddocente=iddocente,
            institution_id=actor.institution_id, period_id=period_id,
        )


# ============================== analysis ==============================

@router.post("/analysis/activity")
def activity_analysis(payload: AnalysisRequest):
    actor = _actor(payload)
    assert_can_read_teacher(actor, payload.iddocente)
    with session(payload.db_url) as db:
        return analyze_activity(
            db,
            iddocente=payload.iddocente,
            actividad=payload.actividad,
            asignatura=payload.asignatura,
            period_id=payload.period_id,
            low_threshold=payload.low_threshold,
        )


@router.post("/analysis/period")
def analysis_period(payload: PeriodAnalysisRequest):
    actor = _actor(payload)
    assert_can_read_teacher(actor, payload.iddocente)
    with session(payload.db_url) as db:
        return period_analysis(
            db,
            iddocente=payload.iddocente,
            period_id=payload.period_id,
            low_threshold=payload.low_threshold,
        )


@router.post("/analysis/feedback")
def analysis_feedback(payload: FeedbackRequest):
    actor = _actor(payload)
    assert_can_read_teacher(actor, payload.iddocente)
    with session(payload.db_url) as db:
        result = analyze_activity(
            db,
            iddocente=payload.iddocente,
            actividad=payload.actividad,
            asignatura=payload.asignatura,
            period_id=payload.period_id,
            low_threshold=payload.low_threshold,
        )
        return feedback_draft(result)


# ============================== planning ==============================

@router.post("/planning/activity")
def planning_activity(db_url: str, payload: ActivityPlanCreate):
    actor = _actor(payload)
    assert_can_write(actor)
    assert_can_read_teacher(actor, payload.iddocente)
    with session(db_url) as db:
        try:
            return create_activity_plan(
                db,
                iddocente=payload.iddocente,
                institution_id=actor.institution_id,
                asignatura=payload.asignatura,
                grado=payload.grado,
                competencia=payload.competencia,
                tema=payload.tema,
                duration_min=payload.duration_min,
                instrument=payload.instrument,
                description=payload.description,
                rubric=payload.rubric,
                approve=payload.approve,
                idempotency_key=payload.idempotency_key,
                actor=actor.user_id,
            )
        except ValueError as e:
            raise _bad(e) from e


@router.post("/planning/activity/commit")
def planning_activity_commit(db_url: str, payload: ActivityPlanCreate):
    actor = _actor(payload)
    assert_can_write(actor)
    assert_can_read_teacher(actor, payload.iddocente)
    with session(db_url) as db:
        try:
            return create_activity_plan(
                db,
                iddocente=payload.iddocente,
                institution_id=actor.institution_id,
                asignatura=payload.asignatura,
                grado=payload.grado,
                competencia=payload.competencia,
                tema=payload.tema,
                duration_min=payload.duration_min,
                instrument=payload.instrument,
                description=payload.description,
                rubric=payload.rubric,
                approve=payload.approve,
                idempotency_key=payload.idempotency_key,
                actor=actor.user_id,
            )
        except ValueError as e:
            raise _bad(e) from e


@router.get("/planning/activities")
def planning_list(db_url: str, iddocente: int, institution_id: str = "default"):
    with session(db_url) as db:
        return {"plans": list_plans(db, iddocente=iddocente, institution_id=institution_id)}


# ============================== PDM ==============================

@router.post("/pdm")
def pdm_create(db_url: str, payload: PdmCreate):
    actor = _actor(payload)
    assert_can_write(actor)
    assert_can_read_teacher(actor, payload.iddocente)
    with session(db_url) as db:
        try:
            return create_pdm(
                db,
                iddocente=payload.iddocente,
                institution_id=actor.institution_id,
                student_ref=payload.student_ref,
                competencia=payload.competencia,
                objective=payload.objective,
                activities=payload.activities,
                evidence_expected=payload.evidence_expected,
                approve=payload.approve,
                idempotency_key=payload.idempotency_key,
                actor=actor.user_id,
            )
        except ValueError as e:
            raise _bad(e) from e


@router.get("/pdm")
def pdm_list(db_url: str, iddocente: int, institution_id: str = "default"):
    with session(db_url) as db:
        return {"pdms": list_pdm(db, iddocente=iddocente, institution_id=institution_id)}


@router.patch("/pdm/{pdm_id}")
def pdm_update(pdm_id: int, db_url: str, payload: PdmUpdate):
    actor = _actor(payload)
    assert_can_write(actor)
    with session(db_url) as db:
        pdm = db.get(PdmPlan, pdm_id)
        if pdm is None or pdm.institution_id != actor.institution_id:
            raise HTTPException(status_code=404, detail="PDM no encontrado")
        assert_can_read_teacher(actor, pdm.iddocente)
        try:
            return update_pdm_status(
                db, pdm=pdm, status=payload.status, approve=payload.approve,
                note=payload.note, actor=actor.user_id,
            )
        except ValueError as e:
            raise _bad(e) from e


# ============================== templates ==============================

@router.post("/templates/upload")
async def template_upload(
    db_url: str = Form(...),
    name: str = Form(...),
    user_id: str = Form(""),
    role: str = Form("docente"),
    institution_id: str = Form("default"),
    doc_type: str = Form("documento"),
    is_institutional: bool = Form(False),
    version: Optional[int] = Form(None),
    file: UploadFile = File(...),
):
    actor = resolve_actor(user_id, role, institution_id)
    if is_institutional:
        assert_can_publish_institutional(actor)
    else:
        assert_can_write(actor)
    raw = await file.read()
    try:
        with session(db_url) as db:
            return add_template(
                db,
                institution_id=actor.institution_id,
                name=name,
                filename=file.filename or name,
                content=raw,
                doc_type=doc_type,
                is_institutional=is_institutional,
                owner_id=actor.user_id,
                version=version,
            )
    except ValueError as e:
        raise _bad(e) from e


@router.get("/templates")
def templates_list(db_url: str, institution_id: str = "default"):
    with session(db_url) as db:
        return {"templates": list_templates(db, institution_id)}


def _template_or_404(db, template_id: int, institution_id: str) -> InstitutionalTemplate:
    row = db.get(InstitutionalTemplate, template_id)
    if row is None or row.institution_id != institution_id:
        raise HTTPException(status_code=404, detail="Plantilla no encontrada")
    return row


@router.get("/templates/{template_id}/fields")
def template_fields(template_id: int, db_url: str, institution_id: str = "default"):
    with session(db_url) as db:
        row = _template_or_404(db, template_id, institution_id)
        return {
            "id": row.id,
            "name": row.name,
            "version": row.version,
            "filename": row.filename,
            "fields": extract_fields(row.filename, row.content),
        }


@router.post("/templates/{template_id}/fill")
def template_fill(template_id: int, db_url: str, payload: TemplateFillRequest):
    actor = _actor(payload)
    assert_can_write(actor)
    with session(db_url) as db:
        row = _template_or_404(db, template_id, actor.institution_id)
        try:
            result = fill_template(
                db, template=row, values=payload.values,
                output_name=payload.output_name,
            )
        except ValueError as e:
            raise _bad(e) from e
        response = {
            "filename": result["filename"],
            "format": result["format"],
            "content_base64": base64.b64encode(result["content"]).decode("ascii"),
            "size_bytes": len(result["content"]),
            "fields_applied": result["fields_applied"],
            "warnings": result["warnings"],
            "source_template": result["source_template"],
            "source_version": result["source_version"],
            "note": result["note"],
            "stored": None,
        }
        if payload.store:
            saved = store_generated(
                db,
                template_id=row.id,
                institution_id=actor.institution_id,
                owner_id=actor.user_id,
                filename=result["filename"],
                content=result["content"],
                fields=payload.values,
                status=payload.status,
                source_version=f"{row.name} v{row.version}",
            )
            response["stored"] = saved
        return response


@router.post("/templates/{template_id}/clean-copy")
def template_clean_copy(
    template_id: int,
    db_url: str,
    name: str = Form(...),
    user_id: str = Form(""),
    role: str = Form("docente"),
    institution_id: str = Form("default"),
):
    actor = resolve_actor(user_id, role, institution_id)
    with session(db_url) as db:
        row = _template_or_404(db, template_id, actor.institution_id)
        if row.is_institutional:
            assert_can_publish_institutional(actor)
        else:
            assert_can_write(actor)
        return add_template(
            db,
            institution_id=actor.institution_id,
            name=name,
            filename=row.filename,
            content=row.content,
            doc_type=row.doc_type,
            is_institutional=row.is_institutional,
            owner_id=actor.user_id,
        )


@router.get("/documents/{doc_id}/download")
def download_generated(doc_id: int, db_url: str, institution_id: str = "default"):
    from app.copilot.models import GeneratedDocument

    with session(db_url) as db:
        row = db.get(GeneratedDocument, doc_id)
        if row is None or row.institution_id != institution_id:
            raise HTTPException(status_code=404, detail="Documento no encontrado")
        return {
            "filename": row.filename,
            "status": row.status,
            "content_base64": base64.b64encode(row.content).decode("ascii"),
            "source_version": row.source_version,
        }


# ============================== reporting ==============================

@router.post("/reports/indicators")
def report_indicators(payload: IndicatorsRequest):
    actor = _actor(payload)
    assert_can_report(actor)
    target = payload.iddocente
    if target is None:
        target = int(actor.user_id) if actor.user_id.isdigit() else None
    if target is None:
        raise HTTPException(status_code=400, detail="iddocente es requerido para el alcance.")
    with session(payload.db_url) as db:
        return indicators(
            db,
            iddocente=target,
            institution_id=actor.institution_id,
            period_id=payload.period_id,
            low_threshold=payload.low_threshold,
            passing_threshold=payload.passing_threshold,
            grade=payload.grade,
        )


@router.post("/reports/coordination")
def report_coordination(payload: IndicatorsRequest):
    actor = _actor(payload)
    assert_can_report(actor)
    target = payload.iddocente
    if target is None:
        target = int(actor.user_id) if actor.user_id.isdigit() else None
    if target is None:
        raise HTTPException(status_code=400, detail="iddocente es requerido para el alcance.")
    from app.copilot.coordination import coordination_report

    with session(payload.db_url) as db:
        return coordination_report(
            db,
            iddocente=target,
            institution_id=actor.institution_id,
            period_id=payload.period_id,
        )


@router.post("/reports/accessibility")
def report_accessibility(payload: AccessibilityRequest):
    actor = _actor(payload)
    assert_can_write(actor)
    from app.copilot.coordination import accessibility_plan

    return accessibility_plan(
        student_ref=payload.student_ref, supports=payload.supports
    )


@router.post("/reports/snapshot")
def report_snapshot(payload: IndicatorsRequest):
    actor = _actor(payload)
    assert_can_report(actor)
    target = payload.iddocente
    if target is None:
        target = int(actor.user_id) if actor.user_id.isdigit() else None
    if target is None:
        raise HTTPException(status_code=400, detail="iddocente es requerido para el alcance.")
    from app.copilot.models import ReportSnapshot

    with session(payload.db_url) as db:
        data = indicators(
            db, iddocente=target, institution_id=actor.institution_id,
            period_id=payload.period_id, low_threshold=payload.low_threshold,
            passing_threshold=payload.passing_threshold, grade=payload.grade,
        )
        row = ReportSnapshot(
            institution_id=actor.institution_id,
            iddocente=target,
            period_id=payload.period_id,
            report_type="gestion",
            payload=data,
            created_by=actor.user_id,
        )
        db.add(row)
        db.flush()
        return {
            "id": row.id,
            "period_id": row.period_id,
            "created_at": row.created_at.isoformat() if row.created_at else None,
            "summary": {
                "low_level_pct": data["reprobation"]["nivel_bajo_corte"]["value_pct"],
                "annual_available": data["reprobation"]["reprobacion_anual"]["available"],
            },
        }


@router.get("/reports/snapshots")
def report_snapshots(
    db_url: str,
    institution_id: str = "default",
    iddocente: Optional[int] = None,
):
    from app.copilot.models import ReportSnapshot

    with session(db_url) as db:
        q = db.query(ReportSnapshot).filter(
            ReportSnapshot.institution_id == institution_id
        )
        if iddocente is not None:
            q = q.filter(ReportSnapshot.iddocente == iddocente)
        rows = q.order_by(ReportSnapshot.created_at.desc()).all()
        return {
            "snapshots": [
                {
                    "id": r.id,
                    "iddocente": r.iddocente,
                    "period_id": r.period_id,
                    "report_type": r.report_type,
                    "created_at": r.created_at.isoformat() if r.created_at else None,
                }
                for r in rows
            ]
        }


@router.post("/reports/package")
def report_package(payload: ReportPackageRequest):
    actor = _actor(payload)
    assert_can_report(actor)
    target = payload.iddocente
    if target is None:
        target = int(actor.user_id) if actor.user_id.isdigit() else None
    if target is None:
        raise HTTPException(status_code=400, detail="iddocente es requerido para el alcance.")
    with session(payload.db_url) as db:
        snapshot_payload = None
        if payload.snapshot_id is not None:
            from app.copilot.models import ReportSnapshot

            snap = db.get(ReportSnapshot, payload.snapshot_id)
            if snap is None or snap.institution_id != actor.institution_id:
                raise HTTPException(status_code=404, detail="Corte no encontrado")
            snapshot_payload = snap.payload
        result = prepare_package(
            db,
            iddocente=target,
            period_id=payload.period_id,
            period_label=payload.period_label,
            report_type=payload.report_type,
            snapshot_payload=snapshot_payload,
            snapshot_id=payload.snapshot_id,
        )
        return {
            "filename": result["filename"],
            "status": result["status"],
            "summary": result["summary"],
            "note": result["note"],
            "size_bytes": len(result["content"]),
            "content_base64": base64.b64encode(result["content"]).decode("ascii"),
        }


@router.post("/reports/radicado")
def report_radicado(db_url: str, payload: RadicadoCreate):
    actor = _actor(payload)
    assert_can_report(actor)
    with session(db_url) as db:
        try:
            return register_radicado(
                db,
                institution_id=actor.institution_id,
                report_type=payload.report_type,
                period_label=payload.period_label,
                radicado_number=payload.radicado_number,
                filename=payload.filename,
                evidence=payload.evidence,
                actor=actor.user_id,
            )
        except ValueError as e:
            raise _bad(e) from e


@router.get("/reports/dashboard")
def reports_dashboard(
    db_url: str,
    iddocente: int,
    institution_id: str = "default",
    period_id: Optional[int] = None,
    user_id: str = "",
    role: str = "docente",
):
    actor = resolve_actor(user_id or str(iddocente), role, institution_id)
    assert_can_read_teacher(actor, iddocente)
    with session(db_url) as db:
        return dashboard(
            db,
            iddocente=iddocente,
            institution_id=actor.institution_id,
            period_id=period_id,
        )


# ============================== notifications ==============================

@router.post("/notifications")
def notification_create(db_url: str, payload: NotificationDraftCreate):
    actor = _actor(payload)
    assert_can_write(actor)
    assert_can_read_teacher(actor, payload.iddocente)
    with session(db_url) as db:
        return create_notification_draft(
            db,
            iddocente=payload.iddocente,
            institution_id=actor.institution_id,
            channel=payload.channel,
            recipients=payload.recipients,
            body=payload.body,
        )


@router.post("/notifications/commit")
def notification_commit(db_url: str, payload: NotificationDraftCreate):
    actor = _actor(payload)
    assert_can_write(actor)
    assert_can_read_teacher(actor, payload.iddocente)
    with session(db_url) as db:
        return create_notification_draft(
            db,
            iddocente=payload.iddocente,
            institution_id=actor.institution_id,
            channel=payload.channel,
            recipients=payload.recipients,
            body=payload.body,
        )


@router.patch("/notifications/{notification_id}")
def notification_update(notification_id: int, db_url: str, payload: NotificationDraftUpdate):
    actor = _actor(payload)
    assert_can_write(actor)
    with session(db_url) as db:
        row = db.get(NotificationDraft, notification_id)
        if row is None or row.institution_id != actor.institution_id:
            raise HTTPException(status_code=404, detail="Borrador no encontrado")
        assert_can_read_teacher(actor, row.iddocente)
        try:
            return finalize_notification(
                db, row, approve=payload.approve,
                verified_sent=payload.verified_sent, evidence=payload.evidence,
            )
        except ValueError as e:
            raise _bad(e) from e


@router.get("/students/followup")
async def student_followup(
    db_url: str,
    iddocente: int,
    name: str,
    user_id: str = "",
    role: str = "docente",
    institution_id: str = "default",
):
    actor = resolve_actor(user_id or str(iddocente), role, institution_id)
    assert_can_read_teacher(actor, iddocente)
    from app.services.teacher_context_service import get_student_detail_for_teacher

    result = await get_student_detail_for_teacher(iddocente, db_url, name)
    return {
        "student": result.get("meta", {}).get("estudiante"),
        "results": result.get("result", []),
        "meta": result.get("meta", {}),
        "note": (
            "Solo se muestran registros autorizados para el alcance del rol; "
            "no se infieren diagnósticos."
        ),
    }


# ============================== agent (guided) ==============================

def _openai_client():
    import os

    from openai import OpenAI

    key = os.environ.get("API_KEY") or os.environ.get("OPENAI_API_KEY")
    if not key:
        raise HTTPException(
            status_code=503, detail="Falta la clave de OpenAI para el modo agente."
        )
    return OpenAI(api_key=key)


@router.post("/agent/start")
async def agent_start(payload: AgentStartRequest):
    actor = _actor(payload)
    assert_can_read_teacher(actor, payload.iddocente)
    from app.copilot import agent as copilot_agent

    return await copilot_agent.start_session(
        client=_openai_client(),
        db_url=payload.db_url,
        iddocente=payload.iddocente,
        institution_id=actor.institution_id,
        period_id=payload.period_id,
        role=actor.role,
    )


@router.post("/agent/chat")
async def agent_chat(payload: AgentChatRequest):
    actor = _actor(payload)
    assert_can_read_teacher(actor, payload.iddocente)
    from app.copilot import agent as copilot_agent

    return await copilot_agent.run_turn(
        client=_openai_client(),
        db_url=payload.db_url,
        iddocente=payload.iddocente,
        institution_id=actor.institution_id,
        message=payload.message,
        history=payload.conversation_history,
        period_id=payload.period_id,
        role=actor.role,
        refresh_recommendations=payload.refresh_recommendations,
        conversation_id=payload.conversation_id,
    )


@router.get("/agent/tools")
def agent_tools():
    from app.copilot import agent as copilot_agent

    return {"tools": copilot_agent.COPILOT_TOOL_DEFINITIONS}


@router.get("/agent/capabilities")
def agent_capabilities():
    from app.copilot import agent as copilot_agent

    return {"capabilities": copilot_agent.CAPABILITY_CATALOG}


@router.get("/health")
def copilot_health():
    return {
        "status": "operational",
        "service": "MariAI Copilot",
        "modules": [
            "institutional_context",
            "sie_rules",
            "proactive",
            "curriculum",
            "analysis",
            "planning",
            "pdm",
            "templates",
            "reports",
        ],
    }
