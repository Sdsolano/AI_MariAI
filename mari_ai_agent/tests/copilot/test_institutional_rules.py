from __future__ import annotations

import pytest


def _doc(client, institution, db_url, doc_type, name, content="x", meta=None, role="admin"):
    return client.post(
        "/api/v1/copilot/institutional/documents",
        json={
            "db_url": db_url,
            "user_id": "1",
            "role": role,
            "institution_id": institution,
            "doc_type": doc_type,
            "name": name,
            "content": content,
            "meta": meta or {},
        },
    )


def test_document_versioning_and_context(client, institution, db_url):
    assert _doc(client, institution, db_url, "malla", "Malla", meta={"topics": []}).status_code == 200
    v2 = _doc(client, institution, db_url, "malla", "Malla", content="v2")
    assert v2.status_code == 200
    assert v2.json()["version"] == 2

    ctx = client.get(
        "/api/v1/copilot/institutional/context",
        params={"db_url": db_url, "institution_id": institution},
    )
    assert ctx.status_code == 200
    body = ctx.json()
    assert "malla" in body["documents"]
    assert body["documents"]["malla"][0]["version"] == 2
    assert "sie" in body["missing_documents"]
    assert body["capabilities"]["malla_coverage"] is True
    assert body["capabilities"]["sie_verification"] is False


def test_institutional_publish_requires_authorized_role(client, institution, db_url):
    r = _doc(client, institution, db_url, "sie", "SIE", role="docente")
    assert r.status_code == 403


def test_rules_deterministic_verdicts_and_missing_rule(client, institution, db_url):
    r = client.post(
        "/api/v1/copilot/rules",
        params={"db_url": db_url},
        json={
            "user_id": "1",
            "role": "admin",
            "institution_id": institution,
            "code": "SIE-PESO",
            "name": "Ponderaciones suman 100",
            "scope": "grades",
            "condition": {"type": "sum_equals", "field": "porcentajes", "target": 100},
        },
    )
    assert r.status_code == 200

    ok = client.post(
        "/api/v1/copilot/rules/verify",
        params={"db_url": db_url},
        json={
            "user_id": "1",
            "role": "admin",
            "institution_id": institution,
            "scope": "grades",
            "payload": {"porcentajes": [40, 60]},
        },
    )
    assert ok.status_code == 200
    assert ok.json()["overall"] == "cumple"

    fail = client.post(
        "/api/v1/copilot/rules/verify",
        params={"db_url": db_url},
        json={
            "user_id": "1",
            "role": "admin",
            "institution_id": institution,
            "scope": "grades",
            "payload": {"porcentajes": [40, 50]},
        },
    )
    assert fail.json()["overall"] == "no_cumple"

    # No configured rule for this scope must never be reported as compliance.
    empty = client.post(
        "/api/v1/copilot/rules/verify",
        params={"db_url": db_url},
        json={
            "user_id": "1",
            "role": "admin",
            "institution_id": institution,
            "scope": "recovery",
            "payload": {},
        },
    )
    assert empty.json()["overall"] == "no_evaluable"

    # A declared rule that is not configured is not evaluable.
    missing = client.post(
        "/api/v1/copilot/rules/verify",
        params={"db_url": db_url},
        json={
            "user_id": "1",
            "role": "admin",
            "institution_id": institution,
            "scope": "grades",
            "payload": {"porcentajes": [100], "required_rule_codes": ["SIE-REC"]},
        },
    )
    assert missing.json()["overall"] == "no_evaluable"
    assert "SIE-REC" in missing.json()["missing_required_rules"]


def test_pei_alignment_matches_observable_criteria(client, institution, db_url):
    r = _doc(
        client, institution, db_url, "pei", "PEI",
        meta={"criteria": [
            {"code": "PEI-1", "text": "Reflexión y aplicación al contexto",
             "keywords": ["reflexion", "contexto", "aplicacion"]}
        ]},
    )
    assert r.status_code == 200
    align = client.post(
        "/api/v1/copilot/institutional/pei/alignment",
        params={"db_url": db_url},
        json={
            "user_id": "1",
            "role": "admin",
            "institution_id": institution,
            "activity_text": "Guía con reflexión y aplicación al contexto del estudiante",
        },
    )
    assert align.status_code == 200
    body = align.json()
    assert body["available"] is True
    assert body["review_required"] is True
    assert body["matches"][0]["code"] == "PEI-1"
