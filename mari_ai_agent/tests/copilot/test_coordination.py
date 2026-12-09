from __future__ import annotations

TEACHER = 10
PERIOD = 4


def _coordination(client, institution, db_url, role="coordinacion"):
    return client.post(
        "/api/v1/copilot/reports/coordination",
        json={
            "user_id": str(TEACHER), "role": role,
            "institution_id": institution, "iddocente": TEACHER,
            "db_url": db_url, "period_id": PERIOD,
        },
    )


def test_coordination_report_covers_all_requested_analyses(client, institution, db_url):
    r = _coordination(client, institution, db_url)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["variation"]["note"]
    assert isinstance(body["variation"]["comparisons"], list)
    assert isinstance(body["balance"]["findings"], list)
    assert "no se ajustan" in body["balance"]["note"].lower()
    assert isinstance(body["pdm_effectiveness"]["plans"], list)
    assert "causal" in body["pdm_effectiveness"]["note"].lower()
    assert isinstance(body["competency_gaps"]["competencies"], list)
    assert body["evaluation_load"]["coverage_partial"] in (True, False)
    assert body["teacher_support"]["needs"]
    assert "desempeño laboral" in body["teacher_support"]["note"].lower()
    assert isinstance(body["recognition"]["evolution"], list)
    assert "sin evidencia" in body["recognition"]["note"].lower()


def test_coordination_requires_role(client, institution, db_url):
    assert _coordination(client, institution, db_url, role="docente").status_code == 403


def test_accessibility_never_infers_supports(client, institution, db_url):
    empty = client.post(
        "/api/v1/copilot/reports/accessibility",
        json={
            "user_id": str(TEACHER), "role": "docente",
            "institution_id": institution, "student_ref": "EST-1",
            "supports": [],
        },
    )
    assert empty.status_code == 200
    assert empty.json()["available"] is False
    assert "No se infieren" in empty.json()["reason"]

    with_support = client.post(
        "/api/v1/copilot/reports/accessibility",
        json={
            "user_id": str(TEACHER), "role": "docente",
            "institution_id": institution, "student_ref": "EST-1",
            "supports": ["Instrucciones por pasos"],
        },
    )
    assert with_support.status_code == 200
    assert with_support.json()["available"] is True
    assert with_support.json()["checklist"][0]["support"] == "Instrucciones por pasos"
