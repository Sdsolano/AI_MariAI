from __future__ import annotations

import pytest

TEACHER = 37
PERIOD = 47


def _malla(client, institution, db_url):
    return client.post(
        "/api/v1/copilot/institutional/documents",
        json={
            "db_url": db_url,
            "user_id": "1",
            "role": "admin",
            "institution_id": institution,
            "doc_type": "malla",
            "name": "Malla 2026",
            "content": "malla",
            "meta": {"topics": [
                {"tema": "Actividad de ejemplo", "competencia": "Creatividad", "semana": "1"},
                {"tema": "Tema inexistente XYZ", "competencia": "Pensamiento crítico", "semana": "2"},
            ]},
        },
    )


def _coverage(client, institution, db_url):
    return client.post(
        "/api/v1/copilot/curriculum/coverage",
        json={
            "user_id": str(TEACHER), "role": "docente",
            "institution_id": institution, "iddocente": TEACHER,
            "db_url": db_url, "period_id": PERIOD,
        },
    )


def test_coverage_distinguishes_planned_taught_evaluated(client, institution, db_url):
    assert _malla(client, institution, db_url).status_code == 200
    r = _coverage(client, institution, db_url)
    assert r.status_code == 200
    body = r.json()
    assert body["available"] is True
    topics = {t["tema"]: t for t in body["topics"]}
    assert set(topics) == {"Actividad de ejemplo", "Tema inexistente XYZ"}

    # Planned is always true for a malla topic; taught requires confirmation.
    for topic in topics.values():
        assert topic["planeado"] is True
        assert topic["trabajado"] is None or topic["trabajado"] is True

    missing = topics["Tema inexistente XYZ"]
    assert missing["trabajado_confirmado"] is False
    assert missing["evaluado"] is False

    indicators = body["indicators"]
    assert indicators["avance_documentado"]["denominator"] == 2
    assert indicators["avance_documentado"]["numerator"] == 0

    # Teacher confirmation records execution evidence explicitly.
    confirm = client.post(
        "/api/v1/copilot/curriculum/confirm",
        params={"db_url": db_url},
        json={
            "user_id": str(TEACHER), "role": "docente",
            "institution_id": institution, "iddocente": TEACHER,
            "topic": "Tema inexistente XYZ", "stage": "trabajado",
            "evidence": "Sesión aplicada en clase",
        },
    )
    assert confirm.status_code == 200
    again = _coverage(client, institution, db_url).json()
    confirmed = {t["tema"]: t for t in again["topics"]}["Tema inexistente XYZ"]
    assert confirmed["trabajado_confirmado"] is True
    assert again["indicators"]["avance_documentado"]["numerator"] == 1


def test_coverage_without_malla_is_not_evaluable(client, institution, db_url):
    r = _coverage(client, institution, db_url)
    assert r.status_code == 200
    assert r.json()["available"] is False
    assert "malla" in r.json()["reason"].lower()


def test_strategy_report_and_classification(client, institution, db_url):
    assert _malla(client, institution, db_url).status_code == 200
    coverage = _coverage(client, institution, db_url).json()
    matching = next(t for t in coverage["topics"] if t["actividades"])
    act_id = matching["actividades"][0]["idactividad"]

    report = client.get(
        "/api/v1/copilot/curriculum/strategies",
        params={
            "db_url": db_url, "iddocente": TEACHER, "user_id": str(TEACHER),
            "role": "docente", "institution_id": institution, "period_id": PERIOD,
        },
    )
    assert report.status_code == 200
    body = report.json()
    assert body["total_actividades"] >= 1
    assert body["unclassified"] >= 1
    assert body["limitation"]

    classify = client.post(
        "/api/v1/copilot/curriculum/classify",
        params={"db_url": db_url},
        json={
            "user_id": str(TEACHER), "role": "docente",
            "institution_id": institution, "iddocente": TEACHER,
            "idactividad": act_id, "strategy": "proyecto",
            "instrument": "rúbrica", "competencia": "Creatividad",
        },
    )
    assert classify.status_code == 200
    again = client.get(
        "/api/v1/copilot/curriculum/strategies",
        params={
            "db_url": db_url, "iddocente": TEACHER, "user_id": str(TEACHER),
            "role": "docente", "institution_id": institution, "period_id": PERIOD,
        },
    ).json()
    confirmed = [a for a in again["activities"] if a["idactividad"] == act_id][0]
    assert confirmed["confirmed"] is True
    assert confirmed["strategy"] == "proyecto"
    assert "proyecto" in again["distribution"]


def test_activity_analysis_and_feedback(client, institution, db_url):
    r = client.post(
        "/api/v1/copilot/analysis/activity",
        json={
            "user_id": str(TEACHER), "role": "docente",
            "institution_id": institution, "iddocente": TEACHER, "db_url": db_url,
            "actividad": "Actividad de ejemplo", "period_id": PERIOD,
        },
    )
    assert r.status_code == 200
    body = r.json()
    if not body.get("available"):
        pytest.skip("No hay resultados válidos en la base de prueba para analizar.")
    stats = body["statistics"]
    assert stats["count"] == body["valid_records"]
    dist = body["distribution"]
    assert sum(dist.values()) == body["valid_records"]
    assert "limitation" in body
    assert body["note"]

    fb = client.post(
        "/api/v1/copilot/analysis/feedback",
        json={
            "user_id": str(TEACHER), "role": "docente",
            "institution_id": institution, "iddocente": TEACHER, "db_url": db_url,
            "actividad": "Actividad de ejemplo", "period_id": PERIOD,
        },
    )
    assert fb.status_code == 200
    assert fb.json()["available"] is True
    assert fb.json()["draft"]
