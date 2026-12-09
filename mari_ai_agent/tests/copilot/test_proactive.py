from __future__ import annotations

TEACHER = 10
PERIOD = 4


def _calendar(client, institution, db_url, when, name="Calendario", version=None):
    payload = {
        "db_url": db_url,
        "user_id": "1",
        "role": "admin",
        "institution_id": institution,
        "doc_type": "calendario",
        "name": name,
        "content": "calendario",
        "meta": {"cortes": [
            {"label": "Cierre Periodo 3", "date": when, "type": "cierre"}
        ]},
    }
    if version is not None:
        payload["version"] = version
    return client.post("/api/v1/copilot/institutional/documents", json=payload)


def _proactive(client, institution, db_url, now="2026-11-08"):
    return client.post(
        "/api/v1/copilot/recommendations/proactive",
        json={
            "user_id": str(TEACHER),
            "role": "docente",
            "institution_id": institution,
            "iddocente": TEACHER,
            "db_url": db_url,
            "period_id": PERIOD,
            "now": now,
        },
    )


def _by_kind(body, kind):
    for rec in body["recommendations"]:
        if rec["kind"] == kind:
            return rec
    return None


def test_proactive_panel_dedup_traceability_and_reopen(client, institution, db_url):
    assert _calendar(client, institution, db_url, "2026-11-10").status_code == 200

    first = _proactive(client, institution, db_url)
    assert first.status_code == 200
    body = first.json()
    assert body["saved_this_call"] >= 1
    assert body["recommendations"], body

    deadline = _by_kind(body, "preinforme_proximo")
    assert deadline is not None
    assert deadline["source"] == "calendario"
    assert deadline["source_version"]
    assert deadline["evidence"]["days_left"] == 2
    for rec in body["recommendations"]:
        # traceability contract
        assert rec["source"]
        assert rec["reason"]
        assert rec["evidence"] is not None
        assert rec["status"] in {"nueva", "revisada", "en_gestion", "escalada"}

    # IDEMPOTENCY: a repeated call must not duplicate alerts.
    second = _proactive(client, institution, db_url)
    assert second.status_code == 200
    assert second.json()["saved_this_call"] == 0

    # Discard with a mandatory reason.
    rec_id = deadline["id"]
    discarded = client.patch(
        f"/api/v1/copilot/recommendations/{rec_id}",
        params={"db_url": db_url},
        json={
            "user_id": str(TEACHER), "role": "docente",
            "institution_id": institution, "status": "descartada",
        },
    )
    assert discarded.status_code == 400  # motivo requerido
    discarded = client.patch(
        f"/api/v1/copilot/recommendations/{rec_id}",
        params={"db_url": db_url},
        json={
            "user_id": str(TEACHER), "role": "docente",
            "institution_id": institution, "status": "descartada",
            "note": "Atendido por otro medio",
        },
    )
    assert discarded.status_code == 200
    assert discarded.json()["status"] == "descartada"

    # Same evidence does not reopen.
    same = _proactive(client, institution, db_url)
    assert same.json()["reopened_this_call"] == 0
    assert _by_kind(same.json(), "preinforme_proximo") is None

    # Changing the deadline is a relevant change: the alert reopens.
    assert _calendar(
        client, institution, db_url, "2026-11-12", version=2
    ).status_code == 200
    changed = _proactive(client, institution, db_url)
    assert changed.json()["reopened_this_call"] >= 1
    reopened = _by_kind(changed.json(), "preinforme_proximo")
    assert reopened is not None and reopened["status"] == "nueva"

    history = client.get(
        f"/api/v1/copilot/recommendations/{rec_id}/history",
        params={"db_url": db_url, "institution_id": institution},
    )
    assert history.status_code == 200
    statuses = [e["to_status"] for e in history.json()["events"]]
    assert "descartada" in statuses
    assert statuses[-1] == "nueva"


def test_proactive_invalid_transition_and_isolation(client, institution, db_url):
    assert _calendar(client, institution, db_url, "2026-11-10").status_code == 200
    body = _proactive(client, institution, db_url).json()
    rec_id = body["recommendations"][0]["id"]

    invalid = client.patch(
        f"/api/v1/copilot/recommendations/{rec_id}",
        params={"db_url": db_url},
        json={
            "user_id": str(TEACHER), "role": "docente",
            "institution_id": institution, "status": "superado",
        },
    )
    assert invalid.status_code == 400

    # The governance state machine includes "evidencia_recibida"; resolving
    # requires an explicit criterion/evidence.
    to_evidence = client.patch(
        f"/api/v1/copilot/recommendations/{rec_id}",
        params={"db_url": db_url},
        json={
            "user_id": str(TEACHER), "role": "docente",
            "institution_id": institution, "status": "evidencia_recibida",
        },
    )
    assert to_evidence.status_code == 200
    no_evidence = client.patch(
        f"/api/v1/copilot/recommendations/{rec_id}",
        params={"db_url": db_url},
        json={
            "user_id": str(TEACHER), "role": "docente",
            "institution_id": institution, "status": "resuelta",
        },
    )
    assert no_evidence.status_code == 400
    resolved = client.patch(
        f"/api/v1/copilot/recommendations/{rec_id}",
        params={"db_url": db_url},
        json={
            "user_id": str(TEACHER), "role": "docente",
            "institution_id": institution, "status": "resuelta",
            "note": "Se completaron los registros y se verificó el corte.",
        },
    )
    assert resolved.status_code == 200
    assert resolved.json()["status"] == "resuelta"

    forbidden = client.get(
        "/api/v1/copilot/recommendations",
        params={
            "db_url": db_url, "iddocente": 6, "user_id": str(TEACHER),
            "role": "docente", "institution_id": institution,
        },
    )
    assert forbidden.status_code == 403


def test_missing_calendar_reports_limit_not_fabricated_deadline(client, institution, db_url):
    body = _proactive(client, institution, db_url).json()
    assert _by_kind(body, "preinforme_proximo") is None
    assert any("calendario" in limit.lower() for limit in body["limits"])
