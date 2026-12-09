from __future__ import annotations

TEACHER = 37
PERIOD = 47


def _indicators(client, institution, db_url, role="coordinacion", period=PERIOD):
    return client.post(
        "/api/v1/copilot/reports/indicators",
        json={
            "user_id": str(TEACHER), "role": role,
            "institution_id": institution, "iddocente": TEACHER,
            "db_url": db_url, "period_id": period,
        },
    )


def test_indicators_expose_formulas_and_do_not_equate_concepts(client, institution, db_url):
    r = _indicators(client, institution, db_url)
    assert r.status_code == 200
    body = r.json()
    repro = body["reprobation"]
    assert set(repro) >= {
        "nivel_bajo_corte", "no_aprobacion_asignatura",
        "reprobacion_anual", "recuperacion_mejora",
    }

    low = repro["nivel_bajo_corte"]
    assert low["provisional"] is True
    assert "fórmula" in low["formula"] or "formula" in low["formula"] or "/" in low["formula"]
    if low["denominator"]:
        assert abs(low["value_pct"] - low["numerator"] / low["denominator"] * 100) < 0.01

    # Period 4 is not definitive in the fixture: subject failure is provisional.
    failure = repro["no_aprobacion_asignatura"]
    assert failure["closed"] is False
    assert failure["available"] is False
    assert failure["provisional"] is True

    annual = repro["reprobacion_anual"]
    assert annual["available"] is False
    assert annual["status"] == "no_evaluable"
    assert "decisiones" in annual["reason"].lower()

    assert body["strategies"]["total_actividades"] >= 0
    assert "convivencia" in body
    assert body["convivencia"]["available"] in (True, False)
    assert "permanence" in body
    assert "attendance" in body
    assert body["warnings"]


def test_reporting_requires_institutional_role(client, institution, db_url):
    assert _indicators(client, institution, db_url, role="docente").status_code == 403


def test_package_does_not_claim_sending(client, institution, db_url):
    r = client.post(
        "/api/v1/copilot/reports/package",
        json={
            "user_id": str(TEACHER), "role": "rectoria",
            "institution_id": institution, "iddocente": TEACHER,
            "db_url": db_url, "period_id": PERIOD,
            "report_type": "secretaria",
        },
    )
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "preparado"
    assert body["content_base64"]
    assert body["size_bytes"] > 0
    assert "envío" in body["note"].lower() or "envio" in body["note"].lower()
    assert body["summary"]["annual_available"] is False


def test_cut_snapshot_is_reproducible(client, institution, db_url):
    snap = client.post(
        "/api/v1/copilot/reports/snapshot",
        json={
            "user_id": str(TEACHER), "role": "coordinacion",
            "institution_id": institution, "iddocente": TEACHER,
            "db_url": db_url, "period_id": PERIOD,
        },
    )
    assert snap.status_code == 200
    snap_id = snap.json()["id"]
    listed = client.get(
        "/api/v1/copilot/reports/snapshots",
        params={"db_url": db_url, "institution_id": institution, "iddocente": TEACHER},
    )
    assert listed.status_code == 200
    assert any(s["id"] == snap_id for s in listed.json()["snapshots"])

    package = client.post(
        "/api/v1/copilot/reports/package",
        json={
            "user_id": str(TEACHER), "role": "rectoria",
            "institution_id": institution, "iddocente": TEACHER,
            "db_url": db_url, "period_id": PERIOD,
            "report_type": "secretaria", "snapshot_id": snap_id,
        },
    )
    assert package.status_code == 200
    assert package.json()["summary"]["low_level_pct"] == snap.json()["summary"]["low_level_pct"]


def test_registrar_radicado_requires_number_and_is_auditable(client, institution, db_url):
    bad = client.post(
        "/api/v1/copilot/reports/radicado",
        params={"db_url": db_url},
        json={
            "user_id": str(TEACHER), "role": "rectoria",
            "institution_id": institution, "report_type": "secretaria",
            "period_label": "Periodo 3", "radicado_number": "",
            "filename": "reporte.zip", "evidence": {},
        },
    )
    assert bad.status_code == 400

    ok = client.post(
        "/api/v1/copilot/reports/radicado",
        params={"db_url": db_url},
        json={
            "user_id": str(TEACHER), "role": "rectoria",
            "institution_id": institution, "report_type": "secretaria",
            "period_label": "Periodo 3", "radicado_number": "RAD-1",
            "filename": "reporte.zip", "evidence": {"verified": True},
        },
    )
    assert ok.status_code == 200
    assert ok.json()["status"] == "radicado_registrado"


def test_notifications_require_approval_before_sent(client, institution, db_url):
    draft = client.post(
        "/api/v1/copilot/notifications",
        params={"db_url": db_url},
        json={
            "user_id": str(TEACHER), "role": "docente",
            "institution_id": institution, "iddocente": TEACHER,
            "channel": "correo", "recipients": [{"email": "a@b.com"}],
            "body": "Hola",
        },
    )
    assert draft.status_code == 200
    nid = draft.json()["id"]
    assert draft.json()["status"] == "borrador"

    sent = client.patch(
        f"/api/v1/copilot/notifications/{nid}",
        params={"db_url": db_url},
        json={"user_id": str(TEACHER), "role": "docente",
              "institution_id": institution,
              "approve": False, "verified_sent": True,
              "evidence": {"provider_message_id": "abc"}},
    )
    assert sent.status_code == 400

    no_evidence = client.patch(
        f"/api/v1/copilot/notifications/{nid}",
        params={"db_url": db_url},
        json={"user_id": str(TEACHER), "role": "docente",
              "institution_id": institution,
              "approve": True, "verified_sent": True},
    )
    assert no_evidence.status_code == 400

    approved = client.patch(
        f"/api/v1/copilot/notifications/{nid}",
        params={"db_url": db_url},
        json={"user_id": str(TEACHER), "role": "docente",
              "institution_id": institution,
              "approve": True, "verified_sent": True,
              "evidence": {"provider_message_id": "abc"}},
    )
    assert approved.status_code == 200
    assert approved.json()["status"] == "enviado_verificado"


def test_dashboard_returns_agenda_and_alerts(client, institution, db_url):
    client.post(
        "/api/v1/copilot/institutional/documents",
        json={
            "db_url": db_url, "user_id": "1", "role": "admin",
            "institution_id": institution, "doc_type": "poa", "name": "POA",
            "content": "poa",
            "meta": {"obligations": [
                {"label": "Enviar evidencias POA", "due": "2026-12-01",
                 "responsible": "Coordinación"}
            ]},
        },
    )
    r = client.get(
        "/api/v1/copilot/reports/dashboard",
        params={"db_url": db_url, "iddocente": TEACHER,
                "institution_id": institution, "period_id": PERIOD},
    )
    assert r.status_code == 200
    body = r.json()
    assert "recommendations" in body
    assert "agenda" in body
    assert "counts" in body
    assert body["obligations"][0]["label"] == "Enviar evidencias POA"
    assert "limits" in body


def test_student_followup_is_scoped_and_does_not_diagnose(client, institution, db_url):
    r = client.get(
        "/api/v1/copilot/students/followup",
        params={"db_url": db_url, "iddocente": TEACHER, "name": "JOAN",
                "user_id": str(TEACHER), "role": "docente",
                "institution_id": institution},
    )
    assert r.status_code == 200
    body = r.json()
    assert "results" in body
    assert "no se infieren diagnósticos" in body["note"].lower()

    forbidden = client.get(
        "/api/v1/copilot/students/followup",
        params={"db_url": db_url, "iddocente": 6, "name": "JOAN",
                "user_id": str(TEACHER), "role": "docente",
                "institution_id": institution},
    )
    assert forbidden.status_code == 403


def test_period_analysis_separates_risk_from_low_notes(db_url):
    from app.copilot.db import session
    from app.copilot.reporting import period_analysis

    with session(db_url) as db:
        result = period_analysis(db, iddocente=TEACHER, period_id=PERIOD)
    assert result["available"] is True
    assert result["period"]["id"] == PERIOD
    assert "at_risk" in result and "students" in result["at_risk"]
    assert "low_notes" in result
    assert result["at_risk"]["definition"].startswith("promedio")
    assert result["low_notes"]["definition"].startswith("nota individual")
    assert result["distribution"]
    assert result["subjects"]
    assert "estudiantes" in result["subjects"][0]
    assert "notas_validas" in result["subjects"][0]
    assert result["pending"]["count"] >= 0
    alerts = result["alertas_notas"]
    assert alerts["code"] == "alertas_notas"
    assert "faltan_notas" in alerts
    assert "bajo_rendimiento" in alerts
    assert "actividades_debiles" in alerts
    assert "rendimiento_bajo" in alerts
    assert "actividades_con_reprobados" in alerts
    assert "por_materia" in alerts
    assert alerts["por_materia"]


def test_period_comparison_returns_evolution(db_url):
    from app.copilot.db import session
    from app.copilot.reporting import period_comparison

    with session(db_url) as db:
        result = period_comparison(db, iddocente=TEACHER, last=4)
    assert result["code"] == "comparacion_periodos"
    assert isinstance(result["periods"], list)
    assert result["periods"]
    assert "promedio" in result["periods"][0]
    assert "trend" in result
