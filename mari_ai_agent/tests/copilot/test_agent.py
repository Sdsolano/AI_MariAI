from __future__ import annotations

import pytest

from types import SimpleNamespace

TEACHER = 37
PERIOD = 47


class _FakeCompletions:
    def __init__(self, script):
        self.script = list(script)
        self.requests = []

    def create(self, **kwargs):
        self.requests.append(kwargs)
        item = self.script.pop(0)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(**item))]
        )


class FakeClient:
    def __init__(self, script):
        self.completions = _FakeCompletions(script)
        self.chat = SimpleNamespace(completions=self.completions)


def _doc(client, institution, db_url, doc_type, name, meta):
    return client.post(
        "/api/v1/copilot/institutional/documents",
        json={
            "db_url": db_url, "user_id": "1", "role": "admin",
            "institution_id": institution, "doc_type": doc_type,
            "name": name, "content": "x", "meta": meta,
        },
    )


def _malla(client, institution, db_url):
    return _doc(client, institution, db_url, "malla", "Malla", {
        "topics": [{"tema": "Actividad de ejemplo", "competencia": "Creatividad"}]
    })


def test_agent_tools_are_grounded_and_approval_gated(client, institution, db_url):
    from app.copilot import agent

    assert _malla(client, institution, db_url).status_code == 200

    cov = agent.execute_tool(
        "get_curriculum_coverage", {},
        db_url=db_url, iddocente=TEACHER, institution_id=institution,
        period_id=PERIOD, role="docente", user_message="muéstrame la malla",
    )
    assert cov["available"] is True
    assert cov["topics"][0]["tema"] == "Actividad de ejemplo"

    preview = agent.execute_tool(
        "prepare_activity_plan",
        {"tema": "Sistemas 2x2", "competencia": "Resolver problemas", "approve": True},
        db_url=db_url, iddocente=TEACHER, institution_id=institution,
        period_id=PERIOD, role="docente", user_message="prepárame una actividad",
    )
    assert preview["persisted"] is False
    assert preview["approval_required"] is True
    assert preview["proposed_args"]["tema"] == "Sistemas 2x2"

    conv = "agent-approval"
    agent.save_pending_action(
        db_url=db_url, institution_id=institution, iddocente=TEACHER,
        conversation_id=conv, tool="prepare_activity_plan",
        args=preview["proposed_args"],
    )
    not_yet = agent.resolve_pending(
        db_url=db_url, institution_id=institution, iddocente=TEACHER,
        conversation_id=conv, message="muéstrame otra vez la propuesta",
        actor=str(TEACHER),
    )
    assert not_yet is None
    executed = agent.resolve_pending(
        db_url=db_url, institution_id=institution, iddocente=TEACHER,
        conversation_id=conv, message="sí, créala", actor=str(TEACHER),
    )
    assert executed["kind"] == "executed"
    assert executed["result"]["persisted"] is True
    assert executed["result"]["status"] == "aprobada"

    pdm_preview = agent.execute_tool(
        "prepare_pdm",
        {"student_ref": "EST-1", "competencia": "Sistemas 2x2", "approve": True},
        db_url=db_url, iddocente=TEACHER, institution_id=institution,
        period_id=PERIOD, role="docente", user_message="prepara el plan",
    )
    assert pdm_preview["persisted"] is False
    assert pdm_preview["approval_required"] is True

    # Coordination report is role-gated inside the agent.
    teacher_report = agent.execute_tool(
        "get_coordination_report", {},
        db_url=db_url, iddocente=TEACHER, institution_id=institution,
        period_id=PERIOD, role="docente", user_message="reporte",
    )
    assert "error" not in teacher_report
    assert teacher_report.get("scope_note")
    assert "permanence" not in teacher_report


def test_agent_start_grounds_opening_in_evidence(client, institution, db_url):
    import asyncio
    from datetime import date, timedelta

    from app.copilot import agent

    deadline = (date.today() + timedelta(days=3)).isoformat()
    assert _doc(client, institution, db_url, "calendario", "Calendario", {
        "cortes": [{"label": "Cierre Periodo 3", "date": deadline, "type": "cierre"}]
    }).status_code == 200

    result = asyncio.run(
        agent.start_session(
            client=None, db_url=db_url, iddocente=TEACHER,
            institution_id=institution, period_id=PERIOD, role="docente",
        )
    )
    # The opening is deterministic and must include every section.
    assert "**Estudiantes en riesgo**" in result["message"]
    assert "**Notas individuales bajas**" in result["message"]
    assert "**Días con muchas actividades**" in result["message"]
    assert "**Análisis del último periodo vigente" in result["message"]
    assert "**Contexto institucional**" in result["message"]
    assert "**Alertas de notas**" in result["message"]
    assert "**Alertas por materia" in result["message"]
    assert "**Alertas importantes**" in result["message"]
    assert "**Opciones**" in result["message"]
    assert "#prompt=" in result["message"]
    assert result["message"].count("#prompt=") >= 8
    assert result["options"]
    assert set(result["sections"]) >= {
        "estudiantes_en_riesgo", "notas_bajas", "dias_sobrecarga",
        "periodo_vigente", "alertas", "propuesta",
        "help_items", "activity_cards",
    }
    assert result["sections"]["help_items"]
    assert result["sections"]["activity_cards"]


def test_agent_turn_calls_tool_and_grounds_answer(client, institution, db_url):
    import asyncio

    from app.copilot import agent

    assert _malla(client, institution, db_url).status_code == 200

    fake = FakeClient([
        {
            "content": "",
            "tool_calls": [
                SimpleNamespace(
                    id="call_1",
                    function=SimpleNamespace(
                        name="get_curriculum_coverage", arguments="{}"
                    ),
                )
            ],
        },
        {
            "content": (
                "Según la malla, el tema 'Actividad de ejemplo' ya tiene evidencia "
                "de evaluación; el otro tema requiere confirmación.\n"
                "Opciones: Confirmar tema · Organizar secuencia · Ver evidencias"
            ),
            "tool_calls": None,
        },
    ])
    result = asyncio.run(
        agent.run_turn(
            client=fake, db_url=db_url, iddocente=TEACHER,
            institution_id=institution, message="¿Cómo va la malla?",
            period_id=PERIOD, role="docente", refresh_recommendations=False,
        )
    )
    assert "get_curriculum_coverage" in result["function_calls_made"]
    assert result["evidence"][0]["tool"] == "get_curriculum_coverage"
    assert result["evidence"][0]["result"]["available"] is True
    assert result["options"][0] == "Confirmar tema"
    # The tool result was fed back to the model.
    tool_messages = [
        m for m in fake.completions.requests[1]["messages"] if m.get("role") == "tool"
    ]
    assert tool_messages and "Actividad de ejemplo" in tool_messages[0]["content"]


def test_teacher_chat_injects_context_and_copilot_tools(
    client, institution, db_url, monkeypatch
):
    from datetime import date, timedelta

    from app.api.v1.endpoints import teacher_chat

    _doc(client, institution, db_url, "calendario", "Calendario", {
        "cortes": [
            {"label": "Cierre Periodo 3",
             "date": (date.today() + timedelta(days=3)).isoformat(),
             "type": "cierre"}
        ]
    })
    fake = FakeClient([{
        "content": "He notado que no hay pendientes urgentes.\nOpciones: Revisar malla · Analizar · Más tarde",
        "tool_calls": None,
    }])
    monkeypatch.setattr(teacher_chat, "client", fake)

    r = client.post(
        "/api/v1/chat/teacher/",
        json={
            "user_id": str(TEACHER),
            "message": "¿Qué debería atender hoy según el contexto?",
            "db_url": db_url,
            "conversation_id": f"agent-{institution}",
            "context": {"institution_id": institution, "period_id": PERIOD},
        },
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["options"] == ["Revisar malla", "Analizar", "Más tarde"]

    request_kwargs = fake.completions.requests[0]
    system_text = " ".join(
        m["content"] for m in request_kwargs["messages"] if m.get("role") == "system"
    )
    assert "CONTEXTO_AGENTE" in system_text
    assert "PRIORIDAD_ACTUAL" in system_text
    tool_names = {t["function"]["name"] for t in request_kwargs["tools"]}
    assert "get_curriculum_coverage" in tool_names
    assert "verify_sie_rules" in tool_names


def test_teacher_chat_confirmation_executes_the_previewed_action(
    client, institution, db_url, monkeypatch
):
    from app.api.v1.endpoints import teacher_chat

    fake = FakeClient([
        {
            "content": "",
            "tool_calls": [
                SimpleNamespace(
                    id="call_plan",
                    function=SimpleNamespace(
                        name="prepare_activity_plan",
                        arguments=(
                            '{"tema":"Sistemas 2x2","competencia":"Resolver problemas",'
                            '"grado":"9A","asignatura":"Matemáticas","duration_min":40}'
                        ),
                    ),
                )
            ],
        },
        {
            "content": (
                "Te preparé la actividad como vista previa. ¿La creo?\n"
                "Opciones: Crear · Ajustar · Cancelar"
            ),
            "tool_calls": None,
        },
    ])
    monkeypatch.setattr(teacher_chat, "client", fake)
    conv = f"confirm-{institution}"
    base = {
        "user_id": str(TEACHER),
        "db_url": db_url,
        "conversation_id": conv,
        "context": {"institution_id": institution, "period_id": PERIOD},
    }
    first = client.post(
        "/api/v1/chat/teacher/",
        json={**base, "message": "Prepárame una guía de Sistemas 2x2 para 9A"},
    )
    assert first.status_code == 200, first.text
    assert "prepare_activity_plan" in (first.json()["function_calls_made"] or [])

    assert len(fake.completions.requests) == 2
    second = client.post(
        "/api/v1/chat/teacher/",
        json={**base, "message": "Sí, créala"},
    )
    assert second.status_code == 200, second.text
    assert "creé la actividad" in second.json()["response"].lower()
    # No extra LLM call: the confirmed preview was executed deterministically.
    assert len(fake.completions.requests) == 2

    plans = client.get(
        "/api/v1/copilot/planning/activities",
        params={"db_url": db_url, "iddocente": TEACHER,
                "institution_id": institution},
    ).json()["plans"]
    assert any(p["tema"] == "Sistemas 2x2" and p["status"] == "aprobada" for p in plans)


def test_proactive_and_guided_endpoints_expose_agent(client, institution, db_url, monkeypatch):
    from app.api.v1.endpoints import copilot as copilot_endpoint

    fake = FakeClient([
        {
            "content": "He notado pendientes.\nOpciones: Ver planilla · Preparar guía · Más tarde",
            "tool_calls": None,
        },
        {
            "content": "Puedo revisar la malla contigo. ¿Empezamos?\nOpciones: Ver malla · Analizar · Más tarde",
            "tool_calls": None,
        },
    ])
    monkeypatch.setattr(copilot_endpoint, "_openai_client", lambda: fake)

    start = client.post(
        "/api/v1/copilot/agent/start",
        json={
            "user_id": str(TEACHER), "role": "docente",
            "institution_id": institution, "iddocente": TEACHER,
            "db_url": db_url, "period_id": PERIOD,
        },
    )
    assert start.status_code == 200, start.text
    assert start.json()["options"]

    chat = client.post(
        "/api/v1/copilot/agent/chat",
        json={
            "user_id": str(TEACHER), "role": "docente",
            "institution_id": institution, "iddocente": TEACHER,
            "db_url": db_url, "period_id": PERIOD,
            "message": "¿Qué reviso primero?",
        },
    )
    assert chat.status_code == 200, chat.text
    assert chat.json()["response"]

    tools = client.get("/api/v1/copilot/agent/tools")
    assert tools.status_code == 200
    names = {t["name"] for t in tools.json()["tools"]}
    assert {"get_curriculum_coverage", "verify_sie_rules", "prepare_pdm"} <= names


@pytest.mark.parametrize(
    "message,expected_tool",
    [
        ("¿Qué variedad de estrategias de evaluación tengo?", "get_strategy_report"),
        ("¿Qué competencias muestran dificultad recurrente?", "get_competency_gaps"),
        ("Compara la evolución de los últimos periodos", "compare_periods"),
        ("¿Qué documentos institucionales tengo cargados?", "get_institutional_context"),
        ("¿Hay días con varias evaluaciones para un mismo grupo?", "get_proactive_recommendations"),
        ("Analiza el último periodo vigente", "analyze_period"),
        ("¿Cómo va la malla curricular?", "get_curriculum_coverage"),
        ("Detalle de cada materia", "get_subject_summary"),
        ("¿Cuáles son las actividades con reprobados y metodologías?", "get_learning_alerts"),
        ("Prepara un plan de mejoramiento para JOAN analizando en qué materias le va mal", "prepare_student_pdm"),
        ("Prepara material de apoyo para las actividades con estudiantes de bajo rendimiento", "prepare_support_material"),
        ("Revisa las reglas de evaluación del SIE", "get_sie_rules"),
        ("¿Esta actividad se alinea con el PEI?", "align_with_pei"),
        ("Analiza los resultados de la actividad «Actividad de ejemplo»", "analyze_activity"),
        ("¿Cómo está la reprobación y el nivel bajo en mi alcance?", "get_coordination_report"),
        ("¿Cómo están la convivencia y la asistencia?", "get_coordination_report"),
        ("¿Qué acompañamiento docente se requiere?", "get_coordination_report"),
        ("¿Hay mejoras sostenidas que se puedan reconocer?", "get_coordination_report"),
        ("¿Cómo está la calidad de los registros?", "get_coordination_report"),
    ],
)
def test_main_interaction_routes_brief_capabilities(
    client, institution, db_url, monkeypatch, message, expected_tool
):
    from app.api.v1.endpoints import teacher_chat

    fake = FakeClient([{"content": "Listo.", "tool_calls": None}])
    monkeypatch.setattr(teacher_chat, "client", fake)
    r = client.post(
        "/api/v1/chat/teacher/",
        json={
            "user_id": str(TEACHER),
            "message": message,
            "db_url": db_url,
            "conversation_id": f"route-{expected_tool}-{institution}",
            "context": {"institution_id": institution, "period_id": PERIOD},
        },
    )
    assert r.status_code == 200, r.text
    tool_choice = fake.completions.requests[0].get("tool_choice")
    assert tool_choice and tool_choice.get("function", {}).get("name") == expected_tool


def test_prepare_student_pdm_and_support_material(db_url, institution):
    from app.copilot import agent

    pdm = agent.execute_tool(
        "prepare_student_pdm",
        {"student_ref": "ABRAHAN DE JESUS ALVAREZ VELAIDES"},
        db_url=db_url,
        iddocente=TEACHER,
        institution_id=institution,
        period_id=PERIOD,
        role="docente",
        user_message="prepara un plan de mejoramiento para ABRAHAN DE JESUS ALVAREZ VELAIDES",
    )
    assert "error" not in pdm, pdm
    assert pdm.get("preview") is True
    assert pdm.get("analysis", {}).get("subjects")
    assert pdm.get("proposed_args", {}).get("student_ref")

    material = agent.execute_tool(
        "prepare_support_material",
        {},
        db_url=db_url,
        iddocente=TEACHER,
        institution_id=institution,
        period_id=PERIOD,
        role="docente",
        user_message="prepara material de apoyo para bajo rendimiento",
    )
    assert "error" not in material, material
    assert material.get("activities")
    assert material.get("content_base64")
    assert material.get("mime_type") == "application/pdf"
    assert material.get("activity_cards")
    assert material["activity_cards"][0]["steps"]

    target = material["activity_cards"][0]
    one = agent.execute_tool(
        "prepare_support_material",
        {"actividad": target["actividad"], "asignatura": target["asignatura"]},
        db_url=db_url,
        iddocente=TEACHER,
        institution_id=institution,
        period_id=PERIOD,
        role="docente",
        user_message=(
            f"prepara material para la actividad {target['actividad']} "
            f"de {target['asignatura']}"
        ),
    )
    assert one.get("activity_cards")
    assert all(
        target["actividad"].lower() in (c.get("actividad") or "").lower()
        for c in one["activity_cards"]
    )


def test_institutional_help_contains_brief_sections(db_url, institution):
    from app.copilot import agent
    from app.copilot.db import session

    with session(db_url) as db:
        result = agent.build_institutional_help(
            db, iddocente=TEACHER, institution_id=institution,
            period_id=PERIOD,
        )
    assert "Ayuda institucional" in result["message"]
    assert set(result["sections"]) >= {
        "periodo", "proximo_corte", "malla", "sie", "pei",
        "actividad_critica", "plantillas",
    }
    assert result["options"]
