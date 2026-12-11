# FIX_D - S1-S8 + bugs visuales 4 y 5

## Hecho
- S1: `EduApp_Backend/.../chatbot/access/teacherAgentPath.js` (lista blanca + pathname debe empezar por `/api/v1/teacher-agent/`); el proxy responde 400 si no. Prueba: `npx babel-node scripts/test-teacher-agent-path.js` (7 ok / 18 rechazadas).
- S2/S3: `permissions.py` — llave exigida en todo `/api/v1/*` salvo health exacto; sin llave en producción -> 503 + error al arrancar (`check_internal_key_config` en `main.py`). Variable documentada en README de AI y Backend (docker-compose y k8s del repo están vacíos o sin servicio AI: no se tocaron). Backend: `internalKeyHeaders()` en postJson/postMultipart/requestJson/proxy (sin variable no se envía).
- S4/S5/S6/S8: `update_evidence` valida plan (mismo docente/institución), `reviewer` = actor autenticado, `plans/prepare` genérico + log, followup y `students_below_threshold` filtran matrículas inactivas.
- Bug 4: `class_prep.data_summary` (+ `draft.data_summary`), `verification.overall*` (pendiente_contrastar sin fuentes).
- Bug 5: rótulos/definiciones aditivos en `/day`, `/followup` (`en_riesgo_total`), `/evidence/panel` (`faltantes_resumen`). Ver CONTRATOS.md "Cambios P8 (final)".
- Tests: `tests/teacher_agent/test_security_p8.py` (11). `test_screens.py` ajustado (metricas ahora superconjunto). `pytest tests/teacher_agent`: todo en verde (63). chroma.sqlite3 restaurado.

## Pendiente / notas
- FE: usar `data_summary.note`, `verification.overall_label/detail`, `metricas.*.definition`, `faltantes_resumen`.
- Endpoints fuera de `/api/v1` (`/procesar-carpeta-dict/`, `/ask`) siguen sin llave (deuda).
- El proxy Node no se ejecutó con login real. El uvicorn :8000 sigue con código viejo (no reiniciado).
- Editado fuera de la lista: `app/copilot/repo.py`, `day_extras.py`, `evidence_panel.py`, endpoint `teacher_agent.py` (mínimo).
