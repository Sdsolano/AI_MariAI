# FIX C (backend AI): H3, M1, M10, M4 (backend), M11, M12, M18 (fechas)

Estado: aplicado, sin commit. `pytest tests/teacher_agent` -> 52 passed (incluye `test_p8_pending.py`, 13 tests nuevos). Chroma restaurado.

Archivos: `app/teacher_agent/pending.py`, `followup.py`, `priorities.py`, `verification.py`, `day_extras.py` (solo `permanent_cards`, aditivo), `service.py` (ediciones puntuales), `app/copilot/repo.py` (solo `raise_errors=False` en `students_below_threshold` y `low_grade_summary`), `tests/teacher_agent/test_p8_pending.py`, y la sección "Cambios P8 (fix C...)" en `P1_AI/CONTRATOS.md`.

- H3: `_light_day_context` y `plan_selection_summary` (curso) usan `pending.pending_rows` + adaptador `by_activity`. Una sola consulta en `/day` (se reusa para la tarjeta, ya no se repite). Test compara /day, /followup, /plans/context y detalle con el docente 27 (2122 registros, 141 estudiantes).
- M1: `pending_count` para todos los candidatos; detalle truncado y documentado.
- M10: `raise_errors` en pending/repo; `errors`/`partial` en /day, /followup, /plans/*; cifras `null` en vez de 0; no se auto-cierran prioridades si falló su fuente.
- M11: alineación con hacer/descripcion/decir; warning si solo faltan actividades.
- M12: `descartada` reabre si empeora por identidad (`evidence.ids` / `result.closed_ids`).
- M18: `_proposed_slots` y `remind_at` en hora de Colombia (UTC-5 fijo).
- M4: `/day.records_updated_at`/`records_updated_label`; `due_kind` por prioridad; `registros_pendientes` usa la fecha de su actividad más antigua.

Para el agente FE (retrocompatible, pero conviene): usar `pending_count`/`registros_pendientes_count` en vez de `.length`; tratar `null` en `cards[].stats.*` y `errors`/`partial`; rotular `due_kind: "period_end"` como "Corte del periodo"; mostrar `records_updated_label`. El copy "Solo vuelve a aparecer si la situación empeora" ya es cierto para descartadas.

Pendiente fuera de alcance: `esperados` ya no se calcula en los items de registros_pendientes (el FE lo tolera: `item.esperados != null`); `reporting.py`/`proactive.py` del copilot aún usan `pending_by_activity` (otro modelo de conteo, no tocado).
