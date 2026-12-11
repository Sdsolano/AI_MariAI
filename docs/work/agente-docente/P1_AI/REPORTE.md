# Reporte P1 AI/Backend

## Hecho
- **A Robustez:** `resolve_pdf_fonts()` en `support_material_pdf_service.py` (Linux DejaVu/Liberation/Noto, Windows Arial/Calibri/Segoe, macOS, `PDF_FONT_DIR`, DejaVu de matplotlib, o Helvetica con texto saneado). Tests con docente dinámico (`tests/teacher_agent/_teacher.py`, env `TEST_TEACHER_ID`). Chat sin OpenAI degrada a respuesta con datos (`degraded:true`).
- **B Mi día:** prioridades nativas (`app/teacher_agent/priorities.py`): riesgo académico, registros pendientes, notas bajas, cierre de periodo, citas por confirmar, evidencias por revisar, más POA y alertas copilot. Máximo 3, orden por vencimiento, impacto y compromiso. Idempotentes (`dedup_key`); «ya lo resolví» y «no corresponde» no reaparecen (solo reabre `ya_lo_resolvi` si el caso empeora); «recordarme» oculta 1 día. Se corrigió el join de pendientes (matrícula por asignatura y periodo).
- **C Pantallas:** nuevos `GET /followup`, `/prepare/context`, `/drafts/{id}/preview`, `/evidence/panel`, `/evidence/criteria`, `/assistant/suggestions`, `/chat/history`; `POST /drafts/{id}/adjust`, `/evidence/link`. `/day` y `/chat` ampliados, compatibles. Contratos con ejemplos reales: `CONTRATOS.md`.
- **D Estados y trazabilidad:** transiciones de tarea (cerrada/descartada solo admite `por_que`), de evidencia (validada→devuelta, devuelta exige observaciones), borrador (editar invalida verificación; ejecutado exige aprobado; reintentos idempotentes). `idempotency_key` en citas, actas, POA, evidencias, planes, ajustes y vinculación, con alcance por institución y usuario. Sesiones guiadas: `step` y reintento tras terminar no duplican borrador. Aislamiento por docente en todos los endpoints nuevos y en `GET /sessions/{id}`. Auditoría en cada escritura nueva.
- **E Rendimiento (BD de prueba, docente 27):** /day 0,61 s, followup 0,47 s, el resto menos de 0,05 s. No hizo falta índice ni caché.

## Migraciones
`ta_evidence.support_type` y `ta_evidence.source_ref` (ALTER ... IF NOT EXISTS, automáticas al iniciar).

## No probado
- OpenAI real (sin red/clave en el entorno de pruebas): solo la ruta degradada y el fallback de datos (`mode: fallback_datos`).
- Horario de hoy: el docente 27 no tiene `teacher_schedule`, por lo que `agenda_hoy` sale `sin_informacion`; la rama con clases se probó solo por código.
- Documentos SIE/malla/plan de área: no hay ninguno cargado, se verificó el estado «pendiente».
- Linux/k8s: fuentes cubiertas por rutas conocidas; no ejecutado en Linux.

## Tests
`TEST_DATABASE_URL=postgresql://postgres@127.0.0.1:5544/aca_2 python -m pytest tests/teacher_agent -q` -> 25 pasan, 0 fallan (11 nuevos en `test_screens.py`). No se corrió la suite completa del repo.

## Pendiente / aceptado
- Revisión multiángulo y regresión global (P8, según el plan).
- No se hizo commit ni push. Sin paquetes pip nuevos.
