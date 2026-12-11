# SESION — log resumible (agente docente MariAI 2.0)
Inicio: 2026-12-11 (sesión nocturna autónoma). Leer primero `PLAN.md`.

## Contexto
Usuario pidió dejar el agente docente (`#/agente-docente`) al nivel de las 4 maquetas + docx de diseño. Sin modo plan, sin preguntas.
Permitidos sub-planes y sub-subagentes; UNA revisión multiángulo al final. Luego pulido con studio-front.

## Decisiones confirmadas
- Maquetas en `maquetas/` (1_mi_dia, 2_preparar_clase, 3_seguimiento, 4_evidencias). El chrome de la app no se rehace.
- Postgres desechable :5544 (el del sistema no tiene credenciales; no se adivinan). Docente de prueba = 27.
- Fix hecho: `rag_service.py` captura PanicException de chromadb (BaseException) para que la API arranque en Windows.
- Instalado en el Python del PC: fpdf2 (faltaba).

## Progreso real
- [x] Exploración, entorno AI+DB+proxy dev levantado, línea base de tests (3 fallos)
- [x] PLAN maestro
- [x] npm install FE + dev server :3001 (.env.development.local excluido vía .git/info/exclude; proxy dev :5099)
- [x] Fix: colisión src/Hooks vs src/hooks en Windows → useModal movido a src/components/Modal/useModal.js
- [x] P0 refactor FE (ver P0_REFACTOR/REPORTE.md; DOM idéntico en 6 vistas; primitives en layout/; sembrar sesión necesita perfil:"Docente") (agente lanzado)
- [x] P1 AI: bloques A-E hechos; 25 tests verdes; contratos reales en P1_AI/CONTRATOS.md y P1_AI/REPORTE.md (sin commit; sin pip nuevos; migración ta_evidence.support_type/source_ref)
- [x] P2 Mi día+shell+panel (hecho; shell y panel listos para P3-P6; reporte en la respuesta del agente)
- [x] P3 Preparar clase (hecho con pendientes; ver P3_PREPARAR/REPORTE.md)
- [x] P4 Seguimiento (ver P4_SEGUIMIENTO/REPORTE.md)
- [x] P5 Evidencias (ver P5_EVIDENCIAS/REPORTE.md)
- [x] P6 Agenda+POA (hecho, estable, eslint limpio; sin revision multiangulo; bloqueos de backend en P6_AGENDA_POA/REPORTE.md)
- [x] P7 pulido (2026-12-11 continuación; ver P7_PULIDO/REPORTE.md)
- [~] P8 revisión: ronda 1 y ronda 2 hechas; fixes de ronda 1 aplicados; **fixes de ronda 2 NO**
  (decisión del usuario: documentar y continuar en otra sesión). Ver `P8_REVISION/REPORTE.md`.

## DECISIÓN DEL USUARIO (2026-12-11, tarde): recorte por tokens
- NO se lanza la ronda de revisión multiángulo (P8) ni el pulido studio-front (P7) en esta sesión. Quedan como PENDIENTES para la próxima sesión.
- Se ordenó a los agentes en curso (P3, P4, P6) documentar todo para poder continuar en otra sesión.

## Estado de partes (resumen del orquestador)
- P0 refactor: hecho (P0_REFACTOR/REPORTE.md).
- P1 AI: hecho; 25 tests teacher_agent verdes; contratos en P1_AI/CONTRATOS.md. No probado: OpenAI real (sin red/clave), agenda con horario, SIE/malla cargados, Linux.
- P2 shell + panel asistente + Mi día: hecho (ver P2_MIDIA/PLAN.md; su REPORTE no se pudo escribir). Resumen: shell con pestañas internas sin topbar/100vh; AssistantPanel por useAssistantConfig (robot/compact, historial con hora, dictado con estados, aria-live); Mi día con selectores reales, prioridades con origen, agenda y donut documental. Pendiente: dictado real no probado; ContextBar en <600px apila un campo por fila (mejorar a 2 columnas); sin horario -> agenda vacía honesta; N sesiones sin dato; chat degradado sin OpenAI.
- P5 Evidencias: hecho (probado con docente 27: vincular, enviar a revisión, validar, exportar XLSX/DOCX). Pendientes que dependen de AI: reviewed_at no se guarda; consolidado narrativo base; cambiar competencia/criterio de evidencia existente no permitido; criterion_refs múltiples sin UI; sin endpoint de listado de borradores; sin carga de archivos (referencia de texto); selector de año de 1 opción; protocolo territorial no cargado. 1280px sin verificar.
- P3 Preparar clase, P4 Seguimiento, P6 Agenda+POA: en curso al escribir esto.
- Bugs vistos fuera de partes: sidebar del chrome EduApp se superpone ~85px en móvil dentro del panel integrado; Modal global con Enter confirma alert/confirm y prompt sin título; 502 intermitentes del proxy dev mientras se reinicia la AI.

## PENDIENTES PARA LA PRÓXIMA SESIÓN (en orden)
1. Verificar P3/P4/P6 (leer sus reportes), `npm run build` del FE, eslint, `pytest tests/teacher_agent`.
2. P7 pulido studio-front: comparar cada pantalla con maquetas/ a 1440/1280/390, estados vacío/carga/error, ContextBar móvil, motion con propósito.
3. P8 revisión multiángulo (ángulos separados en paralelo + agente de regresión; agentes de revisión con model sonnet) y corregir hallazgos críticos/altos.
4. Commits locales por repo (AI_MariAI y EduApp_Frontend en rama pablo; revertir `mari_ai_grado_academic/chroma.sqlite3` antes: `git checkout -- mari_ai_grado_academic`). NO push sin permiso del usuario; antes `git fetch` y revisar ahead/behind.
5. Añadir entrada a ~/.claude/skills/studio-front/references/LOG.md (y playbook: colisión Hooks/hooks en Windows, backups restaurados en Postgres desechable, agentes que no pueden escribir REPORTE.md).

## CONTINUACIÓN (2026-12-11 tarde)
- Entorno reconstruido (Postgres 5544 initdb+restore, AI 8000, proxy 5099, FE 3001).
- `npm run build` estaba roto por directivas `react-hooks/exhaustive-deps` (CRA base no carga el plugin); corregido.
- P7 hecho: ver P7_PULIDO/REPORTE.md (rail móvil oculto, ContextBar, container query de Mi día, tabla de Seguimiento, pestañas/footer de Evidencias). Capturas 1440/1280/390 de las 4 pantallas + flujo guiado a borrador.
- P8 ronda 1: 9 ángulos + regresión. Fixes aplicados: borrador guardado mostraba guion/notas; descarga binaria por proxy; umbral SIE en class_prep; SQL de pendientes unificado; POA `result`; `reviewed_at`; prioridades obsoletas; errores transitorios; ajustes sin match; dead code; diálogos unificados (`layout/Dialog.js`); `to_thread`; `build_day`/`list_plan_candidates`/`propose_plan_review`/`planning_block`/`evidence_panel` optimizados; copy SIE, Mi Día compacto, corte "Resumen generado", selectores read-only, CTAs de Evidencias, POA corregir fecha oculto, donut 0%, chips, targets, reduced motion, es-CO, aria.
- P8 ronda 2: **4 hallazgos ALTA pendientes** (H1 crash diálogos POA/Agenda por async tras cierre; H2 autorización confía en role/user_id del cliente; H3 pendientes de notas con dos definiciones; H4 docente puede auto-validar evidencias) + medios/bajos. TODO documentado en `P8_REVISION/REPORTE.md`. **No se aplicaron fixes de ronda 2** (instrucción del usuario).
- Verificación ronda 2: pytest 26/26; eslint y build OK; smoke 13/13; diálogos 6/6; descarga directa DOCX OK; 0 regresiones. El devproxy de la sesión corrompe binarios.
- Siguiente sesión: corregir H1–H4 y los medios priorizados, repetir ronda completa, commits locales (sin push), LOG de studio-front.

## CIERRE DE SESIÓN (2026-12-11)
Todas las partes P0–P6 entregadas. Verificación final del orquestador: `pytest tests/teacher_agent` 25/25 verdes; eslint (config react-app) limpio en src/views/teacherAgent y providers; dev server compila. NO se hizo `npm run build`, ni revisión multiángulo, ni pulido P7 (decisión del usuario por tokens). NADA committeado ni pusheado (AI_MariAI y EduApp_Frontend en rama `pablo`, cambios sin commit; `.env.development.local` excluido vía .git/info/exclude).
- P3 Preparar clase: hecho; probado flujo completo (fallback sin OpenAI). Sin probar: progreso de generación real, chips/historial del panel, Editar, Registrar trabajada, Convertir en evidencia, DOCX/PDF, pestaña Guía estudiante, offline. Bug servidor: guided/answer ignora idempotency_key y crea otro borrador si se responde tras completar (P1).
- P4 Seguimiento: hecho (REPORTE/INFORME en P4_SEGUIMIENTO). Sin probar: cerrar plan con evidencia, Continuar/Ajustar, PDD/PMI manual, acciones del asistente. Podría adoptar contrato /followup de P1 (CONTRATOS §3).
- P6 Agenda+POA: hecho en lo esencial. Bloqueos AI (para P1 en otra sesión): POA sin acción corregir_fecha; sin cancelar cita; sin listar actas (se pierden al recargar); invitación lista todos los horarios; verificación de acudiente solo en UI; entregas enviar/devolver sin cablear en FE.
- P5 y P2: ver arriba.
Cómo retomar el entorno (los procesos se apagaron al cerrar): ver PLAN.md "Entorno de verificación". El datadir del Postgres desechable está en el scratchpad de la sesión (puede borrarse): si no existe, `initdb --auth=trust`, puerto 5544, `pg_restore --no-owner docs/agente-docente/data/aca_2.backup`; proxy dev = devproxy.js (≈40 líneas: reenvía /admin/dashboard/chatBot/teacherAgent/* a :8000/api/v1/teacher-agent/* inyectando db_url, user_id, institution_id).

## CIERRE FINAL (2026-12-11, noche)
Tras P8 ronda 2 (otro agente) se corrigieron los 4 hallazgos altos (H1 diálogos, H2 identidad por JWT + llave interna, H3 fuente única de pendientes, H4 validación solo evaluador) y los medios/bajos priorizados (FIX_A..FIX_E en P8_REVISION/). Críticos finales (sonnet): seguridad (S1 path traversal y S2/S3 llave corregidos), frontend y visual (notas 7–9/10). Verificación: pytest tests/teacher_agent 63 verdes; eslint limpio; `npm run build` compila. Commit y push a `origin/pablo` en AI_MariAI, EduApp_Frontend y EduApp_Backend.
Pendiente para después: definir `TEACHER_AGENT_INTERNAL_KEY` en producción (AI y Backend; sin ella, en prod la AI responde 503 en rutas protegidas); endpoints /ask y /procesar-carpeta-dict fuera de /api/v1 sin llave; consumir definition/label de CONTRATOS "Cambios P8 (final)"; acuerdos de Agenda solo en estado local; pulido visual fino (P7) y verificación en navegador de los últimos cambios de FE (barra Evidencias, stepper Agenda, colapso prioridades móvil); POA corregir_fecha, cancelar cita y listar actas en backend.
