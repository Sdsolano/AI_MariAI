# P8 — Revisión multiángulo, ronda 2 (2026-12-11)

Estado: **ronda 2 COMPLETA. NO se aplicaron los fixes de la ronda 2** (decisión del usuario:
documentar todo y continuar en otra sesión). Los fixes de la ronda 1 sí están aplicados en el
árbol de trabajo sin commit.

Ronda 2 = 9 agentes separados en paralelo (line-by-line, removed-behavior, contratos cross-file,
reuse, simplificación, eficiencia, altitud de producto, convenciones/a11y, regresión) contra el
diff completo actual (FE + AI + proxy). Las severidades son las reportadas por cada agente.

## Verificación objetiva de la ronda 2
- `pytest tests/teacher_agent` → **26 passed** (exit 0). Chroma restaurado.
- ESLint (react-app) sobre `src/views/teacherAgent` → **exit 0**.
- `npm run build` → **exit 0** ("Compiled successfully").
- Smoke API por proxy :5099 y directo a :8000 → 200 en day, sources, plans/candidates, plans,
  evidence/panel, poa, poa/summary, appointments, reminders, evidence/matrix,
  evidence/consolidated (DOCX base64), followup, prepare/context, assistant/suggestions, chat
  (degradado honesto).
- `GET /drafts/15/download` directo a :8000 → 200, DOCX válido 37.516 B con
  `Content-Disposition` (no 502). **El devproxy.js de esta sesión corrompe binarios** (decodifica
  todo como UTF-8); no usarlo para descargar. El backend real ya tiene el fix en código.
- Smoke de diálogos (Playwright): 6/6 (Mi Día, Preparar, Seguimiento, Evidencias, Agenda, POA):
  `role=dialog`, `aria-modal`, Escape cierra, foco vuelve al disparador, 0 errores nuevos.
- Happy paths: 7/7 (Mi día, preparar→borrador, seguimiento selección, evidencias matriz,
  agenda, POA, chat degradado).
- **Regresión confirmada: 0.**

## BLOQUEANTES (severidad ALTA) — 4

### H1. Crash de diálogos POA/Agenda por resultado async tras cerrar (removed-behavior)
- Archivos: `EduApp_Frontend/src/views/teacherAgent/screens/Poa/index.js:127,130,149,348`;
  `screens/Agenda/index.js:248,280`; `screens/Agenda/AgendaDialogs.js:107,158`.
- Problema: los diálogos con request en vuelo no reciben `busy`; el usuario puede cerrar
  (Cancelar/Escape/backdrop) y al resolver el request los updaters hacen
  `setReport(r => ({...r, error}))` / `setCreate(c => ({...c, error}))` /
  `setRoute(r => ({...r, result}))` / `setActa(a => ({...a, error}))` con `prev === null`.
  El spread de null produce `{error}` y el render siguiente accede `report.item.title`,
  `create.title.trim()`, `route.facts.trim()`, `acta.text.trim()` → **TypeError**.
- Fix sugerido: pasar `busy` a `Dialog`, deshabilitar Cancelar mientras hay request, y guardar
  `setX(prev => prev ? {...prev, ...} : prev)`.

### H2. Autorización confía en `role`/`user_id`/`iddocente` enviados por el cliente (seguridad)
- Backend: `EduApp_Backend/.../chatbot/access/index.js:609-646` lee `institution_id`, `user_id`,
  `role` de body/query; el middleware ya deja el payload JWT confiable en `req.body.session`
  (`middleware/auth.js:22`) pero el proxy no lo usa para identidad.
- AI: `copilot/permissions.py:35-69` `resolve_actor` confía en lo enviado;
  `assert_can_read_teacher` solo compara `user_id` con `iddocente`, y un `role:"admin"` pasa
  `assert_can_write`.
- Impacto: cualquier docente autenticado puede pedir `user_id`/`iddocente` de otro docente (lectura)
  o `role:"admin"` (escritura) sobre `ta_*` de la misma BD. El FE hardcodea `role:"docente"`, pero
  eso no protege la API.
- Fix sugerido: derivar identidad/rol desde `req.body.session` (JWT) en `teacherAgentProxy`; aceptar
  `iddocente` distinto solo si el rol JWT es coordinación/rectoría/admin. Añadir tests de permisos.

### H3. Pendientes de notas con DOS definiciones (Mi día vs Seguimiento)
- `service.py:257` (`_light_day_context` → `copilot_repo.pending_by_activity`) y
  `service.py:2421` (`build_student_detail` → `copilot_repo.missing_notes_summary`) usan el CTE
  agregado `expected − recorded` de `copilot/repo.py:277-327` y `578-647`.
- Seguimiento/PDM/Mi-día card usan `pending.pending_rows` (`pending.py:38-126` vía
  `followup.py:106`, `service.py:1822,1978`), que es `LEFT JOIN … nota IS NULL` por matrícula.
- Impacto: los conteos de "registros pendientes"/"dato por completar" pueden discrepar entre
  pantallas para el mismo alcance. `pending.py` no cumplió aún su objetivo de fuente única.
- Fix sugerido: que `_light_day_context` y `build_student_detail` usen `pending.pending_rows` (con
  un adaptador por actividad) y retirar `repo.pending_by_activity`/`missing_notes_summary` de las
  rutas del agente docente. Test que compare ambos endpoints con el mismo docente.

### H4. El docente puede validar su propia evidencia (producto/honestidad)
- FE: `screens/Evidencias/DetailDialog.js:142-158` muestra "Validar evidencia"/"Devolver" para
  `por_revisar`; solo pide un reviewer de texto libre.
- AI: `permissions.py:72-78` + `service.py:1158-1181` permiten a un `docente` poner `validada`
  sobre su propia fila.
- Impacto: contradice "el evaluador conserva la valoración y la decisión final"
  (`InfoDialogs.js:23`) y puede hacer que un portafolio auto-revisado parezca validado
  externamente.
- Fix sugerido: restringir `validada`/`devuelta` a evaluador/coordinación/rectoría (o flujo de
  revisión firmado); el docente solo "Enviar a revisión". Si se quiere piloto de autoevaluación,
  rotularlo "Autoevaluación" y no "Validada".

## MEDIOS (deduplicados; repetidos entre ángulos se citan una vez)

### M1. `pending_grades` truncado y usado para estado/conteos (contratos + altitud)
- AI `service.py:2014-2019`: solo rellena `pending_grades` para los primeros 8 candidatos y con
  `for_student(..., limit=6)`. `plans/context` usa `limit=20` (`service.py:2351-2353`) y
  `plans/prepare` `limit=8` (`service.py:2272-2274`).
- FE usa `.length` en `Seguimiento/helpers.js:195-200` (`deriveStatus`),
  `StudentTable.js:146`, `dialogs.js:64`, `Agenda/agendaModel.js:77`.
- Impacto: candidatos #9+ aparecen como sin pendientes ("Verificar datos" mal), el stat
  "Dato por completar" se subestima, y el mismo estudiante muestra conteos distintos en lista vs
  detalle.
- Fix: devolver `pending_count` canónico para todos (y una sola lista canónica) y que el FE use el
  conteo. Mantener una sola truncación documentada solo para UI de detalle.

### M2. Mi Día: la barra de contexto no filtra el día y contradice el contenido
- `screens/MiDia/index.js:246-297` + `state/TeacherAgentContext.js:155-164`: solo Período recarga
  `/day`; Curso/Asignatura/Jornada solo cambian `classContext`/opciones.
- Impacto: se muestra "Curso 3° 3°B · Educación Artística" mientras las prioridades hablan de
  "4° 4°A" y Matemáticas; el docente cree que todo está filtrado.
- Fix: recargar `/day` por curso/asignatura o rotular la barra "Contexto para preparar" y no
  presentarla como alcance de la planilla.

### M3. Mi Día "Continuar" ignora `draft_id` del servidor
- `MiDia/adaptDay.js:107` guarda `next_action.draft_id`, pero `MiDia/index.js:145-153,459-466` no
  lo usa; `usePrepararClase.js:156-200` restaura solo desde localStorage.
- Impacto: en otro navegador/dispositivo el card dice "Continuar" pero arranca un flujo nuevo.
- Fix: si `card.draftId` existe, `prepare.loadDraft(draftId)`.

### M4. Frescura de datos inconsistente / fechas de corte compartidas
- Mi Día muestra solo "Resumen generado" (`MiDia/index.js:299-312`, `adaptDay.js:128-144`) y no el
  corte real de planilla (26 oct 2026); Agenda/POA/Evidencias rotulan la hora de carga como
  "Última actualización"/"Corte de datos: hoy" (`Poa/index.js:183,351`, `Agenda/index.js:338`,
  `Evidencias/useEvidencias.js:39`).
- Las 3 prioridades comparten el `due=period_due` (`priorities.py:170,195,226,251`), por eso las
  tres dicen "Vencida el 4 de dic" aunque el dato sea del 26 oct.
- Fix: exponer/mostrar `records_updated_at` en `/day` y en Mi Día; rotular la hora de fetch como
  "Actualizado ahora" y el corte como "Datos al …"; presentar el vencimiento como
  "Corte del período: 4 dic" o dar fechas por tarea.

### M5. Capacidades eliminadas respecto de HEAD (removed-behavior)
- POA "Preparar reunión" ya no existe (`Poa/index.js:168-172,251-254`; backend sigue soportando
  `preparar_reunion` en `service.py:1399-1404`).
- Evidencias perdió export DOCX de la matriz (HEAD ofrecía XLSX y DOCX; hoy `useEvidencias.js:98-101`
  fuerza `xlsx` y el consolidado solo ofrece PDF/Word).
- "Cambiar dificultad" y "Adaptar para imprimir" del borrador ya no tienen disparador
  (`usePrepararClase.js:471-475`; backend soporta `change_difficulty` y `adaptar_imprimir`).
- "Preparar PDM por nombre" (estudiante fuera de candidatos) ya no existe
  (`useSeguimiento.js:235-261`; HEAD lo tenía en `TeacherAgentWorkspace.js:790-812`).
- "Recordarme después" ya no envía nota (`MiDia/index.js:209-214`; HEAD mandaba `"Mañana"`). El
  backend puede depender de `note` para calcular fecha.
- Fix: restaurar cada acción o documentar explícitamente el recorte de alcance. (Varias ya estaban
  en reportes P3/P4/P6 como pendientes, pero acá quedan como regresión vs HEAD.)

### M6. Diálogos: busy/lockScroll inconsistentes y semántica de Enter
- `layout/Dialog.js` soporta `busy`/`lockScroll`, pero `Poa/index.js:287-359`,
  `AgendaDialogs.js` y `MiDia/TaskDialog.js` no pasan `busy`; solo Evidencias usa `lockScroll`.
- `src/components/Modal/Modal.js:53-64`: el handler global de Enter confirma aunque el foco esté en
  "Cancelar" (y sin focus trap); usado por `PrepararClase/index.js:125`.
- `layout/Dialog.js:40-45,64`: varios diálogos abiertos cierran todos con Escape
  (`stopPropagation`, no `stopImmediatePropagation`/stack).
- `Dialog.js:33-78`: sin Enter-to-submit en diálogos simples; el foco se restaura desde
  `document.activeElement`, que puede estar dentro del diálogo anterior en cadenas
  (Evidencias Detail→Link).
- Fix: propagar `busy`, unificar manejo de Enter, stack de diálogos y guardar el trigger original.

### M7. Seguimiento: primarios competidores
- `StudentTable.js:183-192` hace "Preparar plan" primario en cada fila y
  `StudentDetail.js:209-226` agrega otro primario "Preparar plan de apoyo".
- Impacto: 5 CTAs azules simultáneos; se pierde la fila seleccionada como foco (maqueta 3).
- Fix: acciones de fila outline; primario solo en el detalle del seleccionado.

### M8. SIE: residuos de etiqueta
- `StudentTable.js:99` hardcodea "(umbral del SIE: …)" en el vacío aunque el SIE no esté cargado.
- `Seguimiento/dialogs.js:516-524` declara "SIE vigente" si cualquier documento matchea
  `/sie|evaluaci/i` (también el protocolo de evaluación docente), y puede discrepar del panel
  `sieTitle` de `index.js:287`.
- Fix: una sola fuente `sieIsLoaded`, filtro de documentos SIE/SIEE más estricto.

### M9. Evidencias: contrato de export y mutaciones dudosas
- "Exportar matriz" llama `/evidence/export` (lista plana de evidencias), no la matriz de
  competencias; la matriz solo está en `/evidence/consolidated`
  (`useEvidencias.js:98-100`, `documents.py:129-188/191-290`, `evidence_panel.py:244`).
  Además ya no hay DOCX de matriz (ver M5).
- `evidence_panel.py:303-314`: dedupe con `ref_key = ""` puede bloquear un soporte nuevo.
- `evidence_panel.py:283-298`: al enlazar por `evidence_id` ignora `competence/contribution/
  criterion/description` y puede mutar una fila `validada`; al volver a `vinculada` no limpia
  `reviewed_at` (`:287-297`).
- `service.py:1180` escribe `_now()` tz-aware en columna naive y la respuesta inmediata puede
  serializar `+00:00` mientras recargas devuelven naive (contratos).
- Fix: exportar la matriz real o renombrar el botón; dedupe solo con ref no vacío; permitir campos
  editables y bloquear validados; limpiar `reviewed_at` al re-vincular; normalizar tz.

### M10. Errores transitorios se tragan y cierran prioridades / muestran 0 falsos
- `_light_day_context` (`service.py:267-282`) confía en que `students_below_threshold`/
  `low_grade_summary` lancen, pero `copilot/repo.py:476-482,522-526` los capturan y devuelven
  `[]`/0; `errors["risk"]` nunca se activa y `riesgo_academico` se auto-cierra con nota falsa.
- `pending.py:80-86` captura todo y devuelve `[]`; callers (`followup.py:121-128`,
  `service.py:1976-1981`) no distinguen "0 pendientes" de "falló la consulta".
- Fix: `raise_errors`/sentinela, y `skip_kinds` también para `riesgo_academico`.

### M11. Verificación "alineación" puede bloquear borradores válidos
- `verification.py:100-116`: `alineacion` usa default `level="blocking"` y deriva actividades solo
  de `student_version.activities` o `sequence[].problemas`; borradores con el contenido en
  `hacer`/`decir` quedan `status="block"` → `apply_draft` (`service.py:1073-1077`) no guarda.
- Fix: incluir `hacer/descripcion` o bajar a `warning`.

### M12. Prioridades descartadas no reabren; copy lo contradice
- `service.py:183-198` (`_upsert_task`): solo reabre `status=="cerrada"`; `descartada` (metric no
  null) nunca vuelve, y la reapertura compara solo conteos (`metric > closed_metric`).
- `MiDia/TaskDialog` promete "Solo vuelve a aparecer si la situación empeora".
- Fix: reabrir `descartada` al empeorar y comparar identidad de estudiantes, o cambiar el copy.

### M13. Mi Día puede descartar un borrador en curso + closure obsoleto
- `MiDia/index.js:145-148` → `usePrepararClase.js:246-270`: `goPrepare(task)` llama
  `startGuided(task)` aunque exista `guided`/`draft`; `startGuided` hace `setDraft(null)` y borra
  `ta_draft_id`/`ta_draft_cache` sin la confirmación de `askNew`.
- `MiDia/index.js:155-167`: `useAssistantConfig` con closures inline; faltan deps
  (`classContext.tema`/`duracion_min`, `prepare`) → puede enviar tema/duración obsoletos; otras
  pantallas usan `handlers.current`.
- Fix: confirmar/guardar antes de iniciar otro flujo; usar ref de handlers.

### M14. Conteos de evidencias con tres definiciones
- `service.py:359-368` (`sugerida|vinculada|por_revisar`), `evidence_panel.py:174` (`por_revisar`
  solo), `assistant.py` un tercer set (`sugerida|por_revisar|devuelta`).
- Fix: constante única de estados.

### M15. Chat degradado usa la vista equivocada en Agenda/POA
- `TeacherAgentContext.js:18,240-242`: `CHAT_VIEW` solo mapea dia/preparar/planes/evidencias; en
  Agenda/POA se envía `view="dia"` y las sugerencias degradadas son de Mi día.
- Fix: mapear agenda/poa (a seguimiento si el backend no las conoce) o extender `VIEWS`.

### M16. Idempotencia sin enviar en `preparePlan` y `createEvidence`
- `providers/teacherAgent/index.js:192-201` y `:266` no mandan `idempotency_key`, aunque el
  servidor lo soporta; doble submit/reintento puede duplicar plan/evidencia.
- Fix: generar y enviar claves estables.

### M17. Eficiencia (0 críticas/altas; impactos reales)
- `/chat` sigue con DB síncrona en el event loop: `copilot/agent.py:1231,1375` (`resolve_pending`,
  `build_context`); solo las tools usan `to_thread` (`:1415,1435`).
- Seguimiento: `plan_selection_summary` recarga todas las notas del docente en cada selección
  (`service.py:2318,2392-2417`; FE `useSeguimiento.js:202,217`).
- Provider sin `useMemo`: escribir en el chat re-renderiza todo el workspace
  (`TeacherAgentContext.js:52,332,377`); `endRef` ni siquiera está adjunto (`:57,195-203,367`),
  el autoscroll del provider es no-op.
- `/prepare/context` se dispara al montar el workspace aunque no se abra Preparar
  (`usePrepararClase.js:81-83` montado desde `TeacherAgentContext.js:317`).
- `/day` escanea notas 3 veces (`service.py:268,272,371`) y calcula pendientes 2 veces
  (`:257` vs `:540`).
- `run_agent_chat` crea un `OpenAI` por request (`service.py:1461-1468`); solo `class_prep` cachea.
- Evidencias dispara 3 requests solapados (`useEvidencias.js:24-28`: panel, criteria, list) y el
  consolidado carga evidencias dos veces (`endpoints/teacher_agent.py:1063-1068`).
- `build_day` escribe en cada lectura (`_upsert_task`, retire_*, POA) y el FE llama `loadDay()` en
  mount y tras cada acción (`service.py:402-449`).
- Menores: `propose_plan_review` carga todas las evidencias (`service.py:2470-2502`),
  `poa_pending` reconsulta (`:441-449` vs `:499-507`), `_chat_session` escanea 80 sesiones
  (`assistant.py:190-198`), `prepare_context` consulta docs 2 veces (`prepare.py:92-93`),
  `plan_selection_summary` curso hace O(at_risk×notes) (`service.py:2404,2417`).

### M18. A11y / fechas / copy
- Fechas UTC en slots/recordatorios: `service.py:1201-1202` (`_proposed_slots`) y
  `service.py:1553,1556` (`remind_at.date()`), desfase después de 19:00 CO.
- `Seguimiento/index.js:396` usa `aria-labelledby="sg-title"` pero `ScreenHeader` no emite ese id.
- `Evidencias/index.js:315-332` muestra el tablist siempre; en carga/error los `aria-controls`
  apuntan a paneles que no existen.
- Targets <40: `.md-prio__why` 32 px (`MiDia.css:151-153`), `.ev-link` sin min-height
  (`Evidencias.css:48-57`).
- Diálogos: ver M6.
- Copy con jerga de IA: `PrepararClase/model.js:155-156` ("Generada con IA"/"sin IA"),
  `assistant.py:286` ("modelo de lenguaje"), `class_prep.py:997`.
- `Poa/index.js:280`: pill "Seguimiento documental, no calificación…" se corta (nowrap).
- `Evidencias/index.js:376-381`: tono warning para 0 "por revisar".
- ContextBar: Año/Período read-only se ven como inputs deshabilitados (`ContextBar.js:54-63`,
  `ContextBar.css:65-76`).
- `SequenceCard.js:122-135`: switch deshabilitado sin razón visible (solo `title`).
- Móvil: el header global del chrome EduApp se comprime/solapa a 390 (fuera de teacherAgent).

### M19. Duplicaciones restantes (reuse)
- `pending.py` no lo usa Mi día / `build_student_detail` (H3); `followup.py:33-47` copia
  `_NAME_SQL`/`_scope` de `pending.py:21-35`.
- `evidence_panel.py:140-201` reconstruye matriz/missing y concatena `base["missing"]`
  (`:232-235`), duplicando `service.evidence_matrix`; pesos 70/30 en
  `service.py:1700-1704`, `evidence_panel.py:97-98` y FE `LinkDialog.js:151-152`.
- `followup._student_stats`/`_weakest_activities` vs `copilot_repo.students_below_threshold`/
  `low_grade_summary`/`service._weak_activities_from_notes`.
- `errorText` 4 versiones: `evidenceModel.js:69-77`, `Seguimiento/helpers.js:224-230`,
  `PrepararClase/model.js:54-64`, `Agenda/agendaModel.js:18-24`.
- Fechas 7 implementaciones: `state/constants.js:13-14`, `AssistantPanel/index.js:27-30`,
  `Seguimiento/helpers.js:116-150`, `evidenceModel.js:62-67`, `adaptDay.js:113-138,214-219`,
  `agendaModel.js:27-48`, `Poa/index.js:48-65`.
- Selectores de contexto re-derivados por pantalla (`MiDia:230-300`, `Seguimiento:331-376`,
  `PrepararClase:180`, `Evidencias:303`).
- Provider: `idQuery` y `evidenceQuery` idénticos (`:346`, `:377`) y ~20 métodos repiten el dict de
  identidad (`:51-57,86-93,137-161,203-209,227-250,258-264,288-294,323-329,385-389`).
- CSS de diálogo aún duplicado/divergente (`Agenda.css:281-324`, `Evidencias.css:754-825,976-987`,
  `MiDia.css:537-633`, `PrepararClase.css:71-84,1093-1128,1233`, `Seguimiento.css:919-975,1353`);
  scrim `.ev-dialog-scrim` muerto vs `Dialog.css:10`.
- Tokens: `teacherAgent.tokens.css` + redefinición `--tp-*` en `TeacherAgentWorkspace.css:2-13`;
  ~180 líneas `.tp-*` sin uso. Skeletons/estados re-declarados con colores divergentes
  (`Agenda.css:163,209`, `PrepararClase.css:142,177,404`, `Seguimiento.css:110,446`,
  `MiDia.css:486`).
- `evidenceModel.js:11-42` vs `evidence_panel.py:47-67` (estado→vista duplicado).
- `assistant.TOOL_LABELS` (`assistant.py:23-32`) duplica el registro de tools de copilot.

### M20. Código muerto (simplificación; sin críticos/altos)
- `providers/teacherAgent/index.js:137-143` (+export `:421`) `evidenceMatrix` sin consumidor.
- `PrepararClase/model.js:129,136-141` `buildView` calcula `contexto/preparadoNoTrabajado/pasos/
  criterios/evaluacion` que nadie lee.
- `Evidencias/useEvidencias.js:10,25,42,108-109` `anio/setAnio` muertos.
- `TeacherAgentContext.js:39,349` + `MiDia/index.js:185` `selectedTask` solo se escribe; `endRef`
  (`:57,195-203`) no está adjunto.
- `PrepararClase/index.js:172` + `ContextStep.js:7,57` `loadingContext` siempre `false`;
  `usePrepararClase.js:660,676` `answeredKeys`/`reloadPrepCtx` sin consumir; `index.js:75` guarda
  `prepCtx` en `handlers.current` sin uso.
- `state/constants.js:1-10` `VIEW_LABEL`/`VIEWS` sin uso.
- `adaptDay.js:107,175,189-190` `draftId/estado/formula/aviso` calculados y no leídos.
- AI: `service.py:1642-1643` `_evidence_group_key` sin uso; `models.py:5` `Any`; `service.py:18`
  `ta_session`; `_performance_snapshot` conserva `ga_ids` sin uso (`class_prep.py`).

## Bajos adicionales (por ángulo, sin duplicar los anteriores)
- Line-by-line: `endpoints/teacher_agent.py:637` `chat` ahora exige write (`assert_can_write`),
  puede 403 a coordinación/rectoría que antes leían; `draft_preview`/`evidence_criteria`
  (`:767-775,819-827`) siguen haciendo DB síncrona (no `to_thread`); `apply_adjustment` reporta
  `applied:True` sin cambios (`prepare.py:364-380`); `model.js:110-119` mapea detalles por primer
  `momento`; `_pending_grades_for_student` join de matrícula más estricto (`service.py:1824-1828`).
- Removed-behavior: Mi Día `Compromisos` cae a Agenda si falta `next_action.screen`
  (`adaptDay.js:31-36,106`; HEAD iba a POA); `EvidenceDialog` no recibe `lockScroll`/`busy` según
  caso; provider `evidenceMatrix` muerto.
- Contratos: error de descarga blob no parsea el JSON del servidor (`providers/teacherAgent/
  index.js:18-27,115-129`) → mensaje genérico; rol no se envía en GET (ver H2 / M15).
- Altitud: "Hacer ahora" ignora `next.flow` (`MiDia/index.js:177-191`; `priorities.py:28-42`);
  Evidencias warning para 0 (M18); read-only selectors (M18); switches sin razón (M18); header móvil
  (M18).
- Simplificación: ver M20; `ANSWER_STEPS` import muerto, etc.

## Cómo retomar (próxima sesión)
1. Leer este archivo + `SESION.md` + `PLAN.md`.
2. Corregir primero H1–H4 y los medios M1, M4, M9, M10, M12, M13 (los que afectan datos/veracidad).
3. Después M5/M6/M7/M8/M11/M14–M20 según prioridad de producto/rendimiento.
4. Repetir la ronda completa de revisión (9 ángulos separados + regresión) contra el diff actual.
5. Recién entonces commits locales por repo (AI_MariAI y EduApp_Frontend en `pablo`; revertir
   `mari_ai_agent/mari_ai_grado_academic/chroma.sqlite3` antes). NO push sin permiso; `git fetch` y
   revisar ahead/behind.
6. Añadir entrada a `~/.claude/skills/studio-front/references/LOG.md` y playbook (incluye:
   devproxy que corrompe binarios; CRA build no carga `react-hooks`; rail móvil de EduApp).

## Entorno al cerrar esta ronda
- Postgres desechable :5544 (datadir `C:\Users\samue\AppData\Local\Temp\opencode\mari_pg`,
  `initdb --auth=trust`, `aca_2` restaurada de `docs/agente-docente/data/aca_2.backup`).
- AI :8000 reiniciada con el código nuevo (incluye migración `ta_evidence.reviewed_at`).
- devproxy :5099 (`C:\Users\samue\AppData\Local\Temp\opencode\devproxy.js`) — solo JSON; corrompe
  binarios.
- FE :3001 con HMR y `.env.development.local` (excluido vía `.git/info/exclude`).
- Datos de prueba creados por smokes: borradores/secuencias (p.ej. draft 15, PDM 5), sesiones
  guiadas y mensajes de chat en `aca_2`. Es una BD desechable.
- Nada committeado ni pusheado.
