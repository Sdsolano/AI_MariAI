# FIX E (frontend teacherAgent): contratos P8, Evidencias, visuales, medios del crítico FE

Estado: aplicado en `EduApp_Frontend` (rama pablo), sin commit. ESLint (`react-app`) sobre `views/teacherAgent`, `providers/teacherAgent`, `components/Modal`, `components/DataSources`: 0 errores, 0 warnings. `npm run build`: compila (Compiled, "The build folder is ready to be deployed").

## Corregido

### 1. Contratos P8 (ALTA)
- `Seguimiento/helpers.js`: nuevo `pendingCount()` (`pending_count` -> `pending_grades_count` -> `null` si la clave existe en `null`/hay `errors.pending` -> `.length` solo como último recurso para respuestas viejas). `deriveStatus`, `StudentTable`, `dialogs.js` (PreparePlan e InfoDialog) y `Agenda/agendaModel.js` lo usan.
- `null` = "sin dato", nunca 0: `StudentDetail` (ya no dice "No hay alertas ni datos pendientes" si falló; muestra aviso), `InfoDialog` ("Sin datos por ahora"), fila de la tabla ("Notas pendientes: sin datos por ahora"), resumen de reunión de Agenda, `adaptPlanning` de Mi día (planeaciones/evidencias/pendientes con "Sin dato de…"), métricas de Evidencias ("—").
- "Y N más" y pastilla "N sin registrar" usan el total real, no el detalle truncado.
- Avisos de falla parcial: Mi día (`errors`/`partial` -> `dayPartialNotice`), Seguimiento (`meta.errors.pending`), detalle del estudiante.
- `due_kind`: `period_end` -> "Corte del período: …" y sin estilo `.is-late`; `oldest_pending` -> "Pendiente desde …" (`dueLabel`, `isLate`).
- `records_updated_label` en Mi día (`dayCutoff`) y en Seguimiento (`meta.records_updated_label` si llega; ISO como respaldo).

### 2. Evidencias
- `canReview` según `dataUser.perfil` (Coordinador, Rector, Administrador, Superadmin = true; Docente = false) hacia `DetailDialog`. El servidor sigue decidiendo.
- "Guardar cambios" ya no envía `status`; solo los campos editados.
- `listEvidence` fallida: aviso propio con Reintentar y `noSupport` no se activa (no dice "carpeta vacía").
- Recarga silenciosa fallida: conserva el panel y muestra un `role="status"`.
- Exportar matriz en Excel y Word (`exportMatrix(fmt)`; `/evidence/export` acepta `docx`, verificado en `documents.evidence_export`).

### 3. Visuales medios
- Historial del chat por pantalla: cada mensaje lleva `view`; el panel filtra por vista activa y el historial enviado a `/chat` también. Los mensajes del flujo Preparar siempre van a "preparar", aunque se inicien desde Mi día.
- `DataSources.css` reescrito con tokens `--ta-*` (y respaldo), sin modo oscuro propio que dejaba texto azul claro sobre blanco; sin glifo tipo emoji.
- POA: `StatusPill` con prop `wrap`; la píldora "Seguimiento documental…" envuelve.
- Evidencias: título de la barra más corto y `flex` flexible (no se parte en 2 filas a 1440); el glifo de flechas junto a las pestañas era el scroll vertical por el subrayado `bottom:-1px` (`overflow-y:hidden` y `bottom:0`).
- Agenda: stepper de 9 pasos en una fila deslizable (`tabIndex=0`, sin partir palabras).
- Mi día móvil: selectores en 2 columnas (`ContextBar`), y desde la 2.ª prioridad colapsadas tras un botón "Ver las otras N prioridades" (solo ≤600 px).

### 4. Medios del crítico FE
- localStorage por docente: `ta_session_id:<id>`, `ta_draft_id:<id>`, `ta_draft_cache:<id>`, `ta_chat_draft:<id>`; se borran las claves antiguas sin docente (podían ser de otra persona). La restauración corre una vez por docente, no pisa un flujo que el docente ya inició (`userStartedRef`) y solo manda a Preparar si sigue en Mi día.
- Idempotencia ligada al payload: Agenda (cita y acta), POA (crear) y respuesta guiada de Preparar (firma de sesión+paso+opción+contexto); `startGuided` la limpia.
- Guardas de secuencia: `loadDay`, `loadPrepCtx`, `loadCourseContext`, `loadPlans`, `loadEvidence`, Agenda (`load`, `loadReminders`), POA (`load`). Si un período nuevo falla en Mi día, se revierte al último bueno con aviso (no se deja el día viejo bajo el selector nuevo).
- `value` del provider con `useMemo` y handlers con `useCallback`; `chatInput` salió del provider a `ChatForm` dentro del panel (estado local, borrador con debounce 400 ms). `useModal` devuelve `modal` memoizado.
- Requests duplicadas: Seguimiento y Agenda esperan a `day`/`dayError` antes de pedir candidatos; `/prepare/context` ya no se pide al montar el workspace, solo al abrir Preparar. El período de Mi día se comparte con Preparar (`sharedPeriodId`).
- Guarda de ocupado en `doNow` y "Ver por qué" (`busyId`).
- `.md-prio__why` y `.ev-link` >= 40 px.
- Menú de acciones: `role=menu/menuitem`, cierre por clic fuera y Escape, foco al abrir y al cerrar, flechas arriba/abajo.
- `Modal.js`: Enter no confirma si el foco está en un botón (Cancelar); focus trap con Tab; el foco vuelve al disparador. `useModal`: un segundo modal resuelve la promesa del primero con `null`.

### 5. Bajos
- Punto faltante en Seguimiento/index.js; "Viernes, 4 de diciembre" (sin `text-transform: capitalize`); decimales con coma en TaskDialog, mensaje de plan, resumen de reunión; horas ISO de la invitación -> legibles (`humanizeSlots`); copy "Con apoyo de MariAI y datos del curso" / "Armada con datos del curso"; Agenda: etiqueta "Acudiente (obligatorio)" y la ayuda del botón lista qué falta.
- Extra: aviso cuando `/plans/candidates` alcanza el tope de 40; `stats.seguimiento` respeta el filtro de asignatura; `reviewAndSave` ya no abre el diálogo si `verifyDraft` falló.

### 6. M5 baratas
- POA: botón "Preparar reunión" (`poaAction(..., "preparar_reunion")`), muestra orden del día y acta.
- Exportar matriz Word (ver 2).
- Chips en Preparar: "Cambiar dificultad: más fácil / más retador" (`draftAction("change_difficulty", {difficulty})`) y "Adaptar para imprimir" (`draftAction("adaptar_imprimir")`). `/adjust` no acepta `adaptar_imprimir`, por eso van por `/actions`.

## NO corregido (y por qué)
- Campos aditivos `definition/label` del backend: aún no existen en CONTRATOS; no se consumen.
- Acuerdos de Agenda solo en estado local (el acta existente no se lee del backend): requiere un endpoint de lectura.
- Efectos con `dataUser` completo como dependencia en useEvidencias/Agenda/POA: cambiarlo a `iddocente`/`session` es riesgoso sin pruebas en navegador; queda como deuda.
- `listEvidence` se sigue pidiendo en Seguimiento, Evidencias y Agenda (no hay caché compartida).
- Cifras distintas entre pantallas (H3 visual): depende de definiciones del backend.
- "nota 2.3" dentro de textos generados por el backend (metas del plan, mensajes): no se reescriben en el FE.
- Nombre en mayúsculas y "Responsable: Docente 27" en el detalle del plan: dato del backend.
- "Preparar PDM por nombre": no pedido en esta pasada.
- Sin verificación en navegador (no se usó, por instrucción): lo visual (2 filas de la barra de Evidencias, stepper, colapso móvil) se razonó por CSS y debe revisarse en pantalla.
