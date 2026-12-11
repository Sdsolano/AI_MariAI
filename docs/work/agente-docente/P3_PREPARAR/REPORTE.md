# REPORTE P3_PREPARAR (2026-12-11) — Preparar mi clase

Estado: funcional de punta a punta y estable. ESLint (config react-app) limpio sobre `screens/PrepararClase`, `components/DataSources`, `providers/teacherAgent`, `state`. `npm run build` NO ejecutado. Sin commit.

## Hecho (FE en `EduApp_Frontend/src/views/teacherAgent/screens/PrepararClase/`)
- `index.js`: composición por estado (restaurando / paso 1 / pregunta guiada / generando / borrador / "ya se preparó pero no cargó") + `useAssistantConfig` (saludo "¿Qué apoyo necesita tu grupo?", chips, showHistory, placeholder).
- `usePrepararClase.js` (vive en el provider como `prepare`): flujo guiado sin `prompt/alert`, errores en banners, `busyRef` anti doble envío, recuperación (sesión+borrador, caché `ta_draft_cache`), recuperación sin duplicar si se pierde la respuesta del paso 5 (`getSession` -> `draft_id`), sin conexión (no llama a la IA; conserva borrador local), preview, ajustes, edición, verificación, guardar, ejecución, evidencia, descarga.
- `model.js`: etiquetas de preguntas, `buildView` (preview del servidor + derivación local si falla), `stepperState`, textos de error/generación.
- `components/`: Stepper (ol, aria-current), PlanningBar (ContextBar con año·grupo·asignatura·período reales; se bloquea al avanzar), ContextStep, GuidedQuestion (opciones + respuesta libre + estado de cada respuesta), GeneratingState (skeleton, texto de qué hace, contador de segundos), SequenceCard (momentos Inicio/Desarrollo/Cierre, guion plegable por momento, chips sesiones/minutos, aviso si los minutos no cuadran), apoyos de accesibilidad con `role="switch"` (pide `/adjust`), Panels (documentos de referencia, verificación, fuentes), DraftReview (pestañas con teclado, barra de acciones: una sola primaria que cambia según estado: Revisar y guardar -> Registrar que la trabajé -> Convertir en evidencia), Dialog (modal propio: foco atrapado, Escape, restaura foco), Dialogs (Editar por momento, Guardar con advertencia "preparada != trabajada", Ejecución, Evidencia), HeaderArt (SVG calendario con lápiz).
- CSS: `PrepararClase.css` reescrito (prefijo `pc-`, container queries para responsive); se eliminó `PrepararClaseContext.css`.
- Guía del estudiante: usa `student_version`/preview; sin respuestas esperadas ni notas.
- Honestidad: aviso "Armada con datos del curso, sin IA" según `generation.mode`; malla ausente -> "Pendiente de contrastar con la malla institucional"; "Continuar según la malla" devuelve el mensaje real del servidor.

## Archivos compartidos tocados (aditivo)
- `providers/teacherAgent/index.js`: bloque `// ---- P3 ----` con `prepareContext`, `draftPreview`, `draftAdjust`; `applyDraft` acepta `note` opcional.
- `state/TeacherAgentContext.js`: `pushUserMessage` (nuevo, expuesto) y paso de `pushUserMessage`/`online` a `usePrepararClase`.
- `components/DataSources/DataSources.js`: sin emojis y pie honesto (solo afirma "datos reales" si hay logros/evidencias). Solo lo usa P3.

## Probado en navegador (docente 27, 5° 5°A, Matematicas, "Teorema de Thales")
Paso 1 -> 4 preguntas -> borrador (generación local en fallback: no hay OpenAI en este entorno; sale rotulado "sin IA"), alternar reto adicional (v1->v2, `/adjust`), recarga: se restaura borrador y selectores, "Revisar y guardar" -> diálogo con checks -> guardado "Preparado (aún no trabajado)" y la acción primaria pasa a "Registrar que la trabajé". Capturas solo en el panel pequeño (~800x500 efectivos); NO se hicieron capturas 1440/1280/390 ni se comparó píxel a píxel con la maqueta.

## NO probado (hacerlo primero)
GeneratingState (la generación fue instantánea), chips del panel (Reforzar / Más práctica / Continuar malla / Más corto / Con dibujos / Sin internet) y su historial en el panel (P2 renderiza `showHistory`; el hook ya empuja user+assistant), Editar (diálogo), Registrar ejecución, Convertir en evidencia, descargas DOCX/PDF, modo offline, pestaña "Guía del estudiante", móvil 390, teclado/lectores de pantalla, error de red con Reintentar, navegación fuera y de vuelta.

## Bugs / observaciones conocidas
- Servidor: `guided/{id}/answer` ignora `idempotency_key` y, tras completar, otra llamada crea otro borrador (P1). El FE lo mitiga (recupera por sesión).
- Tras `edit` por `/drafts/{id}/actions` el servidor NO limpia `verification`; el FE la marca vencida (`verifStale`). `/adjust` sí la limpia.
- `generation.mode` pasa a `fallback_revise` tras editar: el rótulo dirá "sin IA" aunque el borrador original fuese de IA (mejora: mostrar "Editada").
- "Año lectivo" tenía dos "2026" (jornadas Tarde/Mañana): se desambigua con la jornada. El año no filtra grupos (las cargas del día no traen año).
- Al estar `draft.status` aprobado/ejecutado la tarjeta oculta Editar y el guion (`editable=false`); no hay "nueva versión" para ajustar un borrador guardado (el servidor lo rechaza).
- Un error HMR "Cannot access __WEBPACK_DEFAULT_EXPORT__" apareció una vez al editar con el servidor en caliente; se resolvió recargando (no reproducible tras recargar).
- Mi día debe seguir llamando `prepare.startGuided(task)`; ahora crea la sesión y deja la pantalla en el paso 1 con el tema de la tarea.

## Próximos pasos
1. Probar lo de "NO probado" y hacer capturas 1440/1280/390 vs `maquetas/2_preparar_clase.webp` (ajustar espaciado de la tarjeta de secuencia).
2. `npm run build`.
3. Si P1 documenta cambios en `CONTRATOS.md` (preview/adjust), revisar nombres de campos en `model.js::buildView`.
4. Opcional: rótulo "Editada", skeleton al cargar preview, botón "Nueva versión" para guardados.
