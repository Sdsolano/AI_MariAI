# P3_PREPARAR — sub-plan (2026-12-11)

Dueño: `EduApp_Frontend/src/views/teacherAgent/screens/PrepararClase/*` (js + css). Un solo agente (sin sub-subagentes).
Maqueta: `maquetas/2_preparar_clase.webp`. Spec: `SPEC_PANTALLAS.md` §2. Diseño: `DISENO_TEXTO.md` §2-3.

## Contratos usados (AI de P1, ya vivos; CONTRATOS.md aún no existía al empezar)
- `GET prepare/context` -> selectores reales (año, curso, asignatura, período), `ajustes` (chips + disponibilidad), `documentos_referencia`, `estado_malla`.
- `GET drafts/{id}/preview` -> `pasos`, `momentos` (Inicio/Desarrollo/Cierre con `detalle`), `apoyos_accesibilidad` (incluido/por_incluir + `accion`), `guia_estudiante`, `documentos_referencia`, `verificacion`, `limites`, `fuentes`, `generacion`, `estado_label`, `preparado_no_trabajado`.
- `POST drafts/{id}/adjust {adjustment}` -> chips y toggles de apoyos. `POST drafts/{id}/actions` (edit, more_short, add_visual, no_internet, change_difficulty) para el resto.
- Flujo guiado existente (`guided/prepare-class`, `guided/{id}/answer`, `drafts/{id}/verify|apply|execution|download`, `evidence`).
- Todo campo nuevo se consume con `?.`; si `preview` o `prepare/context` fallan, se degrada a lo que trae `GET drafts/{id}` y a la carga del día.

## Estructura de archivos (todo dentro de la carpeta propia)
- `index.js` composición por estado: sin sesión -> paso 1; guiado -> pregunta; generando -> progreso; borrador -> revisión.
- `usePrepararClase.js` (vive en el provider como `prepare`): estado del flujo + handlers (sin `prompt`), preview, ajustes, recuperación.
- `components/`: `Stepper`, `PlanningContext`, `ContextStep`, `GuidedQuestion`, `GeneratingState`, `DraftReview`, `SequenceCard`, `SupportsColumn`, `ReferenceDocs`, `VerificationCard`, `SourcesBlock`, `Dialog` (modal accesible propio con foco atrapado), `EditDraftDialog`, `SaveDialog`, `ExecutionDialog`, `EvidenceDialog`, `HeaderArt`.
- CSS: `PrepararClase.css` (reescrito; el CSS heredado `tp-*` de este archivo y de `PrepararClaseContext.css` se retira).

## Decisiones
- Stepper (real): 1 Contexto hecho al confirmar el paso 1; 2 Preparación activa durante las preguntas, la generación y mientras el borrador no esté verificado; 3 Revisar activo cuando la verificación está hecha; todo hecho al guardar.
- Una sola acción primaria: "Revisar y guardar" (verifica y abre el diálogo de confirmación con la advertencia preparado != trabajado). "Descargar borrador" menú DOCX/PDF. Registrar ejecución y Convertir en evidencia: tarjeta "Después de guardar", habilitados solo cuando corresponde.
- Versión estudiante: pestaña "Guía del estudiante" no contiene respuestas esperadas ni notas del docente (el preview y `student_version` ya las separan; el FE no las mezcla).
- Sin conexión: no se llama a la IA; aviso y se conserva el borrador local en memoria + `localStorage` (`ta_draft_id`, `ta_session_id`).
- Reintento sin duplicar: botones deshabilitados mientras envían; si falla la respuesta del último paso, se consulta la sesión (`getSession`) y, si ya tiene `draft_id`, se carga ese borrador en vez de reenviar (el endpoint de respuesta no es idempotente: ver REPORTE).
- Panel del asistente: `useAssistantConfig` con saludo "¿Qué apoyo necesita tu grupo?", chips, `showHistory`, placeholder.

## Hecho / en curso / falta
Ver `REPORTE.md` al final.
