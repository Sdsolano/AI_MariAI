# REPORTE P7 — Pulido visual (2026-12-11, continuación)

Entorno: Postgres desechable :5544 (aca_2 restaurada), AI :8000, proxy dev :5099, FE :3001, docente 27.
Verificación: `pytest tests/teacher_agent` 25/25 verde; eslint (react-app) limpio; `npm run build` OK.

## Capturas revisadas (Playwright + Chrome, no MCP)
1440×2200, 1280×2400 y 390×3200 de Mi día, Preparar clase, Seguimiento y Evidencias; flujo guiado de Preparar hasta borrador (2 versiones: 1440 y 390).
Comparadas contra `maquetas/1..4`.

## Cambios
- **Build roto por CRA**: los `// eslint-disable-next-line react-hooks/exhaustive-deps` hacían fallar `npm run build` (la base de CRA no carga el plugin). Directivas pasadas a `// eslint-disable-next-line` en `state/TeacherAgentContext.js`, `state/useAssistantConfig.js` y `screens/PrepararClase/usePrepararClase.js`.
- **Móvil: rail global tapaba el workspace** (~84 px). `layout/Workspace.js` marca `html[data-ta-workspace]` mientras el workspace está montado; `Workspace.css` oculta el `aside` global (no el panel `.ta-ap`) a ≤768 px. La navegación propia queda en `.ta-nav` + "Inicio".
- **ContextBar**: selects a 13 px, padding 8 px y `title` con el texto completo (se cortaba "Educación Artística"). Se quitó el override de 5 columnas de Mi día; en 390 px los campos van a una columna (ya no se corta el texto).
- **Mi día**: `container-type` en `.md` + `@container md (max-width: 820px)` para apilar Agenda/Planeación cuando la columna central es estrecha (con el panel abierto). A 1280 px ya no se recortaba el bloque "Planeación y evidencias".
- **Seguimiento**: `table-layout: fixed` con anchos 24/32/18/26 % (≥761 px), nombres y curso ya no se parten en columnas de 2 líneas. Placeholder de asignatura "Todas".
- **Evidencias**: pestañas con wrap a ≤600 px (ya no se corta "Plan de desarrollo"); footer aviso+acciones apilado a ≤1360 px (el aviso dejaba de ser una columna de 5 líneas).
- **Verificado E2E** (solo lectura de datos): wizard 1→4 respuestas→borrador (fallback sin IA rotulado), móvil 390 sin desborde horizontal (`scrollWidth == clientWidth` en las 4 pantallas y 3 anchos).

## Pendiente / no probado
- Generación con OpenAI real, descargas DOCX/PDF, offline, lector de pantalla, contraste medido.
- Estados error de red y "restaurando" revisados solo en código.
- Agenda y POA no se re-capturaron en esta ronda (P6 ya las probó a 1440/390; sin cambios de P7 que las afecten).
