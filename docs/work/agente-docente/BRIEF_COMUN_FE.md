# BRIEF COMÚN — agentes de pantalla FE (P2..P6)
Léelo completo + PLAN.md + SPEC_PANTALLAS.md + DISENO_TEXTO.md + P0_REFACTOR/{REPORTE,PRIMITIVES,SEMBRAR_SESION}.md + las 4 maquetas (`maquetas/*.webp`, mírlas con Read).
Rutas: docs en `C:/Users/samue/OneDrive/Documentos/GitHub/JM_Datalabs/MariAI/AI_MariAI/docs/work/agente-docente/`; FE en `C:/Users/samue/OneDrive/Documentos/GitHub/JM_Datalabs/MariAI/EduApp_Frontend/src/views/teacherAgent/` (rama `pablo`).

## Entorno (ya corriendo; NO lo reinicies)
- FE dev server http://localhost:3001 (hot reload). Proxy dev :5099, AI :8000 (el agente P1 la está mejorando: nuevos campos/endpoints aparecen en `P1_AI/CONTRATOS.md`; revísalo al empezar y antes de terminar; consume campos nuevos con `?.` y degrada con estados honestos si aún no existen). Postgres desechable :5544. Docente de prueba iddocente=27. Sembrar sesión: `P0_REFACTOR/SEMBRAR_SESION.md`.
- Navegador: herramientas `mcp__Claude_Browser__*` (si no están cargadas: ToolSearch "select:mcp__Claude_Browser__navigate,mcp__Claude_Browser__computer,mcp__Claude_Browser__javascript_tool,mcp__Claude_Browser__read_console_messages,mcp__Claude_Browser__resize_window,mcp__Claude_Browser__tabs_create,mcp__Claude_Browser__tabs_close,mcp__Claude_Browser__tabs_select"). VARIOS agentes comparten el navegador: abre SIEMPRE tu propia pestaña con tabs_create, trabaja solo en ella (pasa tu tabId), no cierres ni uses pestañas ajenas, ciérrala al terminar. Capturas a 1440x900, 1280x720, 390x844 (resize_window por pestaña; vuelve a `desktop` al terminar). Ve SIEMPRE las capturas y compáralas con tu maqueta antes de declarar algo hecho.
- Otros agentes editan en paralelo OTRAS carpetas. Si una compilación falla por un archivo que no es tuyo, espera 1–2 min y reintenta; no lo arregles tú.

## Propiedad de archivos (NO salgas de lo tuyo)
- Cada agente es dueño SOLO de su carpeta `screens/<Pantalla>/` (js+css). Prohibido editar archivos de otras pantallas.
- Compartidos (state/, layout/, components/AssistantPanel, providers/teacherAgent/index.js, tokens): solo ediciones MÍNIMAS, ADITIVAS y retrocompatibles, con la herramienta Edit (nunca reescribir el archivo entero), y anotadas en tu REPORTE. En el provider añade tus funciones en un bloque propio `// ---- <tu parte> ----` antes del `return`. P2 es dueño de `layout/Workspace.js`, `layout/LaborRail.js`, `components/AssistantPanel/*`.
- Panel del Asistente: cada pantalla registra su contenido con `useAssistantConfig(config, deps)` (`state/useAssistantConfig.js`, contrato documentado en el archivo). P2 implementa el render del panel según esa config.
- Primitives de `layout/` (ScreenHeader, ContextBar, StatCard, StatusPill, SectionCard, ActionButton): úsalas. Si te falta algo, añade props opcionales.

## Calidad (vara studio-front)
Fidelidad a la maqueta en estructura, jerarquía y espaciado, pero con DATOS REALES o estados honestos (nada inventado; los números de la maqueta son ejemplos). Cada estado cubierto: cargando (skeleton, no "Cargando…" pelado), vacío (qué falta y cuál es el siguiente paso), error (qué pasó + reintentar), éxito. Texto SIEMPRE junto al color en estados. Foco visible, `<label>` en todo control, roles ARIA, objetivos ≥40 px, `prefers-reduced-motion`, contraste AA. Sin emojis; iconos de línea (@tabler/icons-react o @mui/icons-material). Copy en español de docente (es-CO), sin jerga de IA. Sin `window.alert/prompt/confirm`: usa el Modal accesible (`prompt/alert/confirm` del contexto o formularios en modal). Tells de IA a evitar: tarjetas idénticas con la misma sombra por todas partes, eyebrows en mayúsculas genéricos, degradados decorativos, iconos genéricos de relleno. Móvil de primera clase (390 px): una columna, acción primaria visible, alternancia Mi tarea / MariAI ya existente.
Si tienes el Skill tool, invoca para tu pantalla: `frontend-design`, `impeccable`, `emil-design-eng` (craft) y `better-accessibility`; respeta el sistema ya definido en `teacherAgent.tokens.css`.

## Proceso
1. Escribe tu sub-plan `docs/work/agente-docente/<PARTE>/PLAN.md` ANTES de tocar código (puedes lanzar sub-subagentes con el mismo patrón si tu parte es grande; documenta dueños de archivos).
2. Implementa, verifica en navegador (capturas), corrige.
3. Eslint: `npx eslint --no-eslintrc -c node_modules/eslint-config-react-app/index.js src/views/teacherAgent` (cwd EduApp_Frontend) sin errores.
4. Escribe `<PARTE>/REPORTE.md` (hecho / no hecho / archivos compartidos tocados / qué datos son reales vs pendientes / capturas revisadas / bugs vistos en otras partes) y marca tu casilla en `SESION.md` (edición mínima de tu línea).
5. NO commit, NO push, NO instalar dependencias. No toques EduApp_Backend ni AI_MariAI/mari_ai_agent (eso es P1).
No hay revisión externa por tu parte: la revisión multiángulo se hace al final, una sola vez; entrega código que pase esa revisión.
