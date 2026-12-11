# REPORTE P0 — Refactor FE del agente docente (2026-12-11)

## Resultado
`TeacherAgentWorkspace.js` pasó de 2123 líneas a ~45 (composición). DOM de las 6 vistas IDÉNTICO al original (comparación de outerHTML antes/después), modal accesible abre/cierra, dev server compila, eslint (config react-app) 0 errores, 0 avisos nuevos. Sin commit ni push.

## Estructura final (`EduApp_Frontend/src/views/teacherAgent/`)
```
TeacherAgentWorkspace.js          composición: Provider > Workspace > pantalla según `view` (mapa SCREENS)
TeacherAgentWorkspace.css         reglas compartidas (.tp-shell, topbar, layout, botones, listas, formularios, media queries)
teacherAgent.tokens.css           tokens --ta-*
state/TeacherAgentContext.js      provider: dataUser, api, modal(prompt/alert/confirm), view, mobilePane, day, cargas,
                                  contexto de clase (curso/área/tema/duración), chat, online, sources, pushAssistantMessage, prepare
state/useTeacherAgent.js          hook de acceso al contexto
state/constants.js                VIEW_LABEL, VIEWS, clockLabel()
state/files.js                    downloadBase64, downloadBlob
layout/Workspace.js               marco (topbar, aviso offline, 3 columnas, <Modal/>)
layout/LaborRail.js/.css          columna izquierda "Mis labores"
layout/{ScreenHeader,ContextBar,StatCard,StatusPill,SectionCard,ActionButton}.js/.css   primitives (ver PRIMITIVES.md)
components/AssistantPanel/        panel derecho MariAI (hint, contexto, chat, dictado, fuentes)
screens/MiDia/                    prioridades; `why` local
screens/PrepararClase/            UI + usePrepararClase.js (guided/draft; vive en el provider como `prepare`)
screens/Seguimiento/              vista "planes" (PDM/PDD/PMI): todo su estado local
screens/Evidencias/ Agenda/ Poa/  estado local + sus handlers
```
Cada pantalla tiene su CSS (MiDia.css, PrepararClase.css + PrepararClaseContext.css, Evidencias.css, Agenda.css, Poa.css, Seguimiento.css casi vacío). `TeacherAgentPdf.css` y `TeacherAgentContext.css` se eliminaron (reglas movidas sin cambios; verificado por comparación de líneas). El `TeacherAgentWorkspace.css` original era CSS muerto (`.ta-*`, nunca importado) y se reutilizó para las reglas compartidas.

## Cómo añadir una pantalla
1. Crear `screens/Nueva/index.js` (+ `Nueva.css`), usando `useTeacherAgent()` para api, dataUser, day, prompt/alert/confirm, setView, pushAssistantMessage.
2. Añadir su clave a `VIEW_LABEL` (`state/constants.js`) y al mapa `SCREENS` de `TeacherAgentWorkspace.js`.
3. Enlazarla desde `layout/LaborRail.js` (o desde otra pantalla con `setView("clave")`).
4. Estado que deba sobrevivir al cambio de pantalla → provider; si no, estado local (se reinicia al salir y se recarga al entrar).

## Cambios deliberados / matices (no visuales)
- Estado de Evidencias, Agenda, POA y Planes ahora es local: al salir de la pantalla se descarta (antes persistía en memoria); al entrar se recarga igual. Mientras llega la respuesta se ve por un instante el estado vacío en lugar de datos viejos. Filtros de Planes (curso, estudiante) se reinician al volver.
- `useModal` vive en `src/components/Modal/useModal.js` (movido por el orquestador por la colisión `src/Hooks` vs `src/hooks`).
- No había `prompt/alert/confirm` nativos: ya usaban el Modal accesible. Se mantienen (hay cadenas de prompts en "Editar" borrador; candidato a formulario de modal en P3).
- Aparte de un `eslint-disable` de `useMemo` (aviso preexistente, ya existía).
- `nowLabel` (sin uso) → `clockLabel` en constants (usable en ContextBar.updatedAt).

## Bugs / observaciones del monolito (no corregidos)
1. Mi día: `priorities` vacío con docente 27 (P1 lo corrige en AI); la pantalla queda con "No hay prioridades activas".
2. `.tp-shell` usa `min-height: 100vh` dentro del layout de EduApp (doble scroll/altura); la tarjeta "Mi día" de la maqueta no lo necesita.
3. El `Modal` muestra `message` en un `<p>`: los `\n` de varios alert/prompt (PDM, compartir plan) no producen saltos de línea (falta `white-space: pre-line`).
4. `Modal` maneja Enter a nivel documento para alert/confirm: puede cerrar el modal si el foco estaba en otro botón (revisar).
5. `Seguimiento`/Planes: `<select>` sin `<label>` (a11y) y botones de 12 px (< 40 px objetivo).
6. Ruta `/agente-docente` sin guard por rol (el header sí exige `perfil` válido).
7. Chrome de la app: warnings de consola preexistentes (CModal size="md", SVG `stroke-width`, 404 de recursos) ajenos a teacherAgent.
8. `answerGuided` con `step===1` lee `classContext.curso.trim()`: si `curso` fuera undefined fallaría (hoy siempre string).
9. `dictate()` no detiene ni avisa del estado de escucha; `recognition.onerror` no se maneja.

## Verificación
- Procedimiento y sembrado de sesión: `SEMBRAR_SESION.md` (necesita `perfil: "Docente"`).
- Dev server: recompila sin errores; consola sin errores nuevos de teacherAgent (las únicas advertencias de ContextBar vinieron de una vista previa temporal ya retirada).
- `npx eslint --no-eslintrc -c node_modules/eslint-config-react-app/index.js src/views/teacherAgent src/providers/teacherAgent` → limpio (el repo no tiene .eslintrc; `npx eslint` a secas falla).
- `npm run build` no ejecutado (por indicación).
- Primitives verificadas en pantalla a 1440 px con una vista previa temporal (retirada).
