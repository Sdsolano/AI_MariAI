# P0 Refactor FE — sub-plan (2026-12-11)

Objetivo: partir `TeacherAgentWorkspace.js` (2123 líneas) segun el "Contrato de estructura FE" del PLAN maestro SIN cambio visual ni funcional.

## Hallazgos previos
- `prompt/alert/confirm` ya eran los de `useModal` (Modal accesible); no hay `window.*`. Se mantienen.
- `useModal` se movió (orquestador) a `src/components/Modal/useModal.js` por colisión `src/Hooks`/`src/hooks` en Windows.
- `TeacherAgentWorkspace.css` era CSS muerto (`.ta-*`, no importado). Las reglas vivas (`.tp-*`) estaban en `TeacherAgentPdf.css` + `TeacherAgentContext.css`.
- Guard de permisos: el header exige `dataUser.perfil` valido ("Docente").

## Diseño
- Estado que debe sobrevivir al cambio de pantalla (como en el monolito) vive en el provider: view, mobilePane, day, contexto de clase, chat, online, sources, y el flujo preparar-clase (guided/draft) via `screens/PrepararClase/usePrepararClase.js` (expuesto como `prepare`).
- Estado propio de una pantalla (evidencias, agenda, poa, seguimiento/planes, "why" de Mi día) pasa a estado local de su pantalla. Consecuencia documentada: se reinicia al salir de la pantalla (los datos se recargan igual al entrar).
- CSS: reglas compartidas en `TeacherAgentWorkspace.css`; por pantalla/componente en su carpeta; `TeacherAgentPdf.css` y `TeacherAgentContext.css` se eliminan tras moverse sus reglas sin cambios.
- Primitives en `layout/` con tokens en `teacherAgent.tokens.css`; documentadas en `PRIMITIVES.md`. No se usan aun en pantallas (para no alterar el DOM).

## Verificación
1. Baseline DOM (outerHTML de `.tp-shell` por vista, guardado en localStorage `__base_*`) antes del refactor.
2. Después: mismo recorrido y comparación de HTML.
3. Consola sin errores nuevos, `npx eslint src/views/teacherAgent src/providers/teacherAgent`.

## Terminado cuando
Estructura creada, DOM identico (o diferencias explicadas), eslint limpio, REPORTE.md + PRIMITIVES.md + SEMBRAR_SESION.md escritos, SESION.md actualizado.
