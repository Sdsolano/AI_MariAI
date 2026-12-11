# P2_MIDIA — sub-plan (shell + Panel Asistente + Mi día)
Dueño: este agente. Archivos propios: `screens/MiDia/*`, `layout/Workspace.js`, `layout/LaborRail.js` (+css; se retira de uso), `components/AssistantPanel/*`, `TeacherAgentWorkspace.css`.
Compartidos tocados (solo aditivo, anotado en REPORTE): `state/TeacherAgentContext.js` (periodId para getDay, marca de hora/`info_used` en mensajes, dictado con estados), `state/constants.js` (orden de pestañas).

## Decisiones
1. Shell: sin topbar propio ni `min-height:100vh`. Contenido = navegación interna (tabs `nav` con `aria-current`, scroll horizontal en móvil) + [centro | panel 340 px]. Centro sin tarjeta blanca envolvente (las maquetas ponen las secciones directo sobre el fondo). LaborRail deja de usarse (archivo se conserva vacío de uso; su info vive en las tarjetas de Mi día).
2. Panel: `AssistantPanel` lee `assistantConfig` (contrato en `state/useAssistantConfig.js`), robot SVG propio (`MariRobotAvatar` con `variant="hero"` aditivo), minimizar/ampliar funcionales, conversación con hora, `aria-live`, dictado con estados y `onerror`, fuentes usadas por respuesta (`info_used` del backend) + fuentes globales.
3. Mi día: adaptador `adaptDay()` normaliza la respuesta de `/day` (campos de P1: `teacher`, `context.selectores`, `agenda_hoy`, `planeacion_evidencias`, `cards[].next_action/stats/badge`, `counts`) con degradación si faltan. Prioridades con diálogo nativo `<dialog>` (focus trap/Esc nativos) para ¿Por qué aparece?/Recordarme/Ya lo resolví/No corresponde.
4. Selectores: año/jornada filtran cursos y periodos (locales); curso/asignatura actualizan `classContext` compartido; periodo recarga `/day` con `period_id`.

## Hecho / en curso / falta
Ver REPORTE.md al terminar.
