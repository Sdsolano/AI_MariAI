# P4_SEGUIMIENTO — sub-plan (2026-12-11)
Dueño: `EduApp_Frontend/src/views/teacherAgent/screens/Seguimiento/*`. Maqueta: `maquetas/3_seguimiento.webp`. Spec: `SPEC_PANTALLAS.md` §3.

## Datos reales (docente 27, periodo 3)
- `GET plans/candidates` -> 13 estudiantes bajo umbral SIE (3.0, fuente "default": no hay SIE cargado en el dump), `weak_activities`, `pending_grades` (solo los 8 primeros traen detalle), `has_open_plan`, `records_updated_at`.
- `GET plans/context?idestumatricula` -> alertas con factores, pendientes completos (20), materias, actividades.
- `GET plans` -> planes (pdm/pdd/pmi) con campos PDM. `GET plans/{id}/review-proposal`, `POST plans/prepare|share|review|plans`. `GET evidence`, `GET sources` (SIE vigente / reglas).
- No hay lista de años ni de periodos: Año = año de `day.date`; Periodo = el vigente (un solo valor).

## Estado de cada fila (derivado, con texto)
- plan PDM abierto -> "En seguimiento" (verde) / "Revisar avance".
- sin plan y notas vacias > notas registradas -> "Verificar datos" (amarillo) / "Revisar registro" (la conclusion descansa en pocos datos; vacio = pendiente, no cero).
- resto -> "Requiere apoyo" (amarillo) / "Preparar plan" (primary).

## Archivos propios
`index.js` (pantalla), `useSeguimiento.js` (carga + acciones + idempotencia), `StudentTable.js`, `StudentDetail.js`, `PlanPanel.js` (PDM/PDD/PMI, revision, compartir), `SeguimientoDialog.js` + `dialogs.js` (formularios en dialogo accesible propio: el Modal comun no admite formularios), `helpers.js`, `HeaderArt.js`, `Seguimiento.css`.

## Decisiones
- Dialogo propio con trampa de foco, Esc, retorno de foco (el `Modal` comun solo admite texto/1 input).
- Proponer cita familiar: dialogo con borrador de invitacion; "Proponer horarios" crea una *propuesta* (`createAppointment`, no reserva ni envia) y ofrece ir a Agenda. Sin estado compartido nuevo.
- Preparar actividad: con plan -> fija curso/asignatura/tema en `classContext` y navega a Preparar clase; sin plan -> abre el dialogo de preparar plan.
- Idempotencia: `useRef` de acciones en vuelo + botones deshabilitados + `has_open_plan`.
- Asistente: `useAssistantConfig` (intro/body SIE/greeting/actions).
- Criterio terminado: capturas 1440/1280/390 vs maqueta, flujo extremo a extremo con docente 27, eslint limpio, REPORTE.md.
