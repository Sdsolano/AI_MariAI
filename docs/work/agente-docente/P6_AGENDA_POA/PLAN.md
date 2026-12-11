# P6_AGENDA_POA - sub-plan (2026-12-11)
Dueno: agente P6. Archivos propios: `EduApp_Frontend/src/views/teacherAgent/screens/Agenda/*`, `screens/Poa/*`.
Compartido tocado (aditivo): `src/providers/teacherAgent/index.js` bloque `// ---- P6 ----` (rescheduleAppointment).
Lee antes: BRIEF_COMUN_FE.md, DISENO_TEXTO.md secciones 5, 6, 10.

## Alcance (recortado por falta de tokens; ver REPORTE/INFORME)
Agenda: ScreenHeader+ilustracion, ContextBar (filtro de estado, ventana de recordatorios), 3 StatCards, stepper de 9 pasos visible,
formulario de cita (estudiante de /plans/candidates u otro, acudiente + verificacion, motivo, duracion), lista de citas con estado en texto,
dialogo de revision de invitacion (destinatario, canal, horario sugerido != reservado, contenido) y confirmacion, reprogramar,
acta borrador + verificar, ruta de convivencia, recordatorios agrupados por dia. Idempotencia: idempotency_key por borrador + boton bloqueado.
POA: resumen con calculo y documentos de respaldo, lista con origen/estado/vencimiento/meta/aprobacion, acciones Preparar informe / Ver compromiso / Corregir fecha, registrar compromiso.
Panel asistente via useAssistantConfig en ambas.

## Limites del backend (no se toca): ver INFORME.md
