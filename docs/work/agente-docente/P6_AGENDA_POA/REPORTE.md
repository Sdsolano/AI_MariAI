# REPORTE P6 - Agenda y familias + POA (2026-12-11)
Estado: estable. ESLint (config react-app) limpio en screens/Agenda, screens/Poa y providers/teacherAgent. Sin commit ni push. Revision multiangulo NO hecha (no hubo tokens): queda para P8.

## Archivos (todos en EduApp_Frontend/src/views/teacherAgent/)
- screens/Agenda/: index.js (pantalla), AgendaDialogs.js (revisar invitacion, reprogramar, acta, preparar reunion, ruta de convivencia), Dialog.js (<dialog> nativo; lo reutiliza POA), agendaModel.js (pasos, estados, formatos, resumen de reunion), AgendaArt.js (SVG), Agenda.css (prefijo ag-; tambien lo importa POA).
- screens/Poa/: index.js, PoaArt.js, Poa.css (prefijo po-).
- COMPARTIDO tocado (aditivo): `src/providers/teacherAgent/index.js`, bloque `// ---- P6 Agenda/POA ----` con `rescheduleAppointment` (+ exportado en el return). Nada mas fuera de mis carpetas.

## Hecho
Agenda: ScreenHeader+ilustracion, ContextBar (filtro de estado, ventana de recordatorios 3/7/14 dias), 3 StatCards, stepper de 9 pasos con texto (hecho/actual/pendiente), formulario (estudiante de /plans/candidates u "otro", acudiente + casilla de verificacion, motivo, duracion), lista de citas con estado en texto ("Horario sugerido, sin reservar" / "Confirmada por ti" / "Reprogramada, sin reservar") y "Paso N de 9", dialogo "Revisar invitacion" (destinatario, canal, fecha/hora, contenido editable, casilla de verificacion; confirmar bloqueado hasta verificar), copiar invitacion (no hay mensajeria: el envio es por el canal institucional, dicho en pantalla), reprogramar, acta borrador (acuerdos, responsable, fecha) + verificar acta ("no inventa asistencia ni firmas"), preparar reunion (resumen editable SOLO con datos de ese estudiante), ruta de convivencia (urgente/no urgente, responsable, pasos, aviso "Sin ruta institucional cargada" si sources no tiene manual; nunca medidas disciplinarias), recordatorios agrupados por dia con "Vencido". Idempotencia: `idempotency_key` por borrador (se renueva solo tras exito; reintento reutiliza la misma) + botones bloqueados con `busy`. Estados cargando (skeleton) / vacio / error con Reintentar / exito (aviso role=status).
POA: ScreenHeader+ilustracion, ContextBar con filtro de estado, 4 StatCards (al dia / pendientes / requieren revision / sin informacion), lista con meta, vencimiento (texto "Vencido hace N dias"), responsable, origen, aprobacion requerida, acciones Preparar informe (con "verificacion previa": corte de datos, plantilla vigente, nada se envia) / Ver compromiso / Corregir fecha; "Como se calcula" (explicacion del backend, definicion de estados, documentos que lo sustentan o aviso de que no hay POA cargado, "seguimiento documental, no calidad pedagogica"), registrar compromiso (modal). Panel del asistente registrado con useAssistantConfig en ambas pantallas (Agendar cita, Preparar reunion, Registrar acuerdos, Consultar ruta de convivencia / Preparar informe, Ver compromiso, Corregir fecha).

## Verificado en navegador (docente 27, 1440 y 390 px)
Crear cita borrador -> revisar invitacion -> confirmar (doble clic: una sola cita) -> acta borrador con 2 acuerdos; crear compromiso POA (doble clic: uno solo) -> Preparar informe (queda "Requiere revision") -> Corregir fecha (muestra el mensaje honesto, ver bloqueos). Dialogos OK a 390 px; sin desborde horizontal en POA tras corregir CSS.
NO probado: reprogramar, verificar acta, ruta de convivencia, preparar reunion (codigo escrito, sin ejecutar), capturas a 1280, vista movil de Agenda completa, lector de pantalla, contraste medido, estado de error de red.

## Bloqueos / limites del backend (no se toco AI)
1. POA: NO existe accion `corregir_fecha` (poa_action solo acepta preparar_informe, preparar_reunion, solicitar_recurso, formacion, entregar_documento). La UI ya llama `poaAction(id,"corregir_fecha",{due_date,reason})` y muestra el aviso honesto al recibir 400 "Accion POA invalida". PENDIENTE P1: anadir la accion (actualiza due_date, registra motivo en auditoria).
2. No hay cancelar cita (solo reschedule). La UI lo dice en un pie de la lista. Pendiente P1: `POST /appointments/{id}/cancel` (status "cancelada").
3. No hay GET de actas: tras recargar se pierde la lista de actas (el estado de actas vive solo en la sesion de la pantalla). Pendiente P1: listar agreements (o incluirlos en GET /appointments).
4. `confirm` no recibe guardian_authorized; la verificacion previa de acudiente es solo de la UI (casilla). El texto de invitacion que genera el backend lista TODOS los horarios propuestos aunque el docente elija uno: el docente puede editar el contenido; conviene que el backend lo regenere con el horario elegido.
5. No hay origen estructurado de compromisos POA ni estado de entrega (GET deliveries) ni endpoint de plantillas en el proxy: "Entregas" solo muestra el borrador generado y los 4 estados posibles; faltan acciones enviar/devolver con verificacion (existen /deliveries/{id}/send y /return en AI; no cableadas en el provider) y "Preparar entrega" (necesita campos de plantilla).
6. Sin integracion de mensajeria/agenda: por diseno se entrega borrador + copiar texto.
7. Recordatorios del dump traen vencimientos pasados (2026-12-04): se muestran como "Vencido".

## Proximos pasos concretos
- P1: puntos 1-4. Luego FE: cablear `cancelar`, listar actas, entregas (enviar/devolver) en screens/Poa.
- Probar los flujos no ejecutados arriba y capturas 1280/390 de Agenda; revisar contraste de .ag-step y pills.
- P8: revision multiangulo de Agenda y POA (no se hizo).
- Notas para P7: el stepper de 9 pasos es denso en 390 px (una columna); considerar vista horizontal con scroll o solo "paso actual".
