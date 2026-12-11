# REPORTE P4_SEGUIMIENTO (2026-12-11)
Pantalla `#/agente-docente` > Seguimiento (view `planes`). Dueño: `EduApp_Frontend/src/views/teacherAgent/screens/Seguimiento/*`.

## Hecho
- ScreenHeader "SEGUIMIENTO Y APOYO ACADÉMICO" + ilustración SVG propia (`HeaderArt.js`) + botón Actualizar.
- ContextBar con selectores reales: Año (de `day.date`), Curso (filtro servidor `grupo`), Asignatura (filtro cliente por `weak_subjects/subjects`), Período (único, el vigente). "Última actualización" = fecha de corte real (`records_updated_at`, p. ej. "26 oct 2026, 11:08 a. m."; "hoy, hh:mm" si es de hoy).
- Segmentado accesible (tablist, flechas/Home/End) "Del estudiante · Del docente · Institucional" con conteo de planes abiertos. PDD/PMI en `KindPanel.js` (lista, vacío, crear en diálogo).
- 3 StatCards con tooltip al enfocar/hover (cifras reales): Requieren apoyo / Planes en seguimiento / Dato por completar (warning, "nota vacía = pendiente, no cero").
- Tabla "Estudiantes y seguimiento" (`StudentTable.js`): radio nativo (flechas), buscador con label, nombre abreviado ("Daylis D."), estado con texto (Requiere apoyo / En seguimiento / Verificar datos), acción (Preparar plan / Revisar avance / Revisar registro), orden por prioridad, paginación de 8, tarjetas en móvil (<760 px), skeleton, vacío positivo, vacío por búsqueda/asignatura, error con reintento.
- Estado derivado (`helpers.deriveStatus`): plan PDM abierto -> En seguimiento; notas vacías > notas registradas -> Verificar datos; resto -> Requiere apoyo.
- Detalle (`StudentDetail.js`): Meta del plan, Ejercicio guiado, Fecha de revisión; sin plan muestra aprendizaje/actividad más baja. Preparar actividad (fija curso/asignatura/tema en `classContext` y navega a Preparar clase; el usuario confirma allí), Proponer cita familiar. Secciones: "Por qué aparece" (alertas con factores, notas por completar, botón Corregir en la planilla -> `/notes`, peores actividades, umbral SIE y fecha de corte), "Plan completo" (`PlanCard.js`: campos PDM, propuesta MariAI continuar/ajustar/cerrar con porqué, revisión con select de evidencia, compartir como borrador).
- Diálogos propios accesibles (`SeguimientoDialog.js` + `dialogs.js`; foco atrapado, Esc, retorno de foco): preparar plan, revisión, compartir (canal/destinatario/contenido -> borrador sin enviar), cita familiar (crea PROPUESTA de horarios, no reserva ni envía; ofrece ir a Agenda), SIE, revisar información, ¿qué plan?, plan manual. Sin alert/prompt/confirm.
- Asistente (`useAssistantConfig`): intro, tarjeta "SIE vigente" [Ver apartado] (muestra documentos SIE de `/sources` o "SIE sin cargar" + umbral y fuente), greeting y 3 acciones reales.
- Pie con fecha de corte y fuentes (no hay "Datos de ejemplo.": los datos son reales).
- Idempotencia: `runOnce` por clave + botones deshabilitados. Verificado: 3 clics en "Preparar plan" -> 1 solo plan en BD.

## Probado en navegador (docente 27, 1440 y 390)
Carga, tabla, selección, detalle, preparar plan (E2E, 1 plan), propuesta MariAI, compartir (borrador real), validación de cierre sin observación, SIE, revisar información (426 pendientes, 13 bajo umbral), cita familiar (propuesta real), pestaña PDD vacía, móvil en tarjetas. Consola: solo errores del chrome de EduApp.
eslint (config react-app) sobre `screens/Seguimiento`: sin avisos. No se ejecutó `npm run build`.

## No probado / pendiente
- Cerrar plan con evidencia hasta el final, Continuar/Ajustar, crear PDD/PMI/PDM manual, ChoosePlanDialog, acción "Agendar seguimiento" y "Crear plan de apoyo" del asistente (código escrito, sin clic E2E).
- Capturas a 1280 px; captura final de 1440 contra la maqueta tras los últimos ajustes de texto.
- Accesibilidad con lector de pantalla no probada; trampa de foco probada solo por inspección del código.

## Datos reales vs limitaciones
- Real: candidatos (13), pendientes, peores actividades, planes, propuesta, compartir, SIE (sin SIE cargado en el dump: umbral 3.0 "referencia local provisional").
- `pending_grades` por candidato solo llega para los 8 primeros (backend): "Dato por completar" puede subestimarse para el resto; el detalle sí trae hasta 20 vía `plans/context`.
- No hay lista de años ni de períodos: Año y Período tienen una sola opción.
- "Ver apartado" muestra metadatos de documentos/reglas (no hay URL de archivo en `/sources`).
- Nombre abreviado por heurística (3.ª palabra = 1.er apellido si hay 4+ palabras).

## Archivos
Propios: `index.js`, `useSeguimiento.js`, `StudentTable.js`, `StudentDetail.js`, `PlanCard.js`, `KindPanel.js`, `dialogs.js`, `SeguimientoDialog.js`, `helpers.js`, `HeaderArt.js`, `Seguimiento.css`.
Compartidos tocados: ninguno (solo `SESION.md`, su casilla P4).

## Bugs vistos en otras partes
- En móvil (390 px) el rail lateral del chrome de EduApp se superpone al contenido (corta títulos y radios); no es de teacherAgent.
- Aparece "Documentos institucionales disponibles" del panel (P2) bajo las acciones: ok. El `Modal` común no admite formularios (por eso el diálogo propio).

## Próximos pasos
1. Probar E2E los flujos "No probado". 2. Valorar usar el contrato nuevo de P1 (`P1_AI/CONTRATOS.md` §3 y §3b: estados `requiere_apoyo|en_seguimiento|verificar_datos`, resumen con conteos) para sustituir la derivación en cliente y el límite de 8 pendientes. 3. `npm run build`. 4. Revisión multiángulo final.
