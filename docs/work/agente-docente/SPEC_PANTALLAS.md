# SPEC de pantallas (transcripción fiel de las 4 maquetas; ver `maquetas/*.webp`)
Layout común: [rail azul marino + cabecera = chrome de EduApp, NO se rehace] · centro (tarea) · panel derecho "Asistente MariAI 2.0" (~340 px, tarjeta blanca, borde suave).
Cada pantalla: `ScreenHeader` (título MAYÚSCULAS bold + ilustración line-art azul/amarillo a la derecha del título) → `ContextBar` (barra azul #0b57b0-ish con icono+título; fila blanca de selectores etiquetados) → contenido.
Estilo: azul institucional (barras y botón primario), fondo gris-azulado muy claro, tarjetas blancas radio 12–14 con sombra suave, píldoras de estado con texto (amarillo = requiere apoyo/pendiente, verde = vinculada/en seguimiento/validada, azul = info), iconos de línea (tabler/MUI), tipografía de la app. NO emojis. Los textos de las maquetas son DATOS DE EJEMPLO: la app muestra datos reales (docente 27 en el dump) o estados vacíos honestos.

## 1. Mi día ("MI DÍA COMO DOCENTE")
- ContextBar "Contexto de la planilla": Año lectivo · Jornada · Curso · Asignatura · Período.
- Banner azul claro: saludo "Hola, {nombre}, aquí tienes un resumen de tu día y tus prioridades."
- (Diseño §1) Hasta 3 prioridades reales, cada una con origen y acciones Hacer ahora / ¿Por qué aparece? / Recordarme después / Ya lo resolví / No corresponde. Se muestran como franja "Prioridades de hoy" bajo el saludo SOLO si existen.
- 3 tarjetas de acceso permanente (icono en recuadro azul claro, título, 1 línea de siguiente acción, píldora opcional, botón primario ancho con flecha): Preparar mi próxima clase (tema · n sesiones) → Preparar; Acompañar a mis estudiantes (píldora "N requieren apoyo") → Revisar; Mis compromisos (n tareas del POA) → Ver agenda. (La 4ª tarjeta "Preparar mi evaluación" del dato actual se accede por el rail/links o como cuarta tarjeta compacta.)
- Panel "Agenda de hoy" (cabecera azul con icono): filas con chip de hora, icono, título, subtítulo, chevron.
- Panel "Planeación y evidencias": donut con % "Completado" (SOLO seguimiento documental) + lista ✓ planeaciones completadas / ✓ evidencias registradas / reloj pendiente.
- Asistente: robot ilustrado grande + burbuja "¿Qué necesitas resolver hoy?"; 3 filas de acción (Preparar mi clase, Crear una guía, Revisar pendientes); input "Escribe o dicta tu solicitud" + mic + enviar.

## 2. Preparar mi clase
- ContextBar "Planificación académica": Año lectivo · Grupo · Asignatura · Período.
- Stepper de 3 píldoras conectadas: 1. Contexto (✓ hecho) — 2. Preparación (activa) — 3. Revisar.
- Pestañas: Secuencia didáctica | Guía del estudiante.
- Tarjeta secuencia: icono documento, "Secuencia didáctica: {tema}", "Propósito: …", chips "N sesiones" "N minutos", botón Editar (outline). Tres filas: Inicio/Desarrollo/Cierre (icono + nombre + chip de minutos + descripción). Columna derecha "Apoyos de accesibilidad": Apoyo visual ✓, Práctica guiada ✓, Reto adicional (reloj = por incluir).
- Barra "Documentos de referencia:" chips Malla curricular · Plan de área · SIE (con disponibilidad/vigencia real; si falta: "Pendiente de contrastar con la malla institucional").
- Acciones: Descargar borrador (outline) · Revisar y guardar (primary ✓).
- Asistente: "¿Qué apoyo necesita tu grupo?" + opciones Reforzar saberes previos / Más práctica guiada / Continuar según la malla; conversación con burbujas y hora; input "Escribe un mensaje…" + mic.
- Reglas §3: una pregunta por turno; borrador + fuentes + decisiones pendientes; verificación antes de guardar; preparado ≠ trabajado.

## 3. Seguimiento y apoyo académico
- ContextBar "Contexto de seguimiento" + "Última actualización: hoy, hh:mm": Año lectivo · Curso · Asignatura · Período.
- 3 StatCards: N Requieren apoyo · N Planes en seguimiento · N Dato por completar (warning).
- Panel "Estudiantes y seguimiento" con buscador "Buscar estudiante…". Tabla con selección tipo radio: Estudiante | Aprendizaje por fortalecer | Estado (Requiere apoyo / En seguimiento / Verificar datos) | Próxima acción (Preparar plan primary / Revisar avance outline / Revisar registro outline).
- Detalle del seleccionado: "{Estudiante} | Plan de apoyo: {aprendizaje}"; columnas Meta del plan · Ejercicio guiado · Fecha de revisión; botones Preparar actividad (primary) · Proponer cita familiar (outline).
- Pie: "Datos de ejemplo." SOLO si son de ejemplo; con datos reales se muestra la fecha de corte.
- Asistente: "Primero revisemos los datos y los criterios del SIE."; tarjeta "SIE vigente — Sistema Institucional de Evaluación" [Ver apartado ↗]; "Puedo ayudarte a preparar un apoyo y revisar su resultado."; acciones Crear plan de apoyo / Revisar información / Agendar seguimiento.
- Reglas §4: nota vacía = dato pendiente; umbrales del SIE vigente; alertas con factores observables y corrección de datos; sin promoción automática; PDM/PDD/PMI separados.

## 4. Mis evidencias docentes
- ContextBar "Portafolio de evidencias — Evaluación de desempeño docente (Decreto 1278)" + info "Decreto 1278": Año · Tipo de evaluación · Docente.
- Pestañas: Contribuciones | Evidencias | Plan de desarrollo.
- 3 StatCards: N soportes vinculados · N por revisar (warning) · N por completar.
- "Matriz de evidencias": Competencia (icono) | Evidencia | Estado (Vinculada ✓ verde / Falta soporte amarillo / Por revisar amarillo / Validada ✓ verde) | Acción (Revisar / Completar / Abrir / Ver).
- Pie: aviso "El avance documental no equivale a una calificación." + Preparar consolidado (primary) · Ver faltantes · Exportar matriz.
- Asistente: mensaje contextual ("Tu guía está preparada. Falta registrar su aplicación y sus resultados."), "Vincular evidencia": tipos Registro de clase / Muestra de trabajo / Resultado observado, botón Vincular soporte (primary) y Ver criterios acordados; "Fuente: Protocolo institucional."; input + mic.
- Reglas §7–8: sin nota por IA; evidencia sugerida≠validada; el evaluador conserva la valoración; competencias 70 % funcional / 30 % comportamental como referencia (Decreto 3782, Guía 31) sin inventar el protocolo de la entidad territorial.
