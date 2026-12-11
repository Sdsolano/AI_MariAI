# Crítico visual / UX en navegador (2026-12-11)

Alcance: Mi día, Preparar clase, Seguimiento, Evidencias, Agenda y POA, con el docente 27 (perfil "Docente"), a 1440x900 y 390x844, en el navegador integrado. Se recorrió el flujo real de cada pantalla.

Entorno: AI :8000, el FE :3001 y un proxy :5099 YA estaban levantados por otros procesos, así que se reutilizaron y NO se apagaron. Solo se arrancó (y se paró) un devproxy propio. Postgres :5544 ya estaba arriba y se dejó así. Chroma restaurado con git checkout.
Limitación: el panel integrado devuelve capturas de baja resolución (800x500). El juicio de acabado fino se apoya también en el DOM y en comprobaciones por script.

## Comprobaciones transversales
- Sin "NaN", "undefined", "[object Object]" ni 0 falsos en ninguna de las 6 pantallas, ni en 1440 ni en 390.
- Sin scroll horizontal de página (solo la barra de pestañas internas desliza en móvil, a propósito).
- Consola: 0 errores propios de teacherAgent. Solo ruido del chrome de EduApp (props SVG strokeLinecap, CModal size="md", 404, WebSocket undefined). Red: todos los endpoints teacherAgent respondieron 200.
- Diálogos con request en vuelo cerrados con Escape (preparar plan, vincular soporte, enviar a revisión, "dejar como propuesta", registrar compromiso POA): ninguno rompe la pantalla, y el resultado se aplica bien (H1 verificado).
- Evidencias como docente: no aparece ningún botón Validar ni Devolver (ni en la matriz ni en el detalle). Aparece "Aún no está validada. La validación la hace la persona evaluadora." Correcto.
- Foco vuelve al disparador tras cerrar "¿Por qué aparece?".
- Móvil: alternancia "Mi tarea / MariAI" funciona; la tabla de Seguimiento pasa a tarjetas; sin solapamientos propios.

## Notas por pantalla (1-10, frente a la maqueta)
| Pantalla | Nota | Qué la separa de la maqueta |
|---|---|---|
| Mi día | 8 | La maqueta cabe en una pantalla y es de un vistazo. Aquí la franja "Prioridades de hoy" (3 filas con texto largo) empuja las 3 tarjetas y la agenda bajo el pliegue a 1440x900. Agenda y donut quedan en estado vacío honesto (0 %, sin horario), lo cual es correcto pero sin la riqueza visual de la maqueta. Falta la jerarquía "una sola cosa primero". |
| Preparar mi clase | 8 | Muy cerca: stepper, pestañas, Inicio/Desarrollo/Cierre con minutos, interruptores de apoyos, documentos de referencia. Diferencias: la tarjeta "Fuentes y límites" usa un color heredado azul claro (rgb 144,202,249) ilegible sobre blanco. El texto del borrador de respaldo suena a plantilla ("Comprender y explicar el tema con palabras propias en Teorema de Thales"). |
| Seguimiento | 9 | La más fiel: 3 StatCards, tabla con radio, píldoras de estado, detalle del plan, SIE vigente. Extras (pestañas Del estudiante/docente/institucional, botón Actualizar) no están en la maqueta pero encajan. |
| Evidencias | 8 | Fiel en estructura. Con docente sin datos arranca en estado vacío, correcto. La barra azul de contexto parte en 2 filas ("Última actualización" y "Decreto 1278" bajan), distinta de la maqueta. Ícono extraño (flechas arriba/abajo) a la derecha de las pestañas. |
| Agenda | 7 | Lenguaje consistente, flujo claro. El stepper de 9 pasos en una tarjeta estrecha se ve apretado y parte palabras ("compromiso/s"). |
| POA | 7 | Limpia, con estado vacío útil. Una píldora desborda su tarjeta. |

## Bugs / hallazgos (con pasos)
Sin críticos ni altos nuevos.

### Media
1. **El historial del chat se mezcla entre pantallas.** Pasos: Seguimiento > Preparar plan (el asistente dice "Preparé un borrador del plan de apoyo...") > ir a Preparar clase, Evidencias, Agenda o POA. El mensaje del plan sigue en el panel del asistente de las demás pantallas, donde no viene a cuento. Hay que separar el historial por pantalla o rotularlo.
2. **Contraste ilegible en "Fuentes y límites" (Preparar clase, borrador y guardado).** Los textos de "Datos y fuentes consultadas", las fuentes y las limitaciones están en rgb(144,202,249) sobre blanco (~1.7:1). Es el componente heredado DataSources sin tokens.
3. **Pastilla desbordada en POA.** "Seguimiento documental, no calificación de calidad pedagógica" está en `white-space: nowrap` (417 px de texto en una caja de 276 px) y se recorta en el borde de la tarjeta "Cómo se calcula".
4. **El borrador de respaldo se contradice.** Con 27 estudiantes bajo 3,0 y 2 fuentes cargadas, el pie del borrador dice "No encontré datos académicos suficientes para esta clase". Además la verificación marca "Cumple / Sin bloqueos" en propósito, criterios y evaluación sobre un borrador generado sin IA, sin malla y con 0 fuentes vigentes. Es generoso con el "Cumple" frente al principio de honestidad.
5. **Cifras que difieren entre pantallas (H3 sigue visible).** Mi día: "13 en riesgo · 426 registros pendientes". Seguimiento: "5 Requieren apoyo / 7 Dato por completar". Evidencias: "Ver faltantes (9)" frente a la tarjeta "7 por completar" (suma 7 sin soporte + 2 brechas de calidad de la competencia ya vinculada). Se puede explicar, pero el docente verá números distintos para lo mismo.

### Baja
6. Seguimiento, diálogo "Preparar plan de apoyo": la lista de actividades muestra la misma fila duplicada ("2,3 · Matematicas: evaluación 1" dos veces).
7. Seguimiento: el detalle del plan muestra el nombre completo y en mayúsculas ("LUIS DANIEL TEJEDOR VAZQUEZ"), mientras la tabla abrevia ("Luis T."). "Responsable: Docente 27" es un identificador interno, no un nombre.
8. Formato numérico inconsistente: "nota 2.3" / "promedio 3.9" (punto) frente a "2,3" y "3,0" (coma) en el resto.
9. Agenda: el campo "Acudiente" (nombre) es obligatorio pero no lo marca ni lo menciona el texto de ayuda del botón ("Completa estudiante, acudiente verificado y motivo"). El botón queda deshabilitado sin explicar por qué.
10. Agenda: "Viernes, 4 De Diciembre" (mayúscula en "De"); los recordatorios "Próximos 3 días" son tareas "Vencido" del 4 de dic. El texto de la invitación muestra horas en ISO ("2026-12-14 07:00").
11. Agenda: el stepper de 9 pasos parte palabras en la tarjeta estrecha.
12. Evidencias: barra de contexto en 2 filas; glifo suelto de flechas junto a las pestañas.
13. Mi día en móvil: ContextBar apila 5 selectores en una columna (largo scroll antes del saludo).
14. Mi día: "Hola, Medina" usa el apellido (el nombre en sesión es de prueba; confirmar qué campo se muestra con datos reales).
15. Seguimiento: "Última actualización: 26 oct 2026" (fecha de corte de datos) frente a "hoy" en la maqueta. Es honesto, pero puede confundirse con un dato obsoleto.
16. Con una prioridad ya iniciada ("En preparación"), el botón "Hacer ahora" redirige a la pantalla destino sin avisar de que la prioridad queda abierta; sin problema funcional.

## Veredicto
- Lista para commit del lado visual/funcional: **sí, con reservas**. Los 4 bloqueantes H1-H3 de la ronda 2 relacionados con FE se comportan bien (H1 verificado como arreglado; permisos de Evidencias correctos). Los hallazgos medios 1-3 son arreglos de CSS/estado de poca complejidad, conviene resolverlos antes o dejarlos anotados. H2 (autorización en el proxy) y H3 (definiciones de pendientes) siguen siendo del backend y no se pueden comprobar desde el navegador.
- Notas: Mi día 8, Preparar 8, Seguimiento 9, Evidencias 8, Agenda 7, POA 7.
