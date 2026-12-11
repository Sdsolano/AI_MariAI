# CRITICO_FRONTEND — revisión crítica del FE (solo lectura), 2026-12-11

Alcance: diff sin commit de `EduApp_Frontend` (`src/views/teacherAgent`, `src/providers/teacherAgent`, `src/components/{Modal,DataSources,chatBot}`) leído contra `P1_AI/CONTRATOS.md` ("Cambios P8") y los reportes FIX A/B/C.
ESLint (`eslint-config-react-app`) sobre `views/teacherAgent` y `providers/teacherAgent`: 0 errores, 0 warnings. No se levantó servidor ni build.
Rutas relativas a `EduApp_Frontend/src/views/teacherAgent` salvo que se indique.

Resumen: 1 alta, 8 medias, varias bajas. Ningún crash ni pérdida de datos. La alta es que el FE no consume ninguno de los contratos nuevos de P8.

## ALTA

**A1. El FE no consume ningún contrato nuevo de P8; muestra conteos truncados y "0" cuando el dato falló.**
Un grep de `pending_count`, `registros_pendientes_count`, `*_truncated`, `errors`, `partial`, `due_kind` y `records_updated_label` en `views/teacherAgent` devuelve cero usos. Solo se lee `records_updated_at`.
- `screens/Seguimiento/helpers.js:198` (`deriveStatus`), `dialogs.js:64`, `StudentTable.js:146` y `Agenda/agendaModel.js:77` calculan pendientes con `(candidate.pending_grades || []).length`. El backend ahora trunca ese detalle a 6 y `pending_count` es el total.
  Escenario: un estudiante con 10 notas vacías y 7 registradas da `pending=6`. Como `6 > 7` es falso, queda como "Requiere apoyo" y no como "Verificar datos", y la tabla dice "6 notas vacías".
- `Seguimiento/StudentDetail.js:51-87`: la pastilla "N sin registrar" se capa en 20 (detalle de `/plans/context`) y `Y N más` calcula `pending.length - 6` sobre una lista ya truncada.
- `StudentDetail.js:58`: si la consulta de pendientes falló, `pending_count` es `null` y `pending_grades` queda vacío. Se pinta "No hay alertas ni datos pendientes para este estudiante." Es tranquilidad falsa, justo lo que M10 quería evitar.
- `Seguimiento/dialogs.js:623`: `pending_grades_count ?? 0` muestra "0" cuando es `null` (falló).
- `MiDia/adaptDay.js:186-188`: `?? 0` en planeaciones, evidencias y pendientes. `Evidencias/index.js:373-384`: `metrics.*.count ?? 0`.
- Ninguna pantalla lee `errors` ni `partial` de `/day`, `/followup` ni `/plans/*`. Las tarjetas de Mi día sí degradan bien con `null` (`number()` en `adaptDay.js:38`), pero el docente nunca ve un aviso de "dato parcial".
Arreglo:
- Un helper `pendingCount(candidate)` que devuelva `pending_count ?? pending_grades_count ?? null`, usado en las 5 ubicaciones. Con `null`, mostrar "sin datos" y no clasificar como "datos".
- Un banner `partial` en Mi día y Seguimiento (`meta.errors.pending`, `meta.errors.risk`).
- Usar `*_truncated` para el texto "y N más".

## MEDIA

**M1. `Guardar cambios` y `canReview` en Evidencias (H4).**
- `Evidencias/DetailDialog.js:~100-110`: "Guardar cambios" envía `status: item.status`. En una evidencia `devuelta` el docente manda `status: "devuelta"`, y el backend (`endpoints/teacher_agent.py:420-426`) exige `assert_can_review` (solo se exceptúa `sugerida→devuelta`). Resultado: 403 "La validación la hace la persona evaluadora…" al guardar observaciones.
  Arreglo: si `!canReview` y el estado está en `{validada, devuelta}`, no enviar `status` y dejar solo "Completar soporte". Alternativa: ocultar el botón.
- `Evidencias/index.js:643` no pasa `canReview`: es siempre `false`, así que el rol evaluador no puede validar desde esta UI. El proxy ya no confía en `role` del cliente (`providers/teacherAgent/index.js:48` sigue enviando `role: "docente"`, ahora inofensivo). Para habilitarlo hay que exponer el rol de sesión (por ejemplo, `perfil` en `dataUser`) o un campo del `/evidence/panel`. Hoy es código muerto.

**M2. `due_kind` y fechas de corte ignorados.**
- `MiDia/adaptDay.js:214-220` y `MiDia/index.js:397-401`: `dueLabel` rotula `Vencida el …` / `Vence el …` usando solo `overdue`. Para `due_kind: "period_end"` (riesgo, notas bajas) debe decir "Corte del periodo: …" y no pintar `.is-late`. El backend lo pide explícitamente en `CONTRATOS.md`. `oldest_pending` pide "Pendiente desde …".
- `adaptDay.js:128-144` (`dayCutoff`) y `Seguimiento formatCutoff` formatean `records_updated_at` en la zona del navegador. Usar `records_updated_label` (hora de Colombia, ya calculada) con el ISO como respaldo.

**M3. Evidencias: un fallo parcial se presenta como estado vacío o como error total.**
- `Evidencias/useEvidencias.js:37`: si `listEvidence` falla, `setItems([])` deja `noSupport === true` (`index.js:297`) y se muestra "Tu carpeta de evidencias está vacía" aunque el panel sí cargó.
- `useEvidencias.js:30-34`: una recarga silenciosa tras guardar (`load({silent:true})`) que falla pone `status="error"` y reemplaza el panel entero, aunque el guardado fue exitoso.
Arreglo: en recarga silenciosa conservar los datos y avisar con un `role="status"`. Conservar el estado `error` de items por separado.

**M4. Estado de localStorage no segmentado por usuario y redirección al montar.**
- `PrepararClase/usePrepararClase.js:5-7,156-214` y `state/TeacherAgentContext.js:191,200` (`ta_session_id`, `ta_draft_id`, `ta_draft_cache`, `ta_chat_draft`) no incluyen `iddocente`.
  Escenario en un PC compartido: el docente B entra, `getDraft` del id de A falla (403/404) y cae a `readCache()`, que muestra el borrador completo de A (`setFromCache(true)`). Es fuga de datos de un docente a otro.
  Además, cualquier borrador o sesión guardados llaman `setView("preparar")` después de mostrar Mi día, y el efecto se reejecuta si cambia la identidad de `dataUser`.
- Carrera: la restauración (async) puede pisar con `setGuided(sesión vieja)` una sesión nueva creada por `startGuided` desde Mi día en ese lapso.
Arreglo: prefijar las claves con `iddocente`, no usar `cache` si el id no pertenece al docente, y no forzar `setView` salvo que el usuario esté en la vista por defecto sin interacción.

**M5. Claves de idempotencia reutilizadas con cargas distintas.**
- `Agenda/index.js:~111-112` (`createKey`, `actaKey`): solo se renuevan tras éxito. Si el primer intento falla (red) y el docente edita estudiante o motivo y reenvía, la misma clave puede devolver la cita anterior, o ninguna.
- `usePrepararClase.js:286-307` (`answerKeyRef`): tras un error, si el docente elige otra opción se reutiliza la clave de la anterior. `startGuided` (l.246) tampoco la limpia; solo `resetFlow` lo hace.
Arreglo: derivar la clave de la carga útil, como ya hace `withIdempotency` en el provider para plan y evidencia, o regenerarla cuando cambie el payload.

**M6. Carreras de requests en el provider.**
- `state/TeacherAgentContext.js:163-172` (`loadDay`): sin secuencia. Dos cambios rápidos de período dejan que la respuesta vieja gane. Si el nuevo período falla (`dayError`), se sigue mostrando el `day` del período anterior bajo el selector del nuevo y el aviso dice "muestro la última información cargada". Es engañoso: añadir `seq` y limpiar `day` al cambiar de período.
- Sin guardia de secuencia también: `Agenda/index.js:~97-120` (`load`, `loadReminders` al cambiar `days`), `usePrepararClase.js:63-79` (`loadPrepCtx`), `useSeguimiento.js:221-232` (`loadCourseContext`), `loadPlans` y `loadEvidence`.
- `PrepararClase`: hay dos fuentes del período (`prepare.periodId`, fijado desde el primer `prepare/context`, y `periodId` de Mi día). `buildContext` (l.228) usa la de `prepare`, así que una selección hecha en Mi día no llega a la secuencia.

**M7. Rendimiento: `chatInput` y el `value` del contexto.**
- `TeacherAgentContext.js:340`: el objeto `value` no está memoizado y `chatInput` vive en el provider. Cada tecla en el chat re-renderiza toda la pantalla activa y el panel, y hace `localStorage.setItem` (l.199-201) por tecla.
  Arreglo: `useMemo` en `value`, mover `chatInput` al `AssistantPanel`, o separar el contexto del chat. Aplicar debounce a la escritura en localStorage.
- Requests duplicadas al montar: `useSeguimiento.js:106-110` lanza `loadCandidates` antes de que llegue `day` (período `undefined`) y otra cuando llega, con la primera aún en vuelo (`loadedKey` está vacío). `Agenda/index.js:138-151` hace lo mismo con `periodId`. `listEvidence` se pide de nuevo en Seguimiento, Evidencias y Agenda.
  Arreglo: esperar a `day?.context?.periodo?.id` antes de pedir, o aceptar que el provider ya lo tenga.
- Efectos con `dataUser` completo como dependencia: todo se recarga si cambia la identidad del objeto en Redux. Usar `dataUser?.iddocente` y `dataUser?.session`.

**M8. Doble acción y accesibilidad en Mi día y los modales.**
- `MiDia/index.js:192-206` (`doNow`) y `:208-222` (`openDialog('why')`): sin estado de ocupado. Un doble clic manda dos `hacer_ahora`. Arreglo: `busyId`.
- `MiDia/index.js:405-411`: el botón "Ver por qué" tiene `min-height: 32px` (`MiDia.css:153`), por debajo del objetivo de 40 px.
- `MiDia/index.js:417-436`: el menú usa `aria-haspopup="true"` sin `role="menu"` ni `menuitem`, no cierra al hacer clic fuera, no mueve el foco ni lo devuelve, y no navega con flechas.
- `src/components/Modal/Modal.js` (sin cambios): el Enter global confirma aunque el foco esté en "Cancelar" (M6 residual del REPORTE). Afecta al `confirm` de `goPrepare` ("Preparación en curso"), que además arranca una nueva preparación. Falta focus trap y devolver el foco.
  `Modal/useModal.js:24-37`: un segundo `openModal` mientras hay uno abierto sobrescribe `resolve`, y la promesa del primero nunca se resuelve (el `await` queda colgado). Arreglo: resolver `null` el anterior antes de abrir otro.

## BAJA

- `Seguimiento/index.js:138`: `…para ${row.label} Revísalo` no tiene punto entre las dos oraciones.
- `Seguimiento`: `listPlanCandidates` usa `limit: 40` (provider `index.js:~143`) sin total ni aviso. Con más de 40 estudiantes bajo umbral la tabla se corta en silencio y `stats.total` reporta la cifra truncada.
- `PrepararClase/model.js:155-156`: "Generada con IA y datos del curso" / "…sin IA". Es honesto, pero es jerga de IA. Proponer "Armada por MariAI con los datos del curso" / "Armada solo con los datos del curso".
- `components/DataSources/DataSources.css:134`: carácter tipo emoji (⚠) en CSS. El resto de emojis de `DataSources.js` sí se retiró.
- `Agenda/index.js`: los acuerdos (`agreements`) solo viven en estado local. Al recargar, la cita confirmada vuelve a ofrecer "Registrar acuerdos" y puede crear un acta duplicada. Falta leer el acta existente desde el backend.
- `useSeguimiento.js:182-190`: `stats.seguimiento` cuenta planes abiertos sin respetar el filtro de asignatura, a diferencia de `apoyo` y `datos`.
- `usePrepararClase.js:556-560`: `reviewAndSave` abre el diálogo de guardado aunque `verifyDraft` haya fallado (devuelve `null`).
- Emojis en el FE revisado: ninguno en `.js`. Sin hallazgos de claves de lista con índice problemáticas: las `key={i}` son listas estáticas o de solo lectura. El editor `Dialogs.js:112` usa índice sobre una lista de longitud fija, sin reordenar.
- `React.StrictMode`: no se evaluó (no se ejecutó la app).

## M5 del REPORTE — capacidades eliminadas y camino barato para reponerlas
1. POA "Preparar reunión": el backend sigue soportando `preparar_reunion`. Basta un botón en `Poa/index.js` (~168-172) que llame `api.poaAction(dataUser, id, "preparar_reunion")` y muestre el texto devuelto. Coste bajo.
2. DOCX de la matriz de evidencias: cambiar `useEvidencias.js:98-101` a `exportMatrix(fmt)` con `api.exportEvidence(dataUser, fmt)` y añadir el botón "Word". Coste bajo; confirmar que `/evidence/export` acepta `fmt=docx`.
3. "Cambiar dificultad" y "Adaptar para imprimir": añadir a `QUICK` (`usePrepararClase.js:471`) con `draftAction("change_difficulty", {…})` y `adjust("adaptar_imprimir", …)`, más dos chips en `AssistantPanel` o `PrepararClase`. Coste bajo a medio.
4. "Preparar PDM por nombre": `api.preparePlan(dataUser, nombre, {…})` acepta `student_ref` libre. Basta un campo de texto en el diálogo `choose` (`Seguimiento/dialogs.js`). Coste medio.
5. "Recordarme después" ya no manda nota: NO es una regresión. El backend ignora la nota en `recordarme` (`service.py:674-677`, `remind_at = _now() + 1 día`). Se puede tachar de M5.
