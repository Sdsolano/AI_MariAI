# Critico seguridad y backend (solo lectura) - 2026-12-11

Verificacion: `pytest tests/teacher_agent` con BD 5544 -> 52 passed (los puntos de la salida con `-p no:warnings`, sin linea resumen). `chroma.sqlite3` restaurado. El proxy Node no se ejecuto (solo lectura de codigo).

## Hallazgos

### S1 (ALTA) Path traversal en `teacherAgentProxy`: alcanza cualquier ruta de la AI con la llave interna
- `EduApp_Backend/src/api/routes/v1/admin/dashboard/chatbot/access/index.js`, `const path = req.params[0]` y `new URL("http://127.0.0.1:8000/api/v1/teacher-agent/" + path)`.
- Express decodifica `req.params[0]`, asi que `/teacherAgent/..%2f..%2fprediction/retrain` llega como `../../prediction/retrain`. `new URL` normaliza los `..` (verificado: `.../teacher-agent/../../chat/` -> `http://127.0.0.1:8000/api/chat/`).
- Escenario: cualquier docente autenticado llama rutas de la AI que no estan expuestas al exterior, por ejemplo `POST /api/v1/prediction/retrain`, `DELETE /api/v1/rag/documents/{id}`, `/api/v1/copilot/institutional/documents/upload` y `/api/v1/copilot/templates/upload`. La llamada lleva `X-Internal-Key`, y `forwardBody` aporta `db_url` y `iddocente`.
- Arreglo: validar `path` con una lista blanca, por ejemplo `/^[A-Za-z0-9_\-\/]+$/`, y rechazar `..`, `%`, `\`, `?` y `#`. Despues de construir la URL, comprobar `url.pathname.startsWith("/api/v1/teacher-agent/")`. Restringir tambien los metodos.

### S2 (ALTA, depende del despliegue) El middleware de llave falla abierto
- `app/copilot/permissions.py:35-69` y `app/main.py:64-66`. Sin `TEACHER_AGENT_INTERNAL_KEY`, `key_matches` devuelve True y solo hay un warning.
- `app/main.py:240` hace `uvicorn.run(host="0.0.0.0")`.
- Si la variable falta en produccion, H2 queda sin arreglar: cualquiera que llegue al puerto 8000 se declara `role=admin` o `coordinacion` y lee o escribe lo de cualquier docente.
- No encontre la llave en docker-compose, k8s ni ejemplos de .env (la busqueda por grep se interrumpio y no pude confirmarlo).
- Arreglo: exigir la llave cuando `ENV=production`, o negarse a arrancar sin ella. Hacer que el proxy falle con 500 si no tiene la variable en produccion. Documentar la variable en los ejemplos de .env y en k8s.

### S3 (MEDIA) La llave solo protege el prefijo `/api/v1/teacher-agent`
- `permissions.py` `InternalKeyMiddleware`, `_PROTECTED_PREFIX`.
- Con la llave definida, `/api/v1/copilot/*`, `/chat`, `/rag` y `/prediction` siguen abiertos para `role=docente` con un `user_id` arbitrario. Un docente ajeno puede leer datos de otro docente (IDOR) llamando directo a copilot en la AI si el puerto es alcanzable.
- Los roles elevados si dan 403, porque `resolve_actor` revisa `_trusted_call`.
- Arreglo: aplicar la llave a todo `/api/v1/*` excepto `/health`. Si eso rompe otros clientes legitimos de la AI (chatbot, prediccion), anotarlo como deuda explicita.
- Efecto menor: la excepcion `path.endswith("/health")` es demasiado amplia. Usar la ruta exacta.

### S4 (MEDIA) `update_evidence` acepta `plan_id` sin verificar pertenencia
- `service.py:1209-1250`: `setattr(row, "plan_id", ...)` con el valor del cliente, sin comprobar que el plan sea del mismo docente e institucion. `review_plan` si valida el `evidence_id` (`service.py:2750+`).
- Un docente puede enlazar su evidencia con el `plan_id` de otro. Si alguna vista resuelve el plan desde `evidence.plan_id`, expone titulo, meta o estudiante del plan ajeno. No lo verifique; el impacto real es bajo-medio.
- Arreglo: en `update_evidence`, cargar `TaPlan` y exigir el mismo `institution_id` e `iddocente`, o ignorar `plan_id` salvo en `review_plan`.

### S5 (BAJA) `reviewer` y validacion
- `update_evidence` guarda `reviewer` como texto libre del cliente, no la identidad del `actor`.
- Un coordinador puede escribir otro nombre de revisor, y la auditoria queda con el actor real.
- Arreglo: `reviewer = actor.user_id` (o el nombre de la sesion) cuando `status` es `validada` o `devuelta`.

### S6 (BAJA) Errores internos hacia el cliente
- `teacher_agent.py:1223` hace `except Exception as exc: raise HTTPException(400, detail=str(exc))` en `plans/prepare`. El proxy reenvia `err.body.detail`.
- Un error de SQLAlchemy puede mostrar el SQL y, en algunos drivers, host y datos de conexion.
- Arreglo: capturar `ValueError` solamente y dejar que lo demas devuelva un 500 generico.

### S7 (BAJA) Transiciones de cita
- `confirm_appointment` y `reschedule_appointment` no validan el estado previo: se puede confirmar una cita ya `reprogramada` o `confirmada`. `reschedule` acepta un `slot` sin validar el formato.
- Efecto: ruido de estado, sin fuga de datos.

### S8 (BAJA) Inconsistencia de la fuente unica de pendientes
- `followup._student_stats` y `_weakest_activities` no filtran `COALESCE(em.estado,'on')='on'` como si hace `pending.pending_rows`. Un estudiante retirado puede aparecer con notas pero sin pendientes.
- Es correccion de datos, no seguridad.

## Verificado sin hallazgo
- **Identidad en el proxy:** rol y `iddocente` salen del JWT y de `usua_usuarios`/docente. `db_url`, `institution_id`, `user_id` y `role` del cliente se descartan. Perfiles distintos de 1, 2, 4, 7, 8 y 9 reciben 403. El docente sin fila de docente recibe 403. `iddocente` ajeno solo lo acepta un rol elevado.
- **Fallback del proxy:** si `resolverSesion` falla, devuelve 401. No hay `defaultDbUrl` en este camino. El `req.body.session` lo sobreescribe el middleware `auth` con el payload del JWT, no el del cliente.
- **Compatibilidad con el front:** el front enviaba `uuid_institucion` o `"default"` como `institution_id`, y ahora sale de la sesion. No encontre un flujo que se rompa. No verifique que `session.uuidinstitucion` coincida con `dataUser.uuid_institucion` en bases con datos previos en `ta_*`.
- **Comparacion de la llave:** `hmac.compare_digest` en tiempo constante. `/health` queda excluido. No se compara con `==`.
- **Aislamiento por docente e institucion:** en `app/api/v1/endpoints/teacher_agent.py`, todos los ids de borrador, evidencia, plan, cita, acuerdo, POA, entrega, sesion y tarea pasan por `institution_id` y `_assert_teacher(row.iddocente)` o `_get_draft`. `draft_preview` verifica a traves de `_get_draft`.
- **Vinculos entre entidades:** `link_evidence` y `review_plan` validan que el borrador y la evidencia sean del docente. `prepare_student_plan` limita al estudiante a `teacher_students`.
- **SQL:** `pending.py`, `followup.py`, `priorities.py` y `evidence_panel.py` usan `text()` con parametros enlazados. Las f-strings solo interpolan fragmentos constantes (`_NAME_SQL`, `scope`).
- **Descargas:** `_safe()` deja el nombre en ASCII alfanumerico, sin separadores de ruta. `Content-Disposition` es seguro. No hay `open()` ni lectura de rutas a partir de `file_ref` o `source_ref`.
- **Reglas de producto:**
  - Las citas quedan `propuesta` y no se reservan sin `approve`.
  - `send_delivery` exige `approve` y `verified_received`.
  - `share_plan` solo crea un borrador.
  - Cerrar un plan exige evidencia.
  - La IA no asigna notas.
  - `validada` y `devuelta` requieren rol evaluador.
  - Un registro de clase exige el borrador `ejecutado` (preparado distinto de trabajado).
- **Null contra 0:** `raise_errors`, `errors` y `partial` evitan el 0 falso. `retire_stale_native` no cierra tipos cuya consulta fallo (`skip_kinds`).
- **Datos de estudiantes:** todas las consultas filtran por `ga.iddocente`. La vista `followup` abrevia nombres. No encontre exposicion extra.
