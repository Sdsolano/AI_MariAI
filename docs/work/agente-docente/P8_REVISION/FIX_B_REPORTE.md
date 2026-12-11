# FIX_B — H2, H4, M9 (mutaciones), M14

## Modelo de confianza (H2)
- Backend (`EduApp_Backend/.../chatbot/access/index.js`, `teacherAgentProxy`): la identidad sale
  de la sesión del JWT (`resolverSesion(req)`), nunca del cliente. Se ignoran `role`, `user_id`,
  `iddocente`, `institution_id` y `db_url` del body/query. `db_url` = `generateDbUrl(session)`,
  institución = `uuidinstitucion` de la sesión. Rol = mapeo de `usua_usuarios.idperfil`
  (`obtenerIdPerfil`): 1/8 -> admin, 2 -> docente, 4/9 -> coordinacion, 7 -> rectoria; otros -> 403.
- Docente: `iddocente` = `obtenerIdDocenteDeSesion`; `user_id` = ese mismo id. Coordinación,
  rectoría y admin: `user_id` = usuario de la sesión y se acepta `iddocente` del cliente (lectura).
- Backend -> AI: cabecera `X-Internal-Key` con `TEACHER_AGENT_INTERNAL_KEY` (env; no se imprime).
- AI (`app/copilot/permissions.py`): `InternalKeyMiddleware` (ASGI, registrado en `app/main.py`).
  Con la variable definida: 401 en `/api/v1/teacher-agent/*` sin llave correcta (salvo `/health`) y
  `resolve_actor` da 403 a roles elevados en llamadas no firmadas (también rutas copilot). Sin la
  variable (dev/tests/devproxy): comportamiento anterior, con un warning en el log. Comparación en
  tiempo constante.
- Despliegue: definir la MISMA `TEACHER_AGENT_INTERNAL_KEY` en backend y AI. Si no se define en
  producción, el rol declarado por el cliente sigue siendo aceptado por la AI.

## H4
- `assert_can_review` (coordinacion/rectoria/admin) en `permissions.py`. `PATCH /evidence/{id}`
  exige revisión para `validada`/`devuelta` (403 en español: "La validación la hace la persona
  evaluadora…"); el docente solo `por_revisar`. Excepción deliberada: descartar una sugerencia propia
  (`sugerida -> devuelta`) sigue permitido y no sella `reviewed_at`.
- FE `DetailDialog.js`: prop `canReview` (default false); sin ella no hay Validar/Devolver y se
  muestra "La validación la hace la persona evaluadora."; queda Enviar a revisión.

## M9 (mutaciones)
- Enlazar por `evidence_id` sobre fila `validada` -> 400 con mensaje; al re-vincular
  (`sugerida/devuelta -> vinculada`) se limpia `reviewed_at`; dedupe solo con `ref_key` no vacío.
- tz: `update_evidence` guarda `_now()` y hace `refresh` (la respuesta ya sale naive como en
  recargas); `_evidence_out` normaliza cualquier aware a naive. `reviewed_at` se limpia al volver a
  `vinculada/por_revisar/sugerida`.

## M14
- Nuevo `app/teacher_agent/evidence_states.py` (`EVIDENCE_TO_REVIEW=("por_revisar",)`,
  `EVIDENCE_TO_COMPLETE`, `REVIEW_DECISIONS`). Usado en service.py (conteo del día), evidence_panel.py
  y assistant.py. Cambio de comportamiento: Mi día ya no cuenta `sugerida`/`vinculada` como "por
  revisar" (solo `por_revisar`).

## Tests
- Nuevo `tests/teacher_agent/test_permissions.py` (13): docente A vs B (lectura/escritura),
  coordinación lee, admin del cliente rechazado con llave configurada (401, llave errónea 401,
  firmada 200, health público), `resolve_actor` 403 en no confiable, H4 (403 docente, reviewer ok,
  descarte), M9 (validada bloqueada, re-link limpia reviewed_at, ref vacío no bloquea).
- Existentes ajustados: las validaciones en `test_teacher_agent.py` / `_extended.py` ahora usan rol
  `coordinacion`.
- `pytest tests/teacher_agent` (sin `test_p8_pending.py`, del otro agente, en curso): 39 passed.
  chroma.sqlite3 restaurado.

## No probado
- El proxy Node no se ejecutó (sin tests/lint en el backend; solo `node --check` OK). Requiere
  probar con login real: mapeo de perfiles, `obtenerIdDocenteDeSesion`, y que el FE no dependa de
  enviar `db_url`/`institution_id` (ahora se ignoran).
- El devproxy de desarrollo sigue inyectando identidad por su cuenta (sin llave).
- ESLint del FE: solo parseo con babel (CRA lint no se ejecutó).
- Sin test del descarte `sugerida->devuelta` por coordinación (da 403 por assert_can_write).
- Nada committeado.
