# PLAN MAESTRO — Agente docente MariAI 2.0 (sesión nocturna autónoma, 2026-12-11)

Fuente de verdad: este archivo + `SESION.md` (progreso real) + `docs/agente-docente/design/MariAI_Agente_Docente_Diseno_Funcional.docx`
(texto extraído en `docs/work/agente-docente/DISENO_TEXTO.md`) + las 4 maquetas (carpeta `maquetas/`).
Un agente nuevo debe poder retomar leyendo solo estos archivos.

## Objetivo
Llevar `#/agente-docente` a un resultado de primer nivel: las 4 pantallas de las maquetas
(Mi día · Preparar mi clase · Seguimiento y apoyo académico · Mis evidencias docentes) fieles en estructura y acabado,
con el comportamiento honesto y verificable del documento de diseño. Lo previo (rama `pablo`, de Pablo) tiene mucha
lógica pero la UI es un monolito de 2123 líneas, usa prompt()/alert, y no se parece a las maquetas.

## Repos (los tres en rama `pablo`; AI estaba en main y se pasó a `pablo` tracking origin/pablo)
- `EduApp_Frontend` — `src/views/teacherAgent/*`, `src/providers/teacherAgent/index.js`, `src/components/{Modal,DataSources}`
- `EduApp_Backend` — proxy `teacherAgentProxy` (no tocar salvo bug)
- `AI_MariAI/mari_ai_agent` — `app/teacher_agent/*`, `app/api/v1/endpoints/teacher_agent.py`, tests `tests/teacher_agent`

## Entorno de verificación (montado en esta sesión, NO en el repo)
- Postgres desechable puerto **5544**, db `aca_2` restaurada de `docs/agente-docente/data/aca_2.backup`, auth trust, usuario `postgres`.
  Datadir y scripts en el scratchpad de la sesión. NO usar el Postgres del sistema (5432; no hay credenciales y no se adivinan).
- Tests AI: `cd AI_MariAI/mari_ai_agent && TEST_DATABASE_URL=postgresql://postgres@127.0.0.1:5544/aca_2 python -m pytest tests/teacher_agent -q`
  Línea base al empezar: 3 fallos (2 por "sin prioridades" para docente 37, 1 por fuente DejaVu hardcodeada de Linux).
  Después de correr tests o uvicorn: `git checkout -- mari_ai_grado_academic/chroma.sqlite3` (Chroma lo modifica).
- **Docente con datos reales en este dump: `iddocente=27`** (20 cargas, 13 en riesgo, 27 notas bajas). El 37 NO tiene cargas aquí.
- AI: `python -m uvicorn app.main:app --host 127.0.0.1 --port 8000` (cwd `mari_ai_agent`).
- Proxy dev sin auth (imita teacherAgentProxy): `node <scratchpad>/devproxy.js` → `:5099`. FE dev con
  `REACT_APP_API_URL=http://localhost:5099` y `REACT_APP_API_VERSION=/` (archivo `.env.development.local`, gitignored).
- Sesión FE: se siembra `localStorage["persist:root"]` con `dataUser` (iddocente 27, nombres, session, uuid_institucion) y `authUser=true`.

## Alcance y decisiones (tomadas, no re-litigar)
1. Las maquetas mandan en estructura: encabezado de pantalla con título en mayúsculas + ilustración, barra azul de contexto con selectores,
   tarjetas de métricas, tablas, panel del asistente a la derecha. El chrome de la app (rail azul marino, cabecera con institución/Expira/usuario)
   ya lo pone el layout de EduApp: **no se reconstruye**; el workspace ocupa contenido + panel Asistente MariAI.
2. Sistema visual: el de EduApp (azul #0b4fb3-ish, fondos #f3f7fc, tarjetas blancas con radio 12–14, tipografía de la app). Tokens en un solo `teacherAgent.tokens.css`.
3. Honestidad del diseño: nada de cifras inventadas; datos de ejemplo rotulados; nota vacía = dato pendiente; avance documental ≠ calificación;
   preparado ≠ trabajado; sugerido ≠ reservado; sin promoción automática; sin asignar nota por IA.
4. Sin `prompt/alert/confirm`: todo con el `Modal` accesible existente (`src/components/Modal`, `src/hooks/useModal`).
5. Accesibilidad: foco visible, roles/aria, estados con texto además de color, `prefers-reduced-motion`, objetivos ≥ 40 px, móvil con alternancia "Mi tarea / MariAI".
6. Una sola revisión multiángulo AL FINAL (agentes separados en paralelo + regresión), por indicación del usuario. Sub-planes y sub-sub-agentes permitidos.
7. Nada de push/despliegue; commits locales solo al final y tras la revisión.

## Partes, dueños y "terminado"
| Parte | Alcance | Archivos propios | Terminado cuando |
|---|---|---|---|
| **P0 Refactor FE** (un agente, primero, sin cambio visual) | Partir el monolito en módulos | ver contrato abajo | `npm run build` OK, la app se comporta igual, `prompt/alert` sustituidos por Modal |
| **P1 AI/Backend** (en paralelo con P0) | Prioridades de Mi día con datos reales, endpoints que las maquetas necesitan, robustez Windows, tests verdes | `AI_MariAI/mari_ai_agent/**` | tests teacher_agent 100 % verdes; contratos nuevos documentados en `P1_AI/CONTRATOS.md` |
| **P2 Mi día + Panel Asistente + shell** | Pantalla 1 + panel derecho reutilizable | `views/teacherAgent/screens/MiDia/*`, `components/AssistantPanel/*` | Capturas 1440/1280/390 comparadas con maqueta 1 |
| **P3 Preparar mi clase** | Pantalla 2 (stepper 1·2·3, pestañas, bloques por momento, apoyos de accesibilidad, documentos de referencia, Descargar borrador / Revisar y guardar) | `screens/PrepararClase/*` | idem maqueta 2 + flujo real genera borrador |
| **P4 Seguimiento y apoyo** | Pantalla 3 (contexto, 3 métricas, tabla estudiantes, plan de apoyo, acciones) | `screens/Seguimiento/*` | idem maqueta 3 + plan se prepara con datos reales |
| **P5 Evidencias docentes** | Pantalla 4 (Decreto 1278, pestañas, métricas, matriz, vincular evidencia, consolidado) | `screens/Evidencias/*` | idem maqueta 4 |
| **P6 Secundarias** | Agenda/familias y POA con el mismo lenguaje | `screens/Agenda/*`, `screens/Poa/*` | consistentes, sin romper |
| **P7 Pulido studio-front** | Tras validar funcionalidad: craft, estados vacíos/carga/error, motion con propósito, tells de IA | transversal | sin objeciones del director de arte |
| **P8 Revisión final única** | Ángulos separados + regresión + better-interface | solo lectura | 0 hallazgos crítico/alto |

Cada agente de P2–P6 escribe su sub-plan `docs/work/agente-docente/<parte>/PLAN.md` ANTES de tocar código y un `REPORTE.md` al terminar,
y actualiza la sección "Progreso" de `SESION.md`. Pueden lanzar sub-subagentes con el mismo patrón.

## Contrato de estructura FE (P0 → P2..P6)
```
src/views/teacherAgent/
  TeacherAgentWorkspace.js        # solo composición: provider + layout + router interno por `view`
  teacherAgent.tokens.css
  state/TeacherAgentContext.js    # provider: dataUser, api, day, cargas, selección de contexto, modal helpers, chat
  state/useTeacherAgent.js
  layout/{Workspace,ScreenHeader,ContextBar,StatCard,StatusPill}.js + .css   # primitives compartidas
  screens/{MiDia,PrepararClase,Seguimiento,Evidencias,Agenda,Poa}/index.js
  components/AssistantPanel/
```
Las primitives (`ScreenHeader`, `ContextBar`, `StatCard`, `StatusPill`) las crea P0 con API fijada en `P0_REFACTOR/PRIMITIVES.md`; P2–P6 no las modifican sin avisar (añaden props compatibles).

## Vara de calidad (studio-front)
No "tell de IA" (emojis como iconos, tarjetas idénticas con la misma sombra, eyebrows en mayúsculas genéricos, degradados decorativos).
Jerarquía clara, una sola acción primaria por zona, copy en lenguaje cotidiano docente (es-CO), estados con texto, datos reales o rotulados como ejemplo.
