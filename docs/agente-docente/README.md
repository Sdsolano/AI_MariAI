# MariAI · Agente docente (`#/agente-docente`)

Documento de continuidad para quien retome el trabajo desde otro equipo.

## Dónde está el código (rama `pablo`)

El monorepo local `EduApp/` agrupa **tres repositorios Git independientes**. El trabajo del agente docente vive en la rama **`pablo`** de cada uno (también en `origin/pablo`):

| Repo | Rama | Rol |
| --- | --- | --- |
| `EduApp_Frontend` | `pablo` | UI `#/agente-docente` (`TeacherAgentWorkspace`) |
| `EduApp_Backend` | `pablo` | Proxy autenticado hacia MariAI |
| `AI_MariAI` | `pablo` | API `/api/v1/teacher-agent/*`, lógica, tablas `ta_*`, generación de clase |

```bash
# En cada repo:
git fetch origin
git checkout pablo
git pull origin pablo
```

**Importante:** no confundir con el chat Mao de notas (`/chat/teacher/`). El agente docente 2.0 está **aislado** (prefijo `teacher-agent`, tablas `ta_*`).

---

## Qué es

Implementación (parcial) del diseño funcional:

- `design/MariAI_Agente_Docente_Diseno_Funcional.pdf` (fuente de verdad de producto)
- `design/MariAI_Agente_Docente_Diseno_Funcional.docx`
- Relacionados: calificaciones docentes, coordinación/rectoría (ver `design/`)

Ruta de producto en la app: **`http://localhost:3001/#/agente-docente`**  
Entrada desde el dashboard docente.

---

## Arquitectura rápida

```
Docente (FE :3001)
  → Backend EduApp (:4000)  /admin/dashboard/chatBot/teacherAgent/*
      → MariAI (:8000)      /api/v1/teacher-agent/*
          → Postgres acad_2 (carga, logros, notas…)
          → tablas ta_* (tareas, borradores, evidencias, agenda, POA, planes)
          → OpenAI (secuencia de clase ejecutable)
```

- FE provider: `EduApp_Frontend/src/providers/teacherAgent/index.js`
- Constante URL: `EduApp_Frontend/src/constants/chatBot/index.js` → `TEACHER_AGENT`
- BE proxy: `EduApp_Backend/src/api/routes/v1/admin/dashboard/chatbot/access/index.js` (`teacherAgentProxy`, inyecta `db_url`)
- AI router: `AI_MariAI/mari_ai_agent/app/api/v1/endpoints/teacher_agent.py`
- AI dominio: `AI_MariAI/mari_ai_agent/app/teacher_agent/`

---

## Funcionalidad implementada

### 1. Mi día
- Hasta **3 prioridades** (alertas/POA → tareas `ta_task`)
- Tarjetas permanentes: preparar clase, acompañar grupo, compromisos, evaluación
- Acciones: Hacer ahora, ¿Por qué?, Recordarme, Ya lo resolví, No corresponde
- Layout 3 paneles (labores · tarea · MariAI) + móvil Mi tarea / MariAI

### 2. Preparar clase (flujo guiado)
1. **Contexto editable** con selectores:
   - Curso/grupo y asignatura salen de la **carga real** del docente (`acad_gradosasignaturas` → `day.context.cargas`)
   - Tema y duración los define el docente
2. Preguntas de preferencia (propósito, práctica, apoyos, instrumento)
3. Al cerrar el flujo se genera un **borrador de secuencia**:
   - Empaqueta logros (`acad_logros`), evidencias de grado-asignatura, notas/desempeño, malla copilot si existe
   - Genera con **OpenAI** (`gpt-4o-mini` o `TEACHER_AGENT_MODEL`) un guion de aula:
     - Qué decir, qué hacer, problemas concretos, respuestas esperadas, errores comunes
   - Fallback estructurado con datos si falla la API
4. UI del borrador: versiones docente/estudiante, verificar, DOCX/PDF, guardar, registrar ejecución, convertir en evidencia
5. Fuentes y límites visibles en el borrador

Código clave: `app/teacher_agent/class_prep.py`, `service.py` (`start_prepare_class`, `answer_guided`, `_create_sequence_draft`).

### 3. Evidencias (evaluación docente)
- CRUD + validación humana
- Matriz 70/30, export XLSX/DOCX, consolidado

### 4. Agenda y familias
- Proponer cita (acudiente autorizado), confirmar, acta borrador
- Recordatorios agrupados
- Ruta de convivencia (consulta, sin inventar medidas)

### 5. POA
- Tareas, resumen de estados, preparar informe/reunión

### 6. Planes
- PDM / PDD / PMI separados
- Preparar PDM con datos, continuar / ajustar / cerrar con evidencia

### 7. Chat lateral MariAI
- Reutiliza capacidades de copilot/Mao vía `run_agent_chat` (no es el path `/chat/teacher` de planillas)

---

## Brechas vs el PDF de diseño

- Malla curricular institucional en copilot suele estar **vacía**; se usan logros/evidencias académicas reales y se declara el límite.
- No hay integración real de mensajería/agenda externa (borrador + confirmación en app).
- Roles familia / estudiante / directivo: fuera de este workspace.
- Varias acciones de edición aún usan `prompt`/`alert` (UX provisional).
- Plantilla oficial de evaluación docente: consolidado genérico, no instrumento oficial cargado.

---

## Cómo levantar en local

Puertos habituales:

| Servicio | Puerto |
| --- | --- |
| Frontend | 3001 |
| Backend | 4000 |
| MariAI (uvicorn) | 8000 |
| Postgres `aca_2` | 5432 |
| Redis | 6379 |

Requisitos:
- Node para FE/BE
- Entorno MariAI (micromamba `mari-ai` o venv del proyecto) con `.env` (`API_KEY` / `OPENAI_API_KEY`, DB, etc.)
- DB `aca_2` con docentes/cargas (ej. Claudia Barboza = `iddocente` 37)

```bash
# AI
cd AI_MariAI/mari_ai_agent
# cargar .env y:
uvicorn app.main:app --host 127.0.0.1 --port 8000

# Backend
cd EduApp_Backend && npm start

# Frontend
cd EduApp_Frontend && PORT=3001 BROWSER=none npm start
```

Health del agente: `GET http://127.0.0.1:8000/api/v1/teacher-agent/health`

Tests AI: `mari_ai_agent/tests/teacher_agent/`

---

## Datos de referencia en este folder

### `design/`
Diseños funcionales y materiales de apoyo movidos desde la raíz del workspace.

### `data/`
Backups Postgres de referencia (restaurar solo si hace falta un ambiente parecido):

| Archivo | Notas |
| --- | --- |
| `aca_2.backup` | Dump de trabajo (~3.8 MB) |
| `estherforero.backup` | Backup institucional (~9.3 MB) |

Restaurar ejemplo (ajustar usuario/host):

```bash
pg_restore -h 127.0.0.1 -U postgres -d aca_2 --clean --if-exists docs/agente-docente/data/aca_2.backup
# o, según formato del dump:
# psql -h 127.0.0.1 -U postgres -d aca_2 < docs/agente-docente/data/aca_2.backup
```

En la raíz del workspace `EduApp/` pueden quedar zips pesados no versionados (`DOCUMENTOS ESTHER FORERO.zip`, capturas WhatsApp). No son necesarios para correr el código.

---

## Mapa de archivos

### Frontend (`EduApp_Frontend`, branch `pablo`)
- `src/views/teacherAgent/TeacherAgentWorkspace.js` — workspace completo
- `src/views/teacherAgent/TeacherAgentPdf.css` / `TeacherAgentContext.css` / `TeacherAgentWorkspace.css`
- `src/providers/teacherAgent/index.js`
- `src/routes.js` — ruta `/agente-docente`
- `src/views/dashboard/dashboardDocente/DashboardDocente.js` — acceso

### Backend (`EduApp_Backend`, branch `pablo`)
- `src/api/routes/v1/admin/dashboard/chatbot/access/index.js` — `teacherAgentProxy`
- Rutas chatbot que montan el prefijo `teacherAgent`

### AI (`AI_MariAI`, branch `pablo`)
- `mari_ai_agent/app/api/v1/endpoints/teacher_agent.py`
- `mari_ai_agent/app/teacher_agent/service.py` — Mi día, guided, drafts, agenda, POA, planes
- `mari_ai_agent/app/teacher_agent/class_prep.py` — evidencia real + guion IA
- `mari_ai_agent/app/teacher_agent/models.py` — `ta_*`
- `mari_ai_agent/app/teacher_agent/documents.py` — export DOCX/PDF/XLSX
- `mari_ai_agent/app/teacher_agent/verification.py`
- `mari_ai_agent/app/teacher_agent/schemas.py` / `db.py` / `audit.py`
- Tests: `mari_ai_agent/tests/teacher_agent/`

---

## Criterio de aceptación útil al retomar

1. Login docente → `#/agente-docente` → Mi día carga prioridades/cargas.
2. Preparar clase → selectores de curso y asignatura poblados desde la carga.
3. Tras el guided → borrador con bloques **Qué decir / Problemas / Respuesta esperada**.
4. El meta del borrador indica generación con IA + datos (o fallback con datos).
5. Evidencias / agenda / POA / planes abren sin tumbar el shell.

---

## Historial de decisión (resumen)

- Se construyó el workspace según el PDF de diseño (primera entrega + buena parte de la segunda).
- El flujo “preparar clase” pasó de plantilla genérica → datos de curso → **guion ejecutable** con OpenAI.
- Selectores separados de **curso** y **asignatura** (no un solo combo).
- Mao de planillas/notas permanece en su path; este agente no lo reemplaza.

Última actualización de este documento: 2026-12-09.
