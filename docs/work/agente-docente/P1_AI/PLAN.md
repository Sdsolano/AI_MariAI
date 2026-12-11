# P1 AI/Backend — sub-plan (2026-12-11)

Repo: `AI_MariAI/mari_ai_agent` (rama `pablo`). Lee antes `../PLAN.md`, `../SESION.md`, `../DISENO_TEXTO.md`.

## Bloques y "terminado"
| Bloque | Qué | Terminado cuando |
|---|---|---|
| A | Robustez Win/Linux: fuentes PDF con fallback (`app/services/support_material_pdf_service.py::resolve_pdf_fonts`), tests con docente dinámico (`tests/teacher_agent/_teacher.py`, env `TEST_TEACHER_ID`) | `pytest tests/teacher_agent` 100 % verde |
| B | Prioridades de Mi día desde datos reales (módulo nuevo `app/teacher_agent/priorities.py`), idempotentes, respetan acciones previas | `day.priorities` de docente 27 devuelve hasta 3, con origen explicable; recarga no duplica; cerrada/descartada no reaparece |
| C | Contratos por pantalla (módulo `app/teacher_agent/screens.py` + endpoints nuevos retrocompatibles) | `CONTRATOS.md` con ejemplo real (docente 27) + tests por endpoint |
| D | Estados y trazabilidad (tarea/evidencia), idempotencia, aislamiento, auditoría | verificado/arreglado con tests |
| E | Rendimiento < 3 s por endpoint de pantalla | medido con dump; índices/cache si hace falta |

## Decisiones
- Todo lo nuevo es aditivo: no se cambian ni quitan campos existentes de respuestas.
- Sin dato en BD => estado explícito `sin_informacion` / `pendiente`, nunca inventado.
- Honestidad del diseño: avance documental != calificación; preparado != trabajado; sin puntaje por IA; sin promoción automática.
- Nuevos endpoints se agregan a `app/api/v1/endpoints/teacher_agent.py`, lógica en módulos nuevos para no engordar `service.py`.

## Progreso
Ver `REPORTE.md` y la sección Progreso de `../SESION.md`.
