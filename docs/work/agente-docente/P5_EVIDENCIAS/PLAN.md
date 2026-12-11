# P5 Evidencias docentes — sub-plan (2026-12-11)

Dueño: `EduApp_Frontend/src/views/teacherAgent/screens/Evidencias/*`. Compartido (solo aditivo): `providers/teacherAgent/index.js` (bloque `// ---- P5 evidencias ----`).

## Datos (AI, solo lectura)
- `GET evidence/panel` (contexto, pestañas, métricas, matriz, contribuciones, plan_desarrollo, faltantes, tipos_soporte, fuente_criterios, aviso)
- `GET evidence/criteria` (fuente, marco 70/30, competencias, criterios acordados)
- `GET evidence` (detalle completo de cada evidencia), `PATCH evidence/{id}` (estado/observaciones/resultado/tipo/fecha/corte)
- `POST evidence/link` (idempotente con `idempotency_key`), `GET evidence/export?fmt=xlsx`, `GET evidence/consolidated?fmt=docx|pdf|xlsx`
- Sin endpoint de listado de borradores: se usa el borrador actual de `prepare.draft`.

## Archivos
| Archivo | Rol |
|---|---|
| `index.js` | pantalla: header, ContextBar, pestañas, stats, matriz, pie, registro del asistente |
| `useEvidencias.js` | carga panel/criterios/lista, acciones (vincular, actualizar, exportar), estados cargando/error |
| `evidenceModel.js` | mapeo de estados visibles, constantes, textos |
| `EvidenceDialog.js` | diálogo accesible base (role=dialog, trampa de foco, Esc, restaurar foco) |
| `DetailDialog.js` | detalle/edición/validación con trazabilidad |
| `LinkDialog.js` | vincular soporte (tipo, competencia, fuente, borrador) |
| `InfoDialogs.js` | Decreto 1278, consolidado, faltantes |
| `EvidenceArt.js` | ilustración SVG |

## Terminado cuando
Fiel a maqueta 4 a 1440/1280/390, flujo real con docente 27 (crear, editar, validar, exportar), 4 estados cubiertos, eslint limpio, REPORTE.md.
