# Avances — Planes de mejoramiento (PDM)

Fecha: 2026-12-10  
Rama: `pablo`

## Hecho

1. **Candidatos reales**  
   `GET /plans/candidates` lista estudiantes bajo umbral SIE/local, con peores actividades, alertas y fecha de actualización de registros.

2. **Preparar PDM verificable**  
   `POST /plans/prepare` acepta `idestumatricula` + ejemplo de lo evaluado; rellena aprendizaje, punto de partida, meta, actividad, apoyo, responsable, fecha de revisión (+7) y evidencia esperada.

3. **Revisión con evidencia**  
   Continuar / Ajustar / Cerrar con select de evidencias (sin ID manual). Cerrar vincula `plan_id` en `ta_evidence`.

4. **Figura 3 (cierre de huecos)**  
   - Selector curso / estudiante + resumen (`GET /plans/context`)  
   - Nota vacía = dato pendiente (salvo regla SIE)  
   - Umbral desde `copilot_sie_rules`  
   - Propuesta MariAI continuar/ajustar/cerrar (`GET /plans/{id}/review-proposal`)  
   - Compartir por canal como borrador (`POST /plans/{id}/share`)  
   - Sin promoción automática  

5. **UI Planes** (`TeacherAgentWorkspace`)  
   Candidatos, peores actividades, resumen, alertas, propuesta, compartir; “Acompañar a mi grupo” carga candidatos.

## Fuera de alcance (sigue pendiente)

- PDD / PMI profundos  
- Envío real a familias (solo borrador de canal)  
- Decisión automática de promoción (explícitamente no se hace)  
- Rediseño visual grande  

## Verificación rápida

- Candidatos Claudia (`iddocente=37`) con actividades débiles  
- Prepare → fila en `ta_plans`  
- Review-proposal y share → 200  
- Context con SIE `UMBRAL_DESEMPENO` ~0.5s tras optimización  
