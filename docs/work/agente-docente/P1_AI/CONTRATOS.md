# Contratos JSON por pantalla (P1 AI/Backend)

Base: `/api/v1/teacher-agent`. Todos los GET reciben `iddocente, db_url, user_id, role (docente), institution_id`.
Un docente solo lee lo suyo (403 si no); coordinación, rectoría y admin pueden leer otros. Los POST llevan los mismos campos en el cuerpo.
Dato ausente en la BD -> `estado: "sin_informacion"` o `"pendiente"`, nunca inventado. Los POST que crean cosas aceptan `idempotency_key` (reintento = misma respuesta, sin duplicados).
Ejemplos reales: docente 27, BD de prueba, 2026-12-11. Tiempos medidos: todos menos de 1 s.

## 1. Mi día

`POST /day`

Campos nuevos (compatibles): `date_label, teacher, greeting, context.selectores, priorities[].origin/next/overdue/days_to_due/action_labels, priorities_more, cards (4, con badge y next_action), agenda_hoy, planeacion_evidencias (porcentaje solo documental), sie, counts`. Máximo 3 prioridades ordenadas por vencimiento, impacto pedagógico y compromiso institucional. Acciones: `POST /tasks/{id}/actions` con `hacer_ahora | recordarme | ya_lo_resolvi (nota) | no_corresponde (nota) | por_que`. Lo resuelto o «no corresponde» no reaparece salvo que el caso empeore (solo `ya_lo_resolvi`). Estados de tarea: sugerida, en_preparacion, en_revision, aprobada, ejecutada, cerrada (más descartada).

Respuesta real (docente 27, listas recortadas a 2 elementos):

```json
{
 "date": "2026-12-11",
 "date_label": "viernes, 11 de diciembre de 2026",
 "teacher": {
  "id": 27,
  "estado": "con_datos",
  "primer_nombre": "Medina",
  "nombre_completo": "Medina Villafañe Alan Agustin",
  "saludo": "Hola, Medina. Aquí tienes un resumen de tu día y tus prioridades."
 },
 "greeting": "Hola, Medina. Aquí tienes un resumen de tu día y tus prioridades.",
 "context": {
  "periodo": {
   "id": 8,
   "nombre": "Periodo 3",
   "definitivo": false
  },
  "asignaturas": [
   "Educación Artística",
   "Educación Física",
   "…"
  ],
  "grupos": [
   "3° 3°B",
   "4° 4°A",
   "…"
  ],
  "cargas": [
   {
    "id_grado_asignatura": 206,
    "asignatura": "Educación Artística",
    "grado": "3°",
    "grupo": "3°B",
    "curso": "3° 3°B",
    "label": "Educación Artística · 3° 3°B"
   },
   {
    "id_grado_asignatura": 63,
    "asignatura": "Tecnología e Informática",
    "grado": "3°",
    "grupo": "3°B",
    "curso": "3° 3°B",
    "label": "Tecnología e Informática · 3° 3°B"
   },
   "…"
  ],
  "limites": [],
  "selectores": {
   "estado": "con_datos",
   "anios_lectivos": [
    {
     "id": 2,
     "nombre": "2026",
     "jornada_id": 2,
     "jornada": "Tarde"
    },
    {
     "id": 1,
     "nombre": "2026",
     "jornada_id": 1,
     "jornada": "Diurna"
    }
   ],
   "jornadas": [
    {
     "id": 2,
     "nombre": "Tarde"
    },
    {
     "id": 1,
     "nombre": "Diurna"
    }
   ],
   "cursos": [
    {
     "id_grado_grupo": 14,
     "label": "3° 3°B",
     "grado": "3°",
     "grupo": "3°B",
     "anio_lectivo_id": 2,
     "jornada": "Tarde"
    },
    {
     "id_grado_grupo": 15,
     "label": "4° 4°A",
     "grado": "4°",
     "grupo": "4°A",
     "anio_lectivo_id": 2,
     "jornada": "Tarde"
    },
    "…"
   ],
   "asignaturas": [
    {
     "id_grado_asignatura": 206,
     "idasignatura": 29,
     "nombre": "Educación Artística",
     "id_grado_grupo": 14,
     "curso": "3° 3°B",
     "label": "Educación Artística · 3° 3°B"
    },
    {
     "id_grado_asignatura": 63,
     "idasignatura": 15,
     "nombre": "Tecnología e Informática",
     "id_grado_grupo": 14,
     "curso": "3° 3°B",
     "label": "Tecnología e Informática · 3° 3°B"
    },
    "…"
   ],
   "periodos": [
    {
     "id": 1,
     "nombre": "Periodo 1",
     "fecha_inicio": "2026-01-26",
     "fecha_fin": "2026-05-19",
     "definitivo": false,
     "anio_lectivo_id": 1,
     "actual": false,
     "seleccionado": false
    },
    {
     "id": 3,
     "nombre": "Periodo 2",
     "fecha_inicio": "2026-07-01",
     "fecha_fin": "2026-09-09",
     "definitivo": false,
     "anio_lectivo_id": 1,
     "actual": false,
     "seleccionado": false
    },
    "…"
   ],
   "seleccion": {
    "anio_lectivo_id": 2,
    "anio_lectivo": "2026",
    "jornada": "Tarde",
    "periodo_id": 8,
    "periodo": "Periodo 3"
   }
  }
 },
 "priorities": [
  {
   "id": 1,
   "type": "riesgo_academico",
   "title": "13 estudiantes con promedio por debajo de 3,0",
   "reason": "En Periodo 3, 13 estudiantes tienen un promedio inferior a 3,0 (referencia local provisional; sin regla SIE cargada). Conviene preparar un apoyo y revisar su avance antes del cierre. No es una decisión de promoción.",
   "status": "sugerida",
   "priority": 85,
   "due_date": "2026-12-04",
   "overdue": true,
   "days_to_due": -7,
   "impact": "pedagogico",
   "source": {
    "type": "desempeno",
    "ref": "Notas de Periodo 3 · umbral 3,0"
   },
   "origin": {
    "label": "Notas del periodo",
    "ref": "Notas de Periodo 3 · umbral 3,0",
    "items": [
     {
      "estudiante": "Elias Rafael Cuello Barrios",
      "curso": "4° 4°A",
      "promedio": 1.0
     },
     {
      "estudiante": "Meilyn Alejandra Soto Otero",
      "curso": "5° 5°B",
      "promedio": 1.0
     },
     "…"
    ]
   },
   "evidence": {
    "metric": 13,
    "period_id": 8,
    "period": "Periodo 3",
    "umbral": 3.0,
    "umbral_fuente": "referencia local provisional; sin regla SIE cargada",
    "items": [
     {
      "estudiante": "Elias Rafael Cuello Barrios",
      "curso": "4° 4°A",
      "promedio": 1.0
     },
     {
      "estudiante": "Meilyn Alejandra Soto Otero",
      "curso": "5° 5°B",
      "promedio": 1.0
     },
     "…"
    ]
   },
   "steps": [
    "Revisar los estudiantes",
    "Preparar plan de apoyo",
    "…"
   ],
   "result": {},
   "remind_at": null,
   "resolution_note": null,
   "next": {
    "screen": "seguimiento",
    "flow": "support_plan",
    "prompt": "¿Qué estudiantes necesitan apoyo?"
   },
   "actions": [
    "hacer_ahora",
    "recordarme",
    "…"
   ],
   "action_labels": [
    {
     "id": "hacer_ahora",
     "label": "Hacer ahora"
    },
    {
     "id": "recordarme",
     "label": "Recordarme después"
    },
    "…"
   ]
  },
  {
   "id": 2,
   "type": "registros_pendientes",
   "title": "426 registros de notas por completar",
   "reason": "19 actividades ya cumplió su fecha y tiene estudiantes sin nota. Una nota vacía es un dato pendiente, no un cero: revisa la planilla antes de concluir.",
   "status": "sugerida",
   "priority": 80,
   "due_date": "2026-12-04",
   "overdue": true,
   "days_to_due": -7,
   "impact": "pedagogico",
   "source": {
    "type": "planilla",
    "ref": "Planilla de notas · actividades con fecha cumplida"
   },
   "origin": {
    "label": "Planilla de notas",
    "ref": "Planilla de notas · actividades con fecha cumplida",
    "items": [
     {
      "actividad": "evaluación 3",
      "curso": "4° 4°A",
      "asignat
```

## 2a. Preparar mi clase: contexto

`GET /prepare/context`

Selectores reales (año, jornada, cursos, asignaturas, periodos) y disponibilidad de documentos de referencia (malla, plan de área, SIE).

Respuesta real (docente 27, listas recortadas a 2 elementos):

```json
{
 "contexto": {
  "estado": "con_datos",
  "anios_lectivos": [
   {
    "id": 2,
    "nombre": "2026",
    "jornada_id": 2,
    "jornada": "Tarde"
   },
   {
    "id": 1,
    "nombre": "2026",
    "jornada_id": 1,
    "jornada": "Diurna"
   }
  ],
  "jornadas": [
   {
    "id": 2,
    "nombre": "Tarde"
   },
   {
    "id": 1,
    "nombre": "Diurna"
   }
  ],
  "cursos": [
   {
    "id_grado_grupo": 14,
    "label": "3° 3°B",
    "grado": "3°",
    "grupo": "3°B",
    "anio_lectivo_id": 2,
    "jornada": "Tarde"
   },
   {
    "id_grado_grupo": 15,
    "label": "4° 4°A",
    "grado": "4°",
    "grupo": "4°A",
    "anio_lectivo_id": 2,
    "jornada": "Tarde"
   },
   "…"
  ],
  "asignaturas": [
   {
    "id_grado_asignatura": 206,
    "idasignatura": 29,
    "nombre": "Educación Artística",
    "id_grado_grupo": 14,
    "curso": "3° 3°B",
    "label": "Educación Artística · 3° 3°B"
   },
   {
    "id_grado_asignatura": 63,
    "idasignatura": 15,
    "nombre": "Tecnología e Informática",
    "id_grado_grupo": 14,
    "curso": "3° 3°B",
    "label": "Tecnología e Informática · 3° 3°B"
   },
   "…"
  ],
  "periodos": [
   {
    "id": 1,
    "nombre": "Periodo 1",
    "fecha_inicio": "2026-01-26",
    "fecha_fin": "2026-05-19",
    "definitivo": false,
    "anio_lectivo_id": 1,
    "actual": false,
    "seleccionado": false
   },
   {
    "id": 3,
    "nombre": "Periodo 2",
    "fecha_inicio": "2026-07-01",
    "fecha_fin": "2026-09-09",
    "definitivo": false,
    "anio_lectivo_id": 1,
    "actual": false,
    "seleccionado": false
   },
   "…"
  ],
  "seleccion": {
   "anio_lectivo_id": 2,
   "anio_lectivo": "2026",
   "jornada": "Tarde",
   "periodo_id": 8,
   "periodo": "Periodo 3"
  }
 },
 "pasos": [
  {
   "id": "contexto",
   "numero": 1,
   "label": "Contexto",
   "estado": "actual"
  },
  {
   "id": "preparacion",
   "numero": 2,
   "label": "Preparación",
   "estado": "pendiente"
  },
  "…"
 ],
 "ajustes": [
  {
   "id": "reforzar_saberes_previos",
   "label": "Reforzar saberes previos",
   "descripcion": "Amplía el Inicio con preguntas de diagnóstico.",
   "disponible": true,
   "motivo": null
  },
  {
   "id": "mas_practica_guiada",
   "label": "Más práctica guiada",
   "descripcion": "Da más tiempo y un problema graduado a la práctica guiada.",
   "disponible": true,
   "motivo": null
  },
  "…"
 ],
 "documentos_referencia": [
  {
   "id": "malla",
   "label": "Malla curricular",
   "available": false,
   "status": "pendiente",
   "name": null,
   "version": null,
   "approved_at": null,
   "validity": null,
   "note": "Pendiente de contrastar con la malla institucional.",
   "contrasta": false
  },
  {
   "id": "plan_area",
   "label": "Plan de área",
   "available": false,
   "status": "pendiente",
   "name": null,
   "version": null,
   "approved_at": null,
   "validity": null,
   "note": "Plan de área no está cargado: pídelo al responsable institucional.",
   "contrasta": false
  },
  "…"
 ],
 "temas_malla": [],
 "estado_malla": "pendiente",
 "borradores_abiertos": [
  {
   "id": 5,
   "titulo": "Secuencia didáctica: Fracciones",
   "estado": "en_revision",
   "version": 4,
   "curso": "5° 5°B",
   "tema": "Fracciones"
  }
 ],
 "aviso": "Preparado no es trabajado: la clase solo pasa a «trabajada» cuando registras su aplicación."
}
```

## 2b. Preparar mi clase: borrador y ajustes

- `POST /guided/prepare-class` -> `session_id`; `POST /guided/{id}/answer` (`step` opcional evita doble avance; `idempotency_key`). Al completar devuelve `draft`.
- `GET /drafts/{id}/preview`: `pasos` (Contexto, Preparación, Revisar), `momentos` Inicio/Desarrollo/Cierre con minutos, `proposito`, `sesiones`, `minutos_totales`, `pestanas` (Secuencia, Guía del estudiante), `apoyos_accesibilidad` (incluido/por_incluir), `documentos_referencia`, `verificacion`, `ajustes_disponibles`, `preparado_no_trabajado`.
- `POST /drafts/{id}/adjust` `{adjustment, idempotency_key}`; ids: `reforzar_saberes_previos, mas_practica_guiada, continuar_segun_malla, incluir_reto, incluir_apoyo_visual`. Ajuste determinista (no depende de OpenAI), conserva los minutos totales, sube la versión y limpia la verificación. `continuar_segun_malla` devuelve `applied:false` con «Pendiente de contrastar con la malla institucional» si no hay malla. Id inválido -> 400. Ejemplo real: `mas_practica_guiada` -> «Se agregó un problema graduado a la práctica guiada y +8 min.», total 110 min sin cambio.
- `POST /drafts/{id}/verify` (ahora incluye `alineacion` y `recursos`), `POST /drafts/{id}/apply`, `POST /drafts/{id}/execution` (solo desde «aprobado»: preparado no es trabajado).

## 3. Seguimiento y apoyo

`GET /followup`

Parámetros extra: `period_id, id_grado_grupo, idasignatura, idestumatricula, q, limit`. Estados `requiere_apoyo | en_seguimiento | verificar_datos`; próxima acción `preparar_plan | revisar_avance | revisar_registro`. Nota vacía = dato pendiente; umbral del SIE si está cargado (si no, 3,0 marcado como referencia local); sin promoción automática. Un `id_grado_grupo` ajeno -> 403.

Respuesta real (docente 27, listas recortadas a 2 elementos):

```json
{
 "context": {
  "estado": "con_datos",
  "anios_lectivos": [
   {
    "id": 2,
    "nombre": "2026",
    "jornada_id": 2,
    "jornada": "Tarde"
   },
   {
    "id": 1,
    "nombre": "2026",
    "jornada_id": 1,
    "jornada": "Diurna"
   }
  ],
  "jornadas": [
   {
    "id": 2,
    "nombre": "Tarde"
   },
   {
    "id": 1,
    "nombre": "Diurna"
   }
  ],
  "cursos": [
   {
    "id_grado_grupo": 14,
    "label": "3° 3°B",
    "grado": "3°",
    "grupo": "3°B",
    "anio_lectivo_id": 2,
    "jornada": "Tarde"
   },
   {
    "id_grado_grupo": 15,
    "label": "4° 4°A",
    "grado": "4°",
    "grupo": "4°A",
    "anio_lectivo_id": 2,
    "jornada": "Tarde"
   },
   "…"
  ],
  "asignaturas": [
   {
    "id_grado_asignatura": 206,
    "idasignatura": 29,
    "nombre": "Educación Artística",
    "id_grado_grupo": 14,
    "curso": "3° 3°B",
    "label": "Educación Artística · 3° 3°B"
   },
   {
    "id_grado_asignatura": 63,
    "idasignatura": 15,
    "nombre": "Tecnología e Informática",
    "id_grado_grupo": 14,
    "curso": "3° 3°B",
    "label": "Tecnología e Informática · 3° 3°B"
   },
   "…"
  ],
  "periodos": [
   {
    "id": 1,
    "nombre": "Periodo 1",
    "fecha_inicio": "2026-01-26",
    "fecha_fin": "2026-05-19",
    "definitivo": false,
    "anio_lectivo_id": 1,
    "actual": false,
    "seleccionado": false
   },
   {
    "id": 3,
    "nombre": "Periodo 2",
    "fecha_inicio": "2026-07-01",
    "fecha_fin": "2026-09-09",
    "definitivo": false,
    "anio_lectivo_id": 1,
    "actual": false,
    "seleccionado": false
   },
   "…"
  ],
  "seleccion": {
   "anio_lectivo_id": 2,
   "anio_lectivo": "2026",
   "jornada": "Tarde",
   "periodo_id": 8,
   "periodo": "Periodo 3",
   "id_grado_grupo": null,
   "idasignatura": null
  }
 },
 "periodo": {
  "id": 8,
  "nombre": "Periodo 3"
 },
 "ultima_actualizacion": {
  "registros": "2026-10-26T11:08:44.132408+00:00",
  "label": "Última actualización de registros: lunes, 26 de octubre de 2026, 6:08 a. m.",
  "estado": "con_datos"
 },
 "metricas": {
  "requieren_apoyo": {
   "count": 13,
   "label": "Requieren apoyo"
  },
  "planes_en_seguimiento": {
   "count": 0,
   "label": "Planes en seguimiento"
  },
  "dato_por_completar": {
   "count": 71,
   "label": "Estudiantes con dato por completar"
  }
 },
 "sie": {
  "umbral": 3.0,
  "fuente_umbral": "default",
  "fuente_umbral_label": "Referencia local provisional (sin regla SIE cargada)",
  "documento": {
   "id": "sie",
   "label": "SIE",
   "available": false,
   "status": "pendiente",
   "name": null,
   "version": null,
   "approved_at": null,
   "validity": null,
   "note": "SIE no está cargado: pídelo al responsable institucional."
  },
  "nota": "Sin regla SIE activa de umbral: se usa 3.0 como referencia local provisional. Una calificación vacía se presenta como dato pendiente (no como cero). No se decide promoción automáticamente.",
  "nota_vacia_como_cero": false
 },
 "estudiantes": [
  {
   "idestumatricula": 230,
   "nombre": "Carlos Andres Avila Rada",
   "nombre_corto": "Carlos A.",
   "curso": "5° 5°B",
   "aprendizaje_por_fortalecer": "Matematicas: evaluación 1",
   "estado": "requiere_apoyo",
   "estado_label": "Requiere apoyo",
   "proxima_accion": {
    "id": "preparar_plan",
    "label": "Preparar plan"
   },
   "promedio": 1.0,
   "registros_pendientes": 10,
   "plan_id": null
  },
  {
   "idestumatricula": 232,
   "nombre": "Ivanna Isabel Carreño Barragan",
   "nombre_corto": "Ivanna C.",
   "curso": "5° 5°B",
   "aprendizaje_por_fortalecer": "Matematicas: evaluación 1",
   "estado": "requiere_apoyo",
   "estado_label": "Requiere apoyo",
   "proxima_accion": {
    "id": "preparar_plan",
    "label": "Preparar plan"
   },
   "promedio": 1.0,
   "registros_pendientes": 10,
   "plan_id": null
  },
  "…"
 ],
 "total_estudiantes": 71,
 "totales_por_estado": {
  "requiere_apoyo": 13,
  "en_seguimiento": 0,
  "verificar_datos": 58
 },
 "truncado": true,
 "seleccionado": {
  "estudiante": {
   "idestumatricula": 230,
   "nombre": "Carlos Andres Avila Rada",
   "nombre_corto": "Carlos A.",
   "curso": "5° 5°B",
   "estado": "requiere_apoyo",
   "estado_label": "Requiere apoyo",
   "promedio": 1.0
  },
  "plan": {
   "id": null,
   "estado": "propuesta",
   "titulo": "Plan de apoyo · Carlos Andres Avila Rada",
   "aprendizaje_por_fortalecer": "Matematicas: evaluación 1",
   "punto_de_partida": null,
   "meta": "Mejorar el desempeño de Carlos Andres Avila Rada en «evaluación 1» (Matematicas, nota 1.0).",
   "ejercicio_guiado": "Retomar «evaluación 1» con un ejercicio guiado del mismo tipo y verificar el procedimiento paso a paso.",
   "apoyo": null,
   "responsable": null,
   "fecha_revision": "2026-12-18",
   "evidencia_esperada": null,
   "es_propuesta": true,
   "nota": "Propuesta no guardada: el docente la revisa y la edita. La fecha de revisión es una sugerencia a 7 días."
  },
  "actividad_mas_baja": {
   "idactividad": 2947,
   "actividad": "evaluación 1",
   "asignatura": "Matematicas",
   "nota": 1.0
  },
  "registros_pendientes": [
   {
    "idactividad": 2949,
    "actividad": "evaluación 3",
    "asignatura": "Matematicas",
    "fecha": "2026-10-26",
    "status": "pendiente",
    "interpretation": "dato_pendiente"
   },
   {
    "idactividad": 2957,
    "actividad": "EVALUACION 1",
    "asignatura": "Geometría",
    "fecha": "2026-10-26",
    "status": "pendiente",
    "interpretation": "dato_pendiente"
   },
   "…"
  ],
  "dato_pendiente_nota": "Los registros vacíos se muest
```

## 3b. Seguimiento: detalle del estudiante seleccionado

`GET /followup?idestumatricula=…`

Agrega `seleccionado` con plan (o propuesta), actividad más baja, registros pendientes y acciones (Preparar actividad / Proponer cita familiar).

Respuesta real (docente 27, listas recortadas a 2 elementos):

```json
{
 "context": {
  "estado": "con_datos",
  "anios_lectivos": [
   {
    "id": 2,
    "nombre": "2026",
    "jornada_id": 2,
    "jornada": "Tarde"
   },
   {
    "id": 1,
    "nombre": "2026",
    "jornada_id": 1,
    "jornada": "Diurna"
   }
  ],
  "jornadas": [
   {
    "id": 2,
    "nombre": "Tarde"
   },
   {
    "id": 1,
    "nombre": "Diurna"
   }
  ],
  "cursos": [
   {
    "id_grado_grupo": 14,
    "label": "3° 3°B",
    "grado": "3°",
    "grupo": "3°B",
    "anio_lectivo_id": 2,
    "jornada": "Tarde"
   },
   {
    "id_grado_grupo": 15,
    "label": "4° 4°A",
    "grado": "4°",
    "grupo": "4°A",
    "anio_lectivo_id": 2,
    "jornada": "Tarde"
   },
   "…"
  ],
  "asignaturas": [
   {
    "id_grado_asignatura": 206,
    "idasignatura": 29,
    "nombre": "Educación Artística",
    "id_grado_grupo": 14,
    "curso": "3° 3°B",
    "label": "Educación Artística · 3° 3°B"
   },
   {
    "id_grado_asignatura": 63,
    "idasignatura": 15,
    "nombre": "Tecnología e Informática",
    "id_grado_grupo": 14,
    "curso": "3° 3°B",
    "label": "Tecnología e Informática · 3° 3°B"
   },
   "…"
  ],
  "periodos": [
   {
    "id": 1,
    "nombre": "Periodo 1",
    "fecha_inicio": "2026-01-26",
    "fecha_fin": "2026-05-19",
    "definitivo": false,
    "anio_lectivo_id": 1,
    "actual": false,
    "seleccionado": false
   },
   {
    "id": 3,
    "nombre": "Periodo 2",
    "fecha_inicio": "2026-07-01",
    "fecha_fin": "2026-09-09",
    "definitivo": false,
    "anio_lectivo_id": 1,
    "actual": false,
    "seleccionado": false
   },
   "…"
  ],
  "seleccion": {
   "anio_lectivo_id": 2,
   "anio_lectivo": "2026",
   "jornada": "Tarde",
   "periodo_id": 8,
   "periodo": "Periodo 3",
   "id_grado_grupo": null,
   "idasignatura": null
  }
 },
 "periodo": {
  "id": 8,
  "nombre": "Periodo 3"
 },
 "ultima_actualizacion": {
  "registros": "2026-10-26T11:08:44.132408+00:00",
  "label": "Última actualización de registros: lunes, 26 de octubre de 2026, 6:08 a. m.",
  "estado": "con_datos"
 },
 "metricas": {
  "requieren_apoyo": {
   "count": 13,
   "label": "Requieren apoyo"
  },
  "planes_en_seguimiento": {
   "count": 0,
   "label": "Planes en seguimiento"
  },
  "dato_por_completar": {
   "count": 71,
   "label": "Estudiantes con dato por completar"
  }
 },
 "sie": {
  "umbral": 3.0,
  "fuente_umbral": "default",
  "fuente_umbral_label": "Referencia local provisional (sin regla SIE cargada)",
  "documento": {
   "id": "sie",
   "label": "SIE",
   "available": false,
   "status": "pendiente",
   "name": null,
   "version": null,
   "approved_at": null,
   "validity": null,
   "note": "SIE no está cargado: pídelo al responsable institucional."
  },
  "nota": "Sin regla SIE activa de umbral: se usa 3.0 como referencia local provisional. Una calificación vacía se presenta como dato pendiente (no como cero). No se decide promoción automáticamente.",
  "nota_vacia_como_cero": false
 },
 "estudiantes": [
  {
   "idestumatricula": 230,
   "nombre": "Carlos Andres Avila Rada",
   "nombre_corto": "Carlos A.",
   "curso": "5° 5°B",
   "aprendizaje_por_fortalecer": "Matematicas: evaluación 1",
   "estado": "requiere_apoyo",
   "estado_label": "Requiere apoyo",
   "proxima_accion": {
    "id": "preparar_plan",
    "label": "Preparar plan"
   },
   "promedio": 1.0,
   "registros_pendientes": 10,
   "plan_id": null
  },
  {
   "idestumatricula": 232,
   "nombre": "Ivanna Isabel Carreño Barragan",
   "nombre_corto": "Ivanna C.",
   "curso": "5° 5°B",
   "aprendizaje_por_fortalecer": "Matematicas: evaluación 1",
   "estado": "requiere_apoyo",
   "estado_label": "Requiere apoyo",
   "proxima_accion": {
    "id": "preparar_plan",
    "label": "Preparar plan"
   },
   "promedio": 1.0,
   "registros_pendientes": 10,
   "plan_id": null
  },
  "…"
 ],
 "total_estudiantes": 71,
 "totales_por_estado": {
  "requiere_apoyo": 13,
  "en_seguimiento": 0,
  "verificar_datos": 58
 },
 "truncado": true,
 "seleccionado": {
  "estudiante": {
   "idestumatricula": 230,
   "nombre": "Carlos Andres Avila Rada",
   "nombre_corto": "Carlos A.",
   "curso": "5° 5°B",
   "estado": "requiere_apoyo",
   "estado_label": "Requiere apoyo",
   "promedio": 1.0
  },
  "plan": {
   "id": null,
   "estado": "propuesta",
   "titulo": "Plan de apoyo · Carlos Andres Avila Rada",
   "aprendizaje_por_fortalecer": "Matematicas: evaluación 1",
   "punto_de_partida": null,
   "meta": "Mejorar el desempeño de Carlos Andres Avila Rada en «evaluación 1» (Matematicas, nota 1.0).",
   "ejercicio_guiado": "Retomar «evaluación 1» con un ejercicio guiado del mismo tipo y verificar el procedimiento paso a paso.",
   "apoyo": null,
   "responsable": null,
   "fecha_revision": "2026-12-18",
   "evidencia_esperada": null,
   "es_propuesta": true,
   "nota": "Propuesta no guardada: el docente la revisa y la edita. La fecha de revisión es una sugerencia a 7 días."
  },
  "actividad_mas_baja": {
   "idactividad": 2947,
   "actividad": "evaluación 1",
   "asignatura": "Matematicas",
   "nota": 1.0
  },
  "registros_pendientes": [
   {
    "idactividad": 2949,
    "actividad": "evaluación 3",
    "asignatura": "Matematicas",
    "fecha": "2026-10-26",
    "status": "pendiente",
    "interpretation": "dato_pendiente"
   },
   {
    "idactividad": 2957,
    "actividad": "EVALUACION 1",
    "asignatura": "Geometría",
    "fecha": "2026-10-26",
    "status": "pendiente",
    "interpretation": "dato_pendiente"
   },
   "…"
  ],
  "dato_pendiente_nota": "Los registros vacíos se muest
```

## 4a. Evidencias docentes: panel

`GET /evidence/panel`

Pestañas Contribuciones/Evidencias/Plan de desarrollo; métricas; matriz con estado `Vinculada | Falta soporte | Por revisar | Validada`; faltantes; tipos de soporte. El avance es documental, no una calificación; sin puntaje de IA.

Respuesta real (docente 27, listas recortadas a 2 elementos):

```json
{
 "contexto": {
  "anio": "2026",
  "tipo_evaluacion": {
   "id": "anual",
   "label": "Evaluación anual",
   "opciones": [
    {
     "id": "anual",
     "label": "Evaluación anual",
     "disponible": true
    },
    {
     "id": "periodo_prueba",
     "label": "Período de prueba",
     "disponible": false,
     "nota": "Requiere configuración y flujos propios."
    },
    "…"
   ]
  },
  "docente": {
   "id": 27,
   "nombre": "Medina Villafañe Alan Agustin",
   "estado": "con_datos"
  },
  "marco": "Portafolio de evidencias – Evaluación de desempeño docente (Decreto 1278)"
 },
 "pestanas": [
  {
   "id": "contribuciones",
   "label": "Contribuciones"
  },
  {
   "id": "evidencias",
   "label": "Evidencias"
  },
  "…"
 ],
 "metricas": {
  "soportes_vinculados": {
   "count": 0,
   "label": "soportes vinculados"
  },
  "por_revisar": {
   "count": 0,
   "label": "por revisar"
  },
  "por_completar": {
   "count": 8,
   "label": "por completar"
  }
 },
 "matriz": [
  {
   "competencia": "Dominio curricular",
   "tipo": "funcional",
   "evidencia": "Sin soporte vinculado",
   "evidence_id": null,
   "estado_id": "falta_soporte",
   "estado": "Falta soporte",
   "estado_real": null,
   "accion": {
    "id": "completar",
    "label": "Completar"
   },
   "detalle": "Aún no hay una evidencia para esta competencia.",
   "tipo_soporte": null
  },
  {
   "competencia": "Planeación y organización académica",
   "tipo": "funcional",
   "evidencia": "Sin soporte vinculado",
   "evidence_id": null,
   "estado_id": "falta_soporte",
   "estado": "Falta soporte",
   "estado_real": null,
   "accion": {
    "id": "completar",
    "label": "Completar"
   },
   "detalle": "Aún no hay una evidencia para esta competencia.",
   "tipo_soporte": null
  },
  "…"
 ],
 "contribuciones": [],
 "plan_desarrollo": [],
 "faltantes": [
  {
   "competencia": "Dominio curricular",
   "tipo": "funcional",
   "motivo": "Aún no hay una evidencia para esta competencia."
  },
  {
   "competencia": "Planeación y organización académica",
   "tipo": "funcional",
   "motivo": "Aún no hay una evidencia para esta competencia."
  },
  "…"
 ],
 "tipos_soporte": [
  {
   "id": "registro_clase",
   "label": "Registro de clase",
   "ayuda": "Registro de que la clase o actividad sí se aplicó."
  },
  {
   "id": "muestra_trabajo",
   "label": "Muestra de trabajo",
   "ayuda": "Trabajo de estudiantes o producto del docente."
  },
  "…"
 ],
 "acciones": {
  "vincular": {
   "method": "POST",
   "path": "/evidence/link"
  },
  "ver_criterios": {
   "method": "GET",
   "path": "/evidence/criteria"
  },
  "preparar_consolidado": {
   "method": "GET",
   "path": "/evidence/consolidated"
  },
  "ver_faltantes": {
   "method": "GET",
   "path": "/evidence/panel",
   "campo": "faltantes"
  },
  "exportar_matriz": {
   "method": "GET",
   "path": "/evidence/export",
   "fmt": "xlsx"
  }
 },
 "fuente_criterios": {
  "label": "Decreto 1278 de 2002 – Guía 31 (referencia)",
  "estado": "pendiente",
  "documento": {
   "id": "protocolo_evaluacion",
   "label": "Protocolo de evaluación docente",
   "available": false,
   "status": "pendiente",
   "name": null,
   "version": null,
   "approved_at": null,
   "validity": null,
   "note": "Protocolo de evaluación docente no está cargado: pídelo al responsable institucional."
  },
  "nota": "El protocolo y las orientaciones de la entidad territorial para esta vigencia aún no están cargados: los criterios de abajo son referencia general, no los acordados."
 },
 "aviso": "El avance documental no equivale a una calificación. No hay puntaje por IA: la valoración y la decisión final son del evaluador.",
 "totales": {
  "evidences": 0,
  "reviewed": 0,
  "reviewed_pct": 0.0
 }
}
```

## 4b. Criterios acordados

`GET /evidence/criteria`

Si el protocolo institucional no está cargado, se indica como referencia general pendiente.

Respuesta real (docente 27, listas recortadas a 2 elementos):

```json
{
 "fuente": {
  "label": "Decreto 1278 de 2002 – Guía 31 (referencia)",
  "estado": "pendiente",
  "documento": {
   "id": "protocolo_evaluacion",
   "label": "Protocolo de evaluación docente",
   "available": false,
   "status": "pendiente",
   "name": null,
   "version": null,
   "approved_at": null,
   "validity": null,
   "note": "Protocolo de evaluación docente no está cargado: pídelo al responsable institucional."
  },
  "nota": "El protocolo y las orientaciones de la entidad territorial para esta vigencia aún no están cargados: los criterios de abajo son referencia general, no los acordados."
 },
 "marco": {
  "norma": "Decreto Ley 1278 de 2002; evaluación anual de desempeño (Decreto 3782 de 2007).",
  "pesos_referencia": {
   "funcional": 70,
   "comportamental": 30,
   "nota": "Pesos de referencia; MariAI no calcula puntajes."
  },
  "competencias_funcionales": [
   {
    "nombre": "Dominio curricular",
    "area": "académica"
   },
   {
    "nombre": "Planeación y organización académica",
    "area": "académica"
   },
   "…"
  ],
  "competencias_comportamentales": [
   "Liderazgo",
   "Planeación y organización",
   "…"
  ],
  "comportamentales_nota": "Se concertan tres con el evaluador."
 },
 "criterios_acordados": [],
 "aviso": "Los criterios y soportes concretos dependen de las contribuciones concertadas con el evaluador; no son una lista obligatoria universal."
}
```

## 4c. Vincular evidencia

`POST /evidence/link` `{iddocente, support_type: registro_clase|muestra_trabajo|resultado_observado, competence, contribution, criterion, description, source_activity, file_ref, observed_result, evidence_id?, draft_id?, idempotency_key?}` -> `{evidence, created, duplicate_prevented}`. Un registro de clase desde un borrador exige que esté «ejecutado». Repetir la misma vinculación no duplica.
Estados de evidencia: sugerida, vinculada, por revisar, validada, devuelta (validada solo pasa a devuelta; devuelta requiere observaciones).

## 5a. Asistente: sugerencias

`GET /assistant/suggestions?view=dia|preparar|seguimiento|evidencias`

Bienvenida contextual, sugerencias rápidas y `usa_informacion` (qué datos usa). Vista inválida -> 400.

Respuesta real (docente 27, listas recortadas a 2 elementos):

```json
{
 "view": "dia",
 "welcome": {
  "titulo": "¿Qué necesitas resolver hoy?",
  "mensaje": "Puedo ayudarte a preparar una clase, crear una guía o revisar tus pendientes."
 },
 "sugerencias": [
  {
   "id": "preparar_clase",
   "label": "Preparar mi clase",
   "prompt": "Ayúdame a preparar mi clase",
   "accion": {
    "screen": "preparar"
   }
  },
  {
   "id": "crear_guia",
   "label": "Crear una guía",
   "prompt": "Quiero crear una guía para mis estudiantes",
   "accion": {
    "screen": "preparar",
    "flow": "prepare_class"
   }
  },
  "…"
 ],
 "usa_informacion": [
  {
   "fuente": "Prioridades de Mi día",
   "detalle": "3 activa(s)",
   "estado": "usada"
  },
  {
   "fuente": "POA",
   "detalle": "0 compromiso(s) pendiente(s)",
   "estado": "usada"
  }
 ],
 "limites": []
}
```

## 5b. Asistente: historial

`GET /chat/history`

Mensajes con hora (es-CO) y `info_used`.

Respuesta real (docente 27, listas recortadas a 2 elementos):

```json
{
 "conversation_id": "agent:27:p1probe",
 "messages": []
}
```

## 5c. Chat

`POST /chat` `{iddocente, message, view?, conversation_id?}` -> respuesta del agente + `info_used`, `degraded`, `messages`. Si OpenAI no responde, devuelve 200 con `degraded:true` y una respuesta basada en datos (sin 500). Cada turno queda en el historial y en la auditoría.

## Cambios P8 (fix C: pendientes, errores, prioridades, fechas)

Todos los campos nuevos son aditivos; nada existente cambia de forma.

**Fuente única de pendientes (H3).** Mi día (`/day`), `/followup`, `/plans/context` (alcance estudiante y curso/todos), `/plans/candidates` y `/plans/prepare` calculan los pendientes con `pending.pending_rows` (estudiante × actividad vencida sin nota). Se retiraron `repo.pending_by_activity` y `repo.missing_notes_summary` de las rutas del agente docente (siguen en el copilot). `/plans/context` con `grupo` ahora filtra los pendientes por curso.

**Conteos canónicos (M1).**
- `/plans/candidates` items: `pending_count` (todos los candidatos, ya no solo los 8 primeros), `pending_grades_truncated`. `pending_grades` sigue siendo detalle truncado a 6 por estudiante.
- `/followup` `seleccionado`: `registros_pendientes_count`, `registros_pendientes_truncado` (detalle truncado a 10).
- `/plans/context` (estudiante): `pending_count`, `pending_grades_truncated` (detalle a 20). `/plans/prepare`: `source.pending_count` y `analysis.pending_count` (detalle a 8).
- El FE debe usar los conteos, no `.length` de las listas.

**Errores transitorios (M10).** Una consulta que falla ya no se convierte en `0`: el valor es `null` y se marca el error.
- `/day`: `errors: {pending, risk, low_notes, alerts}` y `partial`. Con `errors.pending` las `cards[].stats.registros_pendientes` y `estudiantes_con_dato_pendiente` son `null`; con `errors.risk` `en_riesgo` es `null`; con `errors.low_notes` `con_notas_bajas` es `null` (el `detail` dice «sin datos»). Las prioridades `registros_pendientes`, `riesgo_academico` y `notas_bajas` no se auto-cierran si su consulta falló.
- `/followup`: `errors: {risk, pending}`, `partial`; `metricas.dato_por_completar.count` / `requieren_apoyo.count` = `null` si falló su fuente.
- `/plans/candidates` y `/plans/context`: `errors.pending`; `pending_count`/`pending_grades_count` = `null` si falló.

**Verificación `alineacion` (M11).** Las actividades se derivan de `student_version.activities`, `sequence[].problemas`, `sequence[].hacer`, `descripcion` y `decir`. Si lo único que falta son actividades, el check es `warning` (no `block`); si falta propósito o evaluación sigue siendo `block`.

**Reapertura de prioridades (M12).** `descartada` («No corresponde») también reabre, pero solo si empeora. «Empeora» = más casos que al cerrar (`closed_metric`) o casos nuevos por identidad (`evidence.ids` vs `result.closed_ids`: estudiantes, actividades, citas o evidencias; máx. 500). Cierres antiguos sin `closed_ids` comparan solo el conteo. Una cifra menor o el mismo conjunto no reabre. `evidence.ids` es nuevo en las prioridades nativas.

**Fechas (M4/M18).**
- `/day` expone `records_updated_at` (ISO UTC) y `records_updated_label` (hora de Colombia): corte real de la planilla (última nota registrada), distinto de `generated_at`.
- Cada prioridad trae `due_kind`: `period_end` (la fecha es el cierre del periodo, no un vencimiento propio: riesgo, notas bajas, cierre), `oldest_pending` (`registros_pendientes`: fecha de la actividad pendiente más antigua), `commitment` (POA) o `null`. Las tres prioridades ya no comparten una fecha falsa. El FE debe rotular `period_end` como «Corte del periodo», no «Vencida».
- `_proposed_slots` y el cálculo de recordatorios (`remind_at`) usan la fecha de Colombia (UTC-5, sin horario de verano; equivale a America/Bogota), no UTC.


## Cambios P8 (final)

**Seguridad (S1-S8).**
- Proxy Node: `req.params[0]` solo acepta `[A-Za-z0-9_-]` separado por `/` (sin `..`, `%`, `\`, `//`, `?`, `#`); además la URL resultante debe empezar por `/api/v1/teacher-agent/` (si no: 400 «Ruta no válida.»). Código en `access/teacherAgentPath.js`; prueba `scripts/test-teacher-agent-path.js`.
- Llave interna (`TEACHER_AGENT_INTERNAL_KEY`, cabecera `X-Internal-Key`): ahora cubre **todo `/api/v1/*`** salvo las rutas exactas `/api/v1/health`, `/api/v1/chat/health`, `/api/v1/teacher-agent/health`. Con la variable definida: 401 sin llave correcta. Sin la variable y con `ENVIRONMENT`/`APP_ENV`/`ENV`/`NODE_ENV` = `production|prod`: 503 (fail closed) y error al arrancar. En desarrollo sin variable: permisivo con warning. El backend EduApp envía la llave en todos sus llamados a la AI (`/chat`, `/chat/teacher`, `/prediction`, `/rag`, proxy). Deuda: los endpoints fuera de `/api/v1` en `app/main.py` (`/procesar-carpeta-dict/` y similares) siguen sin llave.
- `PATCH /evidence/{id}`: `plan_id` debe ser un plan del mismo docente e institución (si no, 400). `reviewer` ya no se toma del cuerpo: se guarda `user_id` del actor autenticado al validar/devolver (se ignora el valor del cliente).
- `POST /plans/prepare`: errores inesperados devuelven 500 con mensaje genérico en español (el detalle va al log); `ValueError` sigue siendo 400.
- `/followup`: `_student_stats`, `_weakest_activities` y `students_below_threshold` filtran matrículas inactivas (`COALESCE(em.estado,'on')='on'`), igual que la fuente de pendientes.

**Borrador de clase (bug 4).**
- `draft.data_summary = {has_academic_data, kinds, note}` (también en `draft_out`): las **notas** (`desempeno`) cuentan como dato académico. El FE debe mostrar `data_summary.note` como pie en lugar de decidir por `logros/evidencias` (el componente `DataSources` hoy no cuenta las notas y dice «No encontré datos académicos suficientes» aunque haya notas).
- `verification` agrega `overall` (`cumple|pendiente_contrastar|bloqueado`), `overall_label`, `overall_detail`, `overall_status` (`ok|warning|block`) y `contrasted_with_sources`. Sin fuentes vigentes (malla/SIE/PEI) el resultado es `pendiente_contrastar` (warning), nunca «Cumple / Sin bloqueos». El FE debe mostrar `overall_label`/`overall_detail` en la cabecera de la verificación; los checks individuales `ok` solo significan «presente en el borrador» (estructura), no «contrastado».

**Cifras entre pantallas (bug 5).** Mismo concepto, distinto recorte; cada cifra trae rótulo y `definition`:
- Mi día `cards[acompanar_grupo].stats.en_riesgo` = estudiantes activos con promedio del período < umbral (con o sin plan). Rótulos/definiciones en `cards[acompanar_grupo].stats_definitions.<campo>.{label,definition}`. `registros_pendientes` cuenta notas (registros), `estudiantes_con_dato_pendiente` cuenta estudiantes.
- Seguimiento `metricas.requieren_apoyo` = en riesgo **sin plan abierto** (por eso 5 < 13). Nuevo `metricas.en_riesgo_total` = todos los de promedio bajo el umbral (equivale al «en riesgo» de Mi día; respeta los selectores). `metricas.*.definition` para cada tarjeta. El FE debe mostrar `label` y `definition` (tooltip o texto secundario) y, si quiere reconciliar, «13 en riesgo = 5 requieren apoyo + N con plan».
- Evidencias `metricas.por_completar.definition` (competencias sin ningún soporte) y nuevo `faltantes_resumen = {count, sin_soporte, brechas_de_calidad, label, definition}`: el botón «Ver faltantes (N)» debe usar `faltantes_resumen.count` y explicar que suma las brechas de calidad de competencias ya vinculadas (por eso difiere de «por completar»).
