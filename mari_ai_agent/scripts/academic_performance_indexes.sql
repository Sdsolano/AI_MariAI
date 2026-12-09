-- Índices de apoyo para consultas del agente sobre el esquema académico.
-- Aplicar una vez después de restaurar un backup (idempotente).

CREATE INDEX IF NOT EXISTS idx_notas_idact_mat
    ON acad_actividades_notas (idactividad, idmatricula);
CREATE INDEX IF NOT EXISTS idx_notas_idmat
    ON acad_actividades_notas (idmatricula);
CREATE INDEX IF NOT EXISTS idx_act_idga_periodo
    ON acad_actividades (idgrados_asignatura, idperiodo, fechafin_actividad);
CREATE INDEX IF NOT EXISTS idx_ga_iddocente
    ON acad_gradosasignaturas (iddocente);
CREATE INDEX IF NOT EXISTS idx_estumatricula_grupo
    ON acad_estumatricula (idgrados_grupos);
CREATE INDEX IF NOT EXISTS idx_matacad_estumatricula
    ON acad_matricula_academica (idestumatricula);

ANALYZE acad_actividades_notas;
ANALYZE acad_actividades;
ANALYZE acad_gradosasignaturas;
ANALYZE acad_estumatricula;
ANALYZE acad_matricula_academica;
