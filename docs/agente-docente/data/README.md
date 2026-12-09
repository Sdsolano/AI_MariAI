# Datos / backups

Archivos de respaldo Postgres usados en el entorno de desarrollo del agente docente.

| Archivo | Tamaño aprox. | Uso |
| --- | --- | --- |
| `aca_2.backup` | 3.8 MB | Base de trabajo local típica |
| `estherforero.backup` | 9.3 MB | Backup institucional de referencia |

No sustituyen el `.env` ni las claves OpenAI. El código del agente está en la rama `pablo` de `AI_MariAI`, `EduApp_Frontend` y `EduApp_Backend`.

`extras/` (gitignored) puede contener zips locales pesados (`DOCUMENTOS ESTHER FORERO.zip`, capturas WhatsApp). No se suben al remoto; cópialos a mano si los necesitas.

Si el remoto rechaza los `.backup`, súbelos por otro canal y deja solo este README en git.
