"""Estados de evidencia compartidos (fuente única).

``EVIDENCE_TO_REVIEW``: soportes ya enviados que esperan la decisión de la
persona evaluadora (lo que Mi día, el panel y el asistente llaman "por revisar").
``EVIDENCE_TO_COMPLETE``: soportes que aún necesitan trabajo del docente.
``REVIEW_DECISIONS``: decisiones que solo toma la persona evaluadora.
"""
from __future__ import annotations

EVIDENCE_TO_REVIEW = ("por_revisar",)
EVIDENCE_TO_COMPLETE = ("sugerida", "devuelta")
REVIEW_DECISIONS = frozenset({"validada", "devuelta"})
