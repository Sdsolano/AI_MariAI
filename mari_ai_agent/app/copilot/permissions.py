"""Lightweight role/tenant guards for the copilot endpoints.

Modelo de confianza
-------------------
La AI NO autentica usuarios: va detrás del backend EduApp, que verifica el JWT
y reenvía la identidad ya derivada de él (usuario, rol, institución). Para que
un cliente que llegue directo a la AI no pueda declararse ``admin`` o
``coordinacion``, el backend firma la llamada con una llave interna compartida
(cabecera ``X-Internal-Key``, valor en la variable de entorno
``TEACHER_AGENT_INTERNAL_KEY``; nunca se imprime ni se registra).

* Si la variable NO está definida y el entorno es de desarrollo/tests no se
  exige llave y el rol declarado se acepta como antes (se avisa una vez en el log).
* Si NO está definida y el entorno es producción (``ENVIRONMENT``/``APP_ENV``/
  ``ENV``/``NODE_ENV`` = production|prod), falla cerrado: las rutas protegidas
  responden 503 y se registra un error claro al arrancar.
* Si está definida, ``InternalKeyMiddleware`` rechaza con 401 las llamadas a
  ``/api/v1/*`` (salvo health) sin la llave correcta y ``resolve_actor`` rechaza
  con 403 cualquier rol elevado (coordinación, rectoría, admin) que no venga en
  una llamada de confianza.
* Un docente solo puede leer/escribir su propio ``iddocente``
  (``assert_can_read_teacher``).
"""
from __future__ import annotations

import contextvars
import hmac
import logging
import os
from dataclasses import dataclass
from typing import Optional

from fastapi import HTTPException

logger = logging.getLogger(__name__)

VALID_ROLES = {"docente", "coordinacion", "rectoria", "admin"}
READ_SCOPES = {"coordinacion", "rectoria", "admin"}
# Roles que pueden validar o devolver evidencias (persona evaluadora).
REVIEW_ROLES = {"coordinacion", "rectoria", "admin"}

INTERNAL_KEY_ENV = "TEACHER_AGENT_INTERNAL_KEY"
INTERNAL_KEY_HEADER = "x-internal-key"
_PROTECTED_PREFIX = "/api/v1"
# Rutas públicas (comparación exacta, sin barra final).
_PUBLIC_PATHS = {
    "/api/v1/health",
    "/api/v1/chat/health",
    "/api/v1/teacher-agent/health",
}
_PROD_ENV_VARS = ("ENVIRONMENT", "APP_ENV", "ENV", "NODE_ENV")
_PROD_VALUES = {"production", "prod"}

# True cuando la petición en curso trae la llave interna correcta (o no se exige).
_trusted_call: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "teacher_agent_trusted_call", default=True
)
_warned_open = False


def internal_key() -> str:
    return (os.environ.get(INTERNAL_KEY_ENV) or "").strip()


def is_production() -> bool:
    """True si alguna variable de entorno de despliegue indica producción."""
    for name in _PROD_ENV_VARS:
        if (os.environ.get(name) or "").strip().lower() in _PROD_VALUES:
            return True
    return False


def is_protected_path(path: str) -> bool:
    norm = path.rstrip("/") or "/"
    if norm in _PUBLIC_PATHS:
        return False
    return norm == _PROTECTED_PREFIX or path.startswith(_PROTECTED_PREFIX + "/")


def check_internal_key_config() -> bool:
    """Registra un error claro si en producción falta la llave (fail closed)."""
    if is_production() and not internal_key():
        logger.error(
            "%s NO está definida y el entorno es de producción: la AI rechazará "
            "con 503 las rutas /api/v1/* (salvo health) hasta configurarla "
            "(misma llave que el backend EduApp).", INTERNAL_KEY_ENV,
        )
        return False
    return True


def key_matches(candidate: Optional[str]) -> bool:
    """Compara en tiempo constante. Sin llave configurada, todo se acepta."""
    expected = internal_key()
    if not expected:
        return True
    return hmac.compare_digest(
        (candidate or "").encode("utf-8"), expected.encode("utf-8")
    )


class InternalKeyMiddleware:
    """ASGI puro: valida ``X-Internal-Key`` y marca la llamada como de confianza."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        global _warned_open
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        expected = internal_key()
        path = scope.get("path", "")
        protected = is_protected_path(path)
        if not expected and protected and is_production():
            body = ('{"detail":"Servicio no disponible: falta configurar la llave '
                    'interna de la AI."}').encode("utf-8")
            await send({"type": "http.response.start", "status": 503, "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode()),
            ]})
            await send({"type": "http.response.body", "body": body})
            return
        if not expected and not _warned_open:
            _warned_open = True
            logger.warning(
                "%s no está definida: la AI acepta el rol declarado por el cliente "
                "(solo para desarrollo).", INTERNAL_KEY_ENV,
            )
        headers = {k.decode("latin-1").lower(): v.decode("latin-1")
                   for k, v in scope.get("headers", [])}
        ok = key_matches(headers.get(INTERNAL_KEY_HEADER))
        if not ok and protected:
            body = b'{"detail":"Llamada no autorizada al agente docente."}'
            await send({"type": "http.response.start", "status": 401, "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode()),
            ]})
            await send({"type": "http.response.body", "body": body})
            return
        token = _trusted_call.set(ok)
        try:
            return await self.app(scope, receive, send)
        finally:
            _trusted_call.reset(token)


@dataclass(frozen=True)
class CopilotActor:
    user_id: str
    role: str = "docente"
    institution_id: str = "default"

    @property
    def is_teacher(self) -> bool:
        return self.role == "docente"

    @property
    def can_read_others(self) -> bool:
        return self.role in READ_SCOPES


def resolve_actor(
    user_id: str,
    role: Optional[str] = None,
    institution_id: Optional[str] = None,
) -> CopilotActor:
    if not user_id:
        raise HTTPException(status_code=400, detail="user_id es requerido")
    role = (role or "docente").strip().lower()
    if role not in VALID_ROLES:
        raise HTTPException(
            status_code=400,
            detail=f"Rol inválido. Usa uno de: {sorted(VALID_ROLES)}",
        )
    if role in READ_SCOPES and not _trusted_call.get():
        raise HTTPException(
            status_code=403,
            detail="Un rol elevado solo se acepta en llamadas firmadas por el backend.",
        )
    return CopilotActor(
        user_id=str(user_id),
        role=role,
        institution_id=(institution_id or "default").strip() or "default",
    )


def _as_int(value: str) -> Optional[int]:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def assert_can_read_teacher(actor: CopilotActor, iddocente: int) -> None:
    if actor.can_read_others:
        return
    if _as_int(actor.user_id) != int(iddocente):
        raise HTTPException(
            status_code=403,
            detail="Un docente solo puede consultar su propio contexto.",
        )


def assert_can_write(actor: CopilotActor) -> None:
    if actor.role in {"docente", "admin"}:
        return
    raise HTTPException(
        status_code=403,
        detail="Este rol no puede crear o modificar registros del docente.",
    )


def assert_can_review(actor: CopilotActor) -> None:
    """Validar o devolver una evidencia es decisión de la persona evaluadora."""
    if actor.role in REVIEW_ROLES:
        return
    raise HTTPException(
        status_code=403,
        detail="La validación la hace la persona evaluadora (coordinación o rectoría). "
               "Como docente puedes enviar la evidencia a revisión.",
    )


def assert_can_publish_institutional(actor: CopilotActor) -> None:
    """Publishing institutional sources (POA/SIE/PEI/malla/templates) is
    reserved to an authorized academic or administrative role."""
    if actor.role in {"coordinacion", "rectoria", "admin"}:
        return
    raise HTTPException(
        status_code=403,
        detail="Solo coordinación, rectoría o admin pueden publicar fuentes institucionales.",
    )


def assert_can_report(actor: CopilotActor) -> None:
    if actor.role in READ_SCOPES:
        return
    raise HTTPException(
        status_code=403,
        detail="Los reportes institucionales requieren rol de coordinación, rectoría o admin.",
    )
