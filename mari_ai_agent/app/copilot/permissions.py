"""Lightweight role/tenant guards for the copilot endpoints.

The legacy API is unauthenticated and trusts the caller-provided user id. The
copilot keeps that pragmatic contract but adds explicit role + institution
checks so a teacher cannot read another teacher's context and a tenant cannot
see another tenant's rows. A real deployment should replace the declared role
with the value from the verified JWT.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from fastapi import HTTPException

VALID_ROLES = {"docente", "coordinacion", "rectoria", "admin"}
READ_SCOPES = {"coordinacion", "rectoria", "admin"}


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
