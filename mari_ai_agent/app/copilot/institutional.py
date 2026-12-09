"""Institutional context (POA, malla, SIE, PEI, calendar) + PEI alignment."""
from __future__ import annotations

import re
import unicodedata
from datetime import date, datetime
from typing import Any, Dict, List, Optional

from sqlalchemy.orm import Session

from app.copilot import repo

DOC_TYPE_ALIASES = {
    "poa": "poa",
    "plan operativo": "poa",
    "plan operativo anual": "poa",
    "calendario": "calendario",
    "cronograma": "calendario",
    "cortes": "calendario",
    "malla": "malla",
    "malla curricular": "malla",
    "sie": "sie",
    "sistema institucional de evaluacion": "sie",
    "sistema institucional de evaluación": "sie",
    "pei": "pei",
    "proyecto educativo institucional": "pei",
    "plantilla": "plantilla",
    "otro": "otro",
}

EXPECTED_DOCS = ("poa", "calendario", "malla", "sie", "pei")


def normalize_doc_type(value: str) -> str:
    key = (value or "").strip().lower()
    return DOC_TYPE_ALIASES.get(key, key if key else "otro")


def create_document(
    db: Session,
    *,
    institution_id: str,
    doc_type: str,
    name: str,
    content: str = "",
    meta: Optional[dict] = None,
    version: Optional[int] = None,
    created_by: Optional[str] = None,
) -> Dict[str, Any]:
    if not name.strip():
        raise ValueError("El nombre del documento es requerido.")
    norm_type = normalize_doc_type(doc_type)
    if not content.strip() and not (meta or {}):
        raise ValueError("El documento necesita contenido o metadatos.")

    doc = repo.add_document_version(
        db,
        institution_id=institution_id,
        doc_type=norm_type,
        name=name.strip(),
        content=content or "",
        meta=meta or {},
        version=version,
        created_by=created_by,
    )
    return _doc_to_dict(doc)


def _doc_to_dict(doc) -> Dict[str, Any]:
    return {
        "id": doc.id,
        "institution_id": doc.institution_id,
        "doc_type": doc.doc_type,
        "name": doc.name,
        "version": doc.version,
        "content_preview": (doc.content or "")[:280],
        "meta": doc.meta or {},
        "is_active": doc.is_active,
        "created_at": doc.created_at.isoformat() if doc.created_at else None,
    }


def context_summary(
    db: Session,
    institution_id: str,
    *,
    now: Optional[date] = None,
) -> Dict[str, Any]:
    docs = repo.list_active_docs(db, institution_id)
    by_type: Dict[str, List[Dict[str, Any]]] = {}
    for d in docs:
        by_type.setdefault(d.doc_type, []).append(_doc_to_dict(d))

    rules = repo.active_rules(db, institution_id)
    missing = [t for t in EXPECTED_DOCS if t not in by_type]

    def has_doc(t: str) -> bool:
        return t in by_type

    # Deadlines from calendar/POA meta.
    deadlines: List[Dict[str, Any]] = []
    for t in ("calendario", "poa", "malla"):
        for d in by_type.get(t, []):
            for item in (d.get("meta") or {}).get("cortes", []) or []:
                if item.get("date"):
                    deadlines.append(
                        {
                            "label": item.get("label") or item.get("nombre") or "Corte",
                            "date": item.get("date"),
                            "type": item.get("type") or "cierre",
                            "source": f"{t}:{d['name']} v{d['version']}",
                        }
                    )

    today = now or datetime.utcnow().date()
    upcoming = []
    for item in deadlines:
        try:
            parsed = datetime.fromisoformat(str(item["date"])).date()
        except ValueError:
            continue
        days = (parsed - today).days
        if days >= 0:
            upcoming.append({**item, "days_left": days})
    upcoming.sort(key=lambda x: x["days_left"])

    obligations: List[Dict[str, Any]] = []
    for t in ("poa", "calendario"):
        for d in by_type.get(t, []):
            for item in (d.get("meta") or {}).get("obligations", []) or []:
                obligations.append(
                    {
                        "label": item.get("label") or item.get("nombre") or "Obligación",
                        "due": item.get("due") or item.get("date"),
                        "responsible": item.get("responsible"),
                        "source": f"{t}:{d['name']} v{d['version']}",
                    }
                )

    return {
        "institution_id": institution_id,
        "generated_at": datetime.utcnow().isoformat(),
        "documents": by_type,
        "obligations": obligations,
        "active_rules": [
            {
                "code": r.code,
                "name": r.name,
                "scope": r.scope,
                "version": r.version,
                "severity": r.severity,
            }
            for r in rules
        ],
        "missing_documents": missing,
        "deadlines": upcoming,
        "capabilities": {
            "revision_pendientes": has_doc("poa") or has_doc("calendario"),
            "malla_coverage": has_doc("malla"),
            "sie_verification": len(rules) > 0,
            "pei_alignment": has_doc("pei"),
            "templates": True,
        },
        "limits": [
            f"Sin documento {t.upper()}: sus verificaciones quedan como no evaluables."
            for t in missing
        ],
    }


# ----------------------------- PEI alignment -----------------------------

def _fold(text: str) -> str:
    text = (text or "").strip().lower()
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", text)


def _tokens(text: str) -> set[str]:
    return {
        t
        for t in re.findall(r"[a-z0-9áéíóúüñ]{4,}", _fold(text))
        if t not in {"para", "como", "desde", "entre", "sobre", "este", "esta", "esos", "unas"}
    }


def pei_alignment(
    db: Session, institution_id: str, activity_text: str
) -> Dict[str, Any]:
    doc = repo.active_doc(db, institution_id, "pei")
    if not doc:
        return {
            "available": False,
            "reason": "No hay PEI activo vinculado para esta institución.",
            "matches": [],
        }
    criteria = (doc.meta or {}).get("criteria") or []
    if not criteria:
        return {
            "available": False,
            "reason": "El PEI está vinculado pero no tiene criterios observables configurados.",
            "matches": [],
        }

    activity_tokens = _tokens(activity_text)
    matches = []
    for crit in criteria:
        keywords = crit.get("keywords") or _tokens(crit.get("text", ""))
        if not isinstance(keywords, (list, set, tuple)):
            keywords = _tokens(str(keywords))
        kw = {_fold(str(k)) for k in keywords}
        overlap = sorted(activity_tokens & kw)
        if overlap:
            matches.append(
                {
                    "code": crit.get("code") or crit.get("id"),
                    "text": crit.get("text") or crit.get("description"),
                    "overlap": overlap,
                    "suggestion": crit.get("suggestion")
                    or "Incorpora una evidencia explícita de este criterio en la guía.",
                }
            )
    return {
        "available": True,
        "pei_name": doc.name,
        "pei_version": doc.version,
        "matches": matches,
        "review_required": True,
        "disclaimer": (
            "Es una alineación sugerida para revisión; no es un cumplimiento "
            "verificado ni una aprobación institucional."
        ),
    }
