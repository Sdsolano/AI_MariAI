"""Deterministic SIE rule evaluation.

Only rules that an institution has configured and reviewed can produce a
verdict. A missing or unsupported rule must never be reported as compliance:
it becomes ``no_evaluable``.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

CUMPLE = "cumple"
REQUIERE_REVISION = "requiere_revision"
NO_CUMPLE = "no_cumple"
NO_EVALUABLE = "no_evaluable"


def _num(value: Any) -> Optional[float]:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _is_blank(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return not value.strip()
    if isinstance(value, (list, tuple, dict, set)):
        return len(value) == 0
    return False


def _collect_numbers(payload: Dict[str, Any], field: str) -> Optional[List[float]]:
    raw = payload.get(field)
    if raw is None:
        return None
    if isinstance(raw, (int, float)):
        return [float(raw)]
    if isinstance(raw, (list, tuple)):
        out: List[float] = []
        for item in raw:
            if isinstance(item, dict):
                n = _num(item.get(field, item.get("valor", item.get("value"))))
            else:
                n = _num(item)
            if n is None:
                return None
            out.append(n)
        return out
    return None


def evaluate_condition(condition: Dict[str, Any], payload: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    if not isinstance(condition, dict) or not condition:
        return NO_EVALUABLE, {"reason": "condición no configurada"}

    ctype = str(condition.get("type") or "").strip().lower()

    if ctype == "all":
        results = [evaluate_condition(c, payload) for c in condition.get("conditions", [])]
        statuses = [r[0] for r in results]
        if NO_CUMPLE in statuses:
            return NO_CUMPLE, {"results": [r[1] for r in results]}
        if NO_EVALUABLE in statuses:
            return NO_EVALUABLE, {"results": [r[1] for r in results]}
        if REQUIERE_REVISION in statuses:
            return REQUIERE_REVISION, {"results": [r[1] for r in results]}
        return CUMPLE, {"results": [r[1] for r in results]}

    if ctype == "any":
        results = [evaluate_condition(c, payload) for c in condition.get("conditions", [])]
        statuses = [r[0] for r in results]
        if CUMPLE in statuses:
            return CUMPLE, {"results": [r[1] for r in results]}
        if NO_EVALUABLE in statuses:
            return NO_EVALUABLE, {"results": [r[1] for r in results]}
        if NO_CUMPLE in statuses:
            return NO_CUMPLE, {"results": [r[1] for r in results]}
        return REQUIERE_REVISION, {"results": [r[1] for r in results]}

    if ctype == "not":
        status, ev = evaluate_condition(condition.get("condition", {}), payload)
        inv = {
            CUMPLE: NO_CUMPLE,
            NO_CUMPLE: CUMPLE,
            REQUIERE_REVISION: REQUIERE_REVISION,
            NO_EVALUABLE: NO_EVALUABLE,
        }[status]
        return inv, {"inner": ev}

    if ctype == "sum_equals":
        field = condition.get("field") or condition.get("source")
        values = _collect_numbers(payload, field) if field else None
        if values is None:
            return NO_EVALUABLE, {"reason": f"falta el dato '{field}'"}
        target = _num(condition.get("target", condition.get("expected")))
        tolerance = _num(condition.get("tolerance", 0.01)) or 0.01
        if target is None:
            return NO_EVALUABLE, {"reason": "la regla no define un valor esperado"}
        total = sum(values)
        ok = abs(total - target) <= tolerance
        status = CUMPLE if ok else NO_CUMPLE
        return status, {
            "field": field,
            "values": values,
            "total": round(total, 4),
            "expected": target,
            "tolerance": tolerance,
        }

    if ctype == "required_fields":
        fields = condition.get("fields") or []
        if not fields:
            return NO_EVALUABLE, {"reason": "la regla no define campos"}
        missing = [f for f in fields if _is_blank(payload.get(f))]
        if missing:
            return NO_CUMPLE, {"missing_fields": missing}
        return CUMPLE, {"checked_fields": fields}

    if ctype == "value_range":
        field = condition.get("field")
        if field is None:
            return NO_EVALUABLE, {"reason": "la regla no define campo"}
        if _is_blank(payload.get(field)):
            return NO_EVALUABLE, {"reason": f"falta el dato '{field}'"}
        value = _num(payload.get(field))
        if value is None:
            return NO_EVALUABLE, {"reason": f"'{field}' no es numérico"}
        lo = _num(condition.get("min"))
        hi = _num(condition.get("max"))
        if lo is None and hi is None:
            return NO_EVALUABLE, {"reason": "la regla no define rango"}
        ok = (lo is None or value >= lo) and (hi is None or value <= hi)
        return (CUMPLE if ok else NO_CUMPLE), {
            "field": field, "value": value, "min": lo, "max": hi,
        }

    if ctype == "equals":
        field = condition.get("field")
        if field is None:
            return NO_EVALUABLE, {"reason": "la regla no define campo"}
        if _is_blank(payload.get(field)):
            return NO_EVALUABLE, {"reason": f"falta el dato '{field}'"}
        expected = condition.get("target", condition.get("expected"))
        actual = payload.get(field)
        if isinstance(expected, (int, float)) or isinstance(actual, (int, float)):
            a, e = _num(actual), _num(expected)
            if a is None or e is None:
                return NO_EVALUABLE, {"reason": "comparación numérica inválida"}
            tol = _num(condition.get("tolerance", 0.001)) or 0.001
            ok = abs(a - e) <= tol
        else:
            ok = str(actual).strip().lower() == str(expected).strip().lower()
        return (CUMPLE if ok else NO_CUMPLE), {
            "field": field, "actual": actual, "expected": expected,
        }

    if ctype in {"required_document", "document_required"}:
        doc_type = condition.get("doc_type") or condition.get("document")
        available = payload.get("available_docs") or []
        if not doc_type:
            return NO_EVALUABLE, {"reason": "la regla no define documento"}
        names = {str(d).strip().lower() for d in available}
        ok = str(doc_type).strip().lower() in names
        return (CUMPLE if ok else NO_CUMPLE), {
            "doc_type": doc_type, "available_docs": sorted(names),
        }

    if ctype == "presence":
        field = condition.get("field")
        if field is None:
            return NO_EVALUABLE, {"reason": "la regla no define campo"}
        ok = not _is_blank(payload.get(field))
        return (CUMPLE if ok else NO_CUMPLE), {"field": field}

    return NO_EVALUABLE, {"reason": f"tipo de regla no soportado: {ctype}"}


def evaluate_rule(rule: Any, payload: Dict[str, Any]) -> Dict[str, Any]:
    """Evaluate a single SieRule ORM object / dict."""
    if isinstance(rule, dict):
        code = rule.get("code")
        name = rule.get("name")
        severity = rule.get("severity", "media")
        condition = rule.get("condition") or {}
        exceptions = rule.get("exceptions") or {}
        requires_evidence = rule.get("requires_evidence", True)
        version = rule.get("version")
    else:
        code = rule.code
        name = rule.name
        severity = rule.severity
        condition = rule.condition or {}
        exceptions = rule.exceptions or {}
        requires_evidence = rule.requires_evidence
        version = rule.version

    exemptions = {
        str(x).strip().lower()
        for x in (payload.get("exemptions") or payload.get("excepciones") or [])
    }
    exempt_codes = {str(x).strip().lower() for x in (exceptions.get("codes") or [])}
    if str(code).strip().lower() in exemptions or str(code).strip().lower() in exempt_codes:
        return {
            "code": code,
            "name": name,
            "severity": severity,
            "version": version,
            "status": NO_EVALUABLE,
            "reason": "excepción registrada para esta regla",
            "evidence": {"exceptions": exceptions},
        }

    status, evidence = evaluate_condition(condition, payload)
    if status == CUMPLE and requires_evidence and not evidence:
        status = REQUIERE_REVISION

    return {
        "code": code,
        "name": name,
        "severity": severity,
        "version": version,
        "status": status,
        "reason": evidence.get("reason") if isinstance(evidence, dict) else None,
        "evidence": evidence,
    }


def verify_rules(
    rules: List[Any], payload: Dict[str, Any]
) -> Dict[str, Any]:
    results = [evaluate_rule(r, payload) for r in rules]
    evaluated_codes = {str(r["code"]).strip().lower() for r in results}

    # A caller can declare which rule codes are expected for this scope. A
    # missing expected rule is not compliance: it is not evaluable.
    required_codes = [
        str(c).strip() for c in (payload.get("required_rule_codes") or [])
        if str(c).strip()
    ]
    for code in required_codes:
        if code.lower() not in evaluated_codes:
            results.append(
                {
                    "code": code,
                    "name": None,
                    "severity": "alta",
                    "version": None,
                    "status": NO_EVALUABLE,
                    "reason": "regla requerida no configurada",
                    "evidence": {},
                }
            )

    counts = {
        CUMPLE: 0,
        NO_CUMPLE: 0,
        REQUIERE_REVISION: 0,
        NO_EVALUABLE: 0,
    }
    for r in results:
        counts[r["status"]] = counts.get(r["status"], 0) + 1

    if not results:
        overall = NO_EVALUABLE
    elif counts[NO_CUMPLE]:
        overall = NO_CUMPLE
    elif counts[NO_EVALUABLE]:
        overall = NO_EVALUABLE
    elif counts[REQUIERE_REVISION]:
        overall = REQUIERE_REVISION
    else:
        overall = CUMPLE

    return {
        "overall": overall,
        "counts": counts,
        "results": results,
        "rules_evaluated": len(results),
        "missing_required_rules": [
            c for c in required_codes if c.lower() not in evaluated_codes
        ],
        "evaluated_at": __import__("datetime").datetime.utcnow().isoformat(),
    }
