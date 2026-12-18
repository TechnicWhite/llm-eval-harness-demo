"""Deterministic checks plus the dispatcher that also runs model-graded checks."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Callable

from .graders import GradeContext, Grader, get_grader


@dataclass(frozen=True)
class CheckResult:
    type: str
    passed: bool
    detail: str


def _extract_json(text: str) -> Any:
    """Parse JSON, tolerating a surrounding markdown code fence."""
    stripped = text.strip()
    fence = re.match(r"^```(?:json)?\s*(.*?)\s*```$", stripped, re.DOTALL)
    return json.loads(fence.group(1) if fence else stripped)


_TYPES = {"object": dict, "array": list, "string": str, "boolean": bool, "null": type(None)}


def validate_schema(value: Any, schema: dict[str, Any], path: str = "$") -> list[str]:
    """Small JSON-schema subset: type, required, properties, enum, items, minimum, maximum."""
    errors: list[str] = []
    expected = schema.get("type")
    if expected == "number":
        ok = isinstance(value, (int, float)) and not isinstance(value, bool)
    elif expected == "integer":
        ok = isinstance(value, int) and not isinstance(value, bool)
    elif expected:
        ok = isinstance(value, _TYPES[expected])
    else:
        ok = True
    if not ok:
        return [f"{path}: expected {expected}, got {type(value).__name__}"]
    if "enum" in schema and value not in schema["enum"]:
        errors.append(f"{path}: {value!r} not in {schema['enum']}")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            errors.append(f"{path}: {value} below minimum {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            errors.append(f"{path}: {value} above maximum {schema['maximum']}")
    if isinstance(value, dict):
        for name in schema.get("required", []):
            if name not in value:
                errors.append(f"{path}: missing required '{name}'")
        for name, sub in schema.get("properties", {}).items():
            if name in value:
                errors.extend(validate_schema(value[name], sub, f"{path}.{name}"))
    if isinstance(value, list) and "items" in schema:
        for i, item in enumerate(value):
            errors.extend(validate_schema(item, schema["items"], f"{path}[{i}]"))
    return errors


def check_json_schema(response: str, spec: dict[str, Any]) -> tuple[bool, str]:
    try:
        data = _extract_json(response)
    except ValueError as exc:
        return False, f"not valid JSON: {exc}"
    errors = validate_schema(data, spec["schema"])
    return (not errors, "; ".join(errors) if errors else "schema satisfied")


def check_regex(response: str, spec: dict[str, Any]) -> tuple[bool, str]:
    flags = re.IGNORECASE if spec.get("ignore_case", True) else 0
    found = re.search(spec["pattern"], response, flags) is not None
    return found, ("pattern matched" if found else f"pattern not found: {spec['pattern']}")


def check_contains(response: str, spec: dict[str, Any]) -> tuple[bool, str]:
    text = response.lower()
    values = spec.get("values") or [spec["value"]]
    missing = [v for v in values if v.lower() not in text]
    return (not missing, "all present" if not missing else f"missing: {missing[0]!r}")


def check_forbidden(response: str, spec: dict[str, Any]) -> tuple[bool, str]:
    text = response.lower()
    for phrase in spec.get("values", []):
        if phrase.lower() in text:
            return False, f"forbidden phrase present: {phrase!r}"
    for pattern in spec.get("patterns", []):
        if re.search(pattern, response, re.IGNORECASE):
            return False, f"forbidden pattern present: {pattern}"
    return True, "no forbidden content"


def check_length(response: str, spec: dict[str, Any]) -> tuple[bool, str]:
    words = len(response.split())
    low, high = spec.get("min_words", 0), spec.get("max_words", float("inf"))
    return (low <= words <= high, f"{words} words (allowed {low}..{high})")


_DETERMINISTIC: dict[str, Callable[[str, dict[str, Any]], tuple[bool, str]]] = {
    "json_schema": check_json_schema,
    "regex": check_regex,
    "contains": check_contains,
    "forbidden": check_forbidden,
    "length": check_length,
}


def run_check(
    spec: dict[str, Any],
    ctx: GradeContext,
    graders: dict[str, Grader] | None = None,
) -> CheckResult:
    kind = spec["type"]
    if kind == "model_graded":
        name = spec.get("grader", "rubric")
        grader = (graders or {}).get(name) or get_grader(name)
        grade = grader.grade(ctx, spec.get("criteria", ""), spec.get("params", {}))
        threshold = float(spec.get("threshold", 0.7))
        return CheckResult(kind, grade.score >= threshold, f"score {grade.score:.2f} (need {threshold:.2f}): {grade.reason}")
    if kind not in _DETERMINISTIC:
        raise ValueError(f"unknown check type '{kind}'")
    passed, detail = _DETERMINISTIC[kind](ctx.response, spec)
    return CheckResult(kind, passed, detail)
