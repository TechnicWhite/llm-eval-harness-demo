"""Test cases as data. Cases live in YAML or JSON files and are loaded into plain dataclasses."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


class CaseError(ValueError):
    """Raised when a case file is malformed."""


CASE_KEYS = {"id", "prompt", "checks", "tags", "repeats", "min_pass_rate", "description"}

# For each check type: it needs at least one key from the first set and may also have those in the second.
CHECK_KEYS: dict[str, tuple[set[str], set[str]]] = {
    "regex": ({"pattern"}, {"ignore_case"}),
    "contains": ({"value", "values"}, set()),
    "forbidden": ({"values", "patterns"}, set()),
    "json_schema": ({"schema"}, set()),
    "length": ({"min_words", "max_words"}, set()),
    "model_graded": ({"grader", "params"}, {"criteria", "threshold"}),
}
RUBRIC_KEYS = {"expect_any", "banned"}


def _reject_unknown(where: str, given: dict[str, Any], allowed: set[str]) -> None:
    unknown = set(given) - allowed
    if unknown:
        raise CaseError(f"{where}: unknown {sorted(unknown)}, allowed {sorted(allowed)}")


def _require_one(where: str, given: dict[str, Any], keys: set[str]) -> None:
    if all(given.get(k) in (None, "", [], {}) for k in keys):
        raise CaseError(f"{where}: needs at least one of {sorted(keys)}")


def _require_lists(where: str, given: dict[str, Any], keys: set[str]) -> None:
    for key in sorted(keys & set(given)):
        if not isinstance(given[key], list):
            raise CaseError(f"{where}: '{key}' must be a list")


def _validate_check(case_id: str, check: dict[str, Any]) -> None:
    """A misspelled key would leave a check with nothing to test, and it would always pass."""
    if "type" not in check:
        raise CaseError(f"{case_id}: every check needs a 'type'")
    kind = check["type"]
    if kind not in CHECK_KEYS:
        raise CaseError(f"{case_id}: unknown check type '{kind}'")
    needed, optional = CHECK_KEYS[kind]
    _reject_unknown(f"{case_id}: {kind}", check, needed | optional | {"type"})
    _require_one(f"{case_id}: {kind}", check, needed)
    _require_lists(f"{case_id}: {kind}", check, {"values", "patterns"})
    if kind == "model_graded" and check.get("grader", "rubric") == "rubric":
        params = check.get("params") or {}
        _reject_unknown(f"{case_id}: rubric params", params, RUBRIC_KEYS)
        _require_one(f"{case_id}: rubric params", params, RUBRIC_KEYS)
        _require_lists(f"{case_id}: rubric params", params, RUBRIC_KEYS)
        if not all(isinstance(group, list) for group in params.get("expect_any") or []):
            raise CaseError(f"{case_id}: rubric params: each 'expect_any' group must be a list")


@dataclass(frozen=True)
class Case:
    id: str
    prompt: str
    checks: list[dict[str, Any]]
    tags: list[str] = field(default_factory=list)
    repeats: int = 1
    min_pass_rate: float = 1.0
    description: str = ""
    system: str = ""  # set once per case file, shared by its cases

    def __post_init__(self) -> None:
        if not self.id:
            raise CaseError("case id must not be empty")
        if self.repeats < 1:
            raise CaseError(f"{self.id}: repeats must be >= 1")
        if not 0.0 < self.min_pass_rate <= 1.0:
            raise CaseError(f"{self.id}: min_pass_rate must be in (0, 1]")
        if not self.checks:
            raise CaseError(f"{self.id}: at least one check is required")
        for check in self.checks:
            _validate_check(self.id, check)


def _from_dict(raw: dict[str, Any], source: str, system: str = "") -> Case:
    _reject_unknown(f"{source}: case {raw.get('id')}", raw, CASE_KEYS)
    try:
        return Case(
            id=str(raw["id"]),
            prompt=str(raw["prompt"]),
            checks=list(raw["checks"]),
            tags=list(raw.get("tags", [])),
            repeats=int(raw.get("repeats", 1)),
            min_pass_rate=float(raw.get("min_pass_rate", 1.0)),
            description=str(raw.get("description", "")),
            system=system,
        )
    except KeyError as exc:
        raise CaseError(f"{source}: missing required field {exc}") from exc


def load_file(path: Path) -> list[Case]:
    text = Path(path).read_text(encoding="utf-8")
    data = json.loads(text) if str(path).endswith(".json") else yaml.safe_load(text)
    system = ""
    if isinstance(data, dict):
        _reject_unknown(str(path), data, {"cases", "system"})
        system = str(data.get("system") or "")
        data = data.get("cases", [])
    if not isinstance(data, list):
        raise CaseError(f"{path}: expected a list of cases")
    return [_from_dict(item, str(path), system) for item in data]


def load_cases(location: Path, tags: list[str] | None = None) -> list[Case]:
    """Load every case from a file or a directory of .yaml/.yml/.json files."""
    location = Path(location)
    files = [location] if location.is_file() else sorted(
        p for p in location.iterdir() if p.suffix in {".yaml", ".yml", ".json"}
    )
    cases: list[Case] = []
    for file in files:
        cases.extend(load_file(file))
    ids = [c.id for c in cases]
    duplicates = {i for i in ids if ids.count(i) > 1}
    if duplicates:
        raise CaseError(f"duplicate case ids: {sorted(duplicates)}")
    if tags:
        cases = [c for c in cases if set(tags) & set(c.tags)]
    return cases
