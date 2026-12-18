"""Test cases as data. Cases live in YAML or JSON files and are loaded into plain dataclasses."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


class CaseError(ValueError):
    """Raised when a case file is malformed."""


@dataclass(frozen=True)
class Case:
    id: str
    prompt: str
    checks: list[dict[str, Any]]
    tags: list[str] = field(default_factory=list)
    repeats: int = 1
    min_pass_rate: float = 1.0
    description: str = ""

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
            if "type" not in check:
                raise CaseError(f"{self.id}: every check needs a 'type'")


def _from_dict(raw: dict[str, Any], source: str) -> Case:
    try:
        return Case(
            id=str(raw["id"]),
            prompt=str(raw["prompt"]),
            checks=list(raw["checks"]),
            tags=list(raw.get("tags", [])),
            repeats=int(raw.get("repeats", 1)),
            min_pass_rate=float(raw.get("min_pass_rate", 1.0)),
            description=str(raw.get("description", "")),
        )
    except KeyError as exc:
        raise CaseError(f"{source}: missing required field {exc}") from exc


def load_file(path: Path) -> list[Case]:
    text = Path(path).read_text(encoding="utf-8")
    data = json.loads(text) if str(path).endswith(".json") else yaml.safe_load(text)
    if isinstance(data, dict):
        data = data.get("cases", [])
    if not isinstance(data, list):
        raise CaseError(f"{path}: expected a list of cases")
    return [_from_dict(item, str(path)) for item in data]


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
