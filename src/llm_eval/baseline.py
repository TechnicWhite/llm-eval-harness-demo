"""Regression baselines: per-case pass rates saved to JSON and compared on later runs."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .runner import CaseResult


@dataclass(frozen=True)
class Delta:
    case_id: str
    baseline: float | None
    current: float
    kind: str  # regression, improvement, new, unchanged

    @property
    def is_regression(self) -> bool:
        return self.kind == "regression"


def to_baseline(results: list[CaseResult]) -> dict[str, float]:
    return {r.case.id: round(r.pass_rate, 4) for r in results}


def save_baseline(results: list[CaseResult], path: Path) -> None:
    Path(path).write_text(json.dumps(to_baseline(results), indent=2, sort_keys=True) + "\n", encoding="utf-8")


def load_baseline(path: Path) -> dict[str, float]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def compare(results: list[CaseResult], baseline: dict[str, float], tolerance: float = 0.0) -> list[Delta]:
    """A regression is a pass rate that fell by more than `tolerance` since the baseline."""
    deltas = []
    for r in results:
        prior = baseline.get(r.case.id)
        current = round(r.pass_rate, 4)  # the baseline is saved to 4 places, so compare at 4 places
        if prior is None:
            kind = "new"
        elif current < round(prior - tolerance, 4):
            kind = "regression"
        elif current > round(prior + tolerance, 4):
            kind = "improvement"
        else:
            kind = "unchanged"
        deltas.append(Delta(r.case.id, prior, r.pass_rate, kind))
    return deltas
