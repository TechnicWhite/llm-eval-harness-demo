"""Runs cases against a provider with repeat-n flaky handling."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from .cases import Case
from .checks import CheckResult, run_check
from .graders import GradeContext, Grader
from .providers import Provider


@dataclass
class AttemptResult:
    attempt: int
    response: str
    checks: list[CheckResult]
    error: str = ""

    @property
    def passed(self) -> bool:
        return not self.error and all(c.passed for c in self.checks)


@dataclass
class CaseResult:
    case: Case
    attempts: list[AttemptResult] = field(default_factory=list)

    @property
    def pass_rate(self) -> float:
        return sum(a.passed for a in self.attempts) / len(self.attempts)

    @property
    def passed(self) -> bool:
        return self.pass_rate >= self.case.min_pass_rate

    @property
    def status(self) -> str:
        """pass, flaky (passed the threshold but not every attempt), or fail."""
        if not self.passed:
            return "fail"
        return "pass" if self.pass_rate == 1.0 else "flaky"

    def failure_summary(self) -> str:
        lines = [f"{self.case.id}: pass rate {self.pass_rate:.2f}, need {self.case.min_pass_rate:.2f}"]
        for a in self.attempts:
            if not a.passed:
                reasons = a.error or "; ".join(c.detail for c in a.checks if not c.passed)
                lines.append(f"  attempt {a.attempt}: {reasons}")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.case.id,
            "status": self.status,
            "pass_rate": self.pass_rate,
            "min_pass_rate": self.case.min_pass_rate,
            "attempts": [asdict(a) | {"passed": a.passed} for a in self.attempts],
        }


def run_case(case: Case, provider: Provider, graders: dict[str, Grader] | None = None) -> CaseResult:
    result = CaseResult(case)
    for i in range(case.repeats):
        try:
            response = provider.generate(case.prompt, key=case.id, attempt=i, system=case.system)
        except Exception as exc:  # a provider failure is a failed attempt, not a crashed run
            result.attempts.append(AttemptResult(i, "", [], error=f"{type(exc).__name__}: {exc}"))
            continue
        ctx = GradeContext(case.id, case.prompt, response, i)
        try:
            checks = [run_check(spec, ctx, graders) for spec in case.checks]
        except Exception as exc:  # a grader failure (for example a missing grader fixture) is a failed attempt
            result.attempts.append(AttemptResult(i, response, [], error=f"{type(exc).__name__}: {exc}"))
            continue
        result.attempts.append(AttemptResult(i, response, checks))
    return result


def run_suite(cases: list[Case], provider: Provider, graders: dict[str, Grader] | None = None) -> list[CaseResult]:
    return [run_case(c, provider, graders) for c in cases]
