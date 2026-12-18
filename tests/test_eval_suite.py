"""The evaluation suite itself, as a pytest entry point: one test per case, plus a baseline gate.

Run offline by default. Use `pytest --eval-provider ollama` or `anthropic` for a live run.
Live runs are not expected to match the recorded baseline exactly, so use a tolerance there.
"""
from pathlib import Path

import pytest

from llm_eval.baseline import compare, load_baseline
from llm_eval.cases import load_cases
from llm_eval.runner import run_case, run_suite

CASES = load_cases(Path(__file__).resolve().parents[1] / "cases")


@pytest.mark.parametrize("case", CASES, ids=[c.id for c in CASES])
def test_case(case, provider, graders):
    result = run_case(case, provider, graders)
    assert result.passed, result.failure_summary()


def test_no_regressions_against_baseline(all_cases, provider, graders, request):
    from conftest import BASELINE

    if request.config.getoption("--eval-provider") != "stub":
        pytest.skip("baseline is recorded against the stub provider")
    deltas = compare(run_suite(all_cases, provider, graders), load_baseline(BASELINE))
    regressed = [f"{d.case_id}: {d.baseline:.2f} -> {d.current:.2f}" for d in deltas if d.is_regression]
    assert not regressed, "regressions: " + ", ".join(regressed)
