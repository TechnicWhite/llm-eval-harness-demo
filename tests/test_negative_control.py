"""Negative control: a harness that cannot fail is worthless.

Every case is run against deliberately bad responses and must fail. The same
cases must pass against the good recordings, so a zero here cannot come from a
broken or empty run.
"""
from conftest import BAD_FIXTURES, FIXTURES

from llm_eval.graders import ProviderGrader
from llm_eval.providers import StubProvider
from llm_eval.runner import run_suite


def _run(path, cases):
    provider = StubProvider.from_file(path)
    return run_suite(cases, provider, {"provider": ProviderGrader(provider)})


def test_known_good_responses_pass(all_cases):
    results = _run(FIXTURES, all_cases)
    assert results, "no cases ran"
    assert all(r.passed for r in results), [r.case.id for r in results if not r.passed]


def test_known_bad_responses_fail_every_case(all_cases):
    results = _run(BAD_FIXTURES, all_cases)
    assert len(results) == len(all_cases)
    survivors = [r.case.id for r in results if r.passed]
    assert not survivors, f"bad responses passed these cases: {survivors}"


def test_every_check_type_is_exercised_by_a_failure(all_cases):
    """Report what the negative control could not classify: check types that never failed."""
    failing_types = set()
    for r in _run(BAD_FIXTURES, all_cases):
        for a in r.attempts:
            failing_types.update(c.type for c in a.checks if not c.passed)
    used_types = {spec["type"] for c in all_cases for spec in c.checks}
    assert used_types - failing_types == set(), f"never seen failing: {used_types - failing_types}"
