import os
from pathlib import Path

import pytest

from llm_eval.cases import load_cases
from llm_eval.graders import ProviderGrader
from llm_eval.providers import ProviderUnavailable, make_provider

ROOT = Path(__file__).resolve().parents[1]
CASES_DIR = ROOT / "cases"
FIXTURES = ROOT / "fixtures" / "recorded.json"
BAD_FIXTURES = ROOT / "tests" / "data" / "bad_responses.json"
BASELINE = ROOT / "baselines" / "baseline.json"


def pytest_addoption(parser):
    parser.addoption("--eval-provider", default=os.environ.get("EVAL_PROVIDER", "stub"),
                     help="stub (default, offline), ollama, or anthropic")


@pytest.fixture(scope="session")
def provider(request):
    name = request.config.getoption("--eval-provider")
    try:
        return make_provider(name, FIXTURES)
    except ProviderUnavailable as exc:
        pytest.skip(f"provider '{name}' unavailable: {exc}")


@pytest.fixture(scope="session")
def graders(provider):
    return {"provider": ProviderGrader(provider)}


@pytest.fixture(scope="session")
def all_cases():
    return load_cases(CASES_DIR)
