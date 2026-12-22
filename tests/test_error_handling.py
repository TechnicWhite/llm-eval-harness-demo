"""Grader failures, `record` fixtures, and the judge-model option. Each test has a negative control."""
import json

import pytest
from conftest import ROOT

from llm_eval import cli
from llm_eval.cases import Case
from llm_eval.cli import main, record_fixtures
from llm_eval.graders import ProviderGrader
from llm_eval.providers import StubProvider
from llm_eval.report import render_report
from llm_eval.runner import run_case

JUDGED = [{"type": "model_graded", "grader": "provider", "criteria": "polite", "threshold": 0.5}]
PLAIN = [{"type": "contains", "value": "ok"}]
VERDICT = '{"score": 0.9, "reason": "fine"}'


class FakeLive:
    """Stands in for a live model: answers 'ok' to cases and a JSON verdict to judge prompts."""

    def __init__(self, name="fake", model=None):
        self.name = name
        self.model = model
        self.calls = []
        self.systems = {}

    def generate(self, prompt, *, key, attempt=0, system=""):
        self.calls.append(key)
        self.systems[key] = system
        return VERDICT if key.startswith("grader:") else "ok"


def judged_case(**kw):
    return Case(**{**dict(id="j", prompt="p", checks=JUDGED, repeats=2, min_pass_rate=1.0), **kw})


def test_missing_grader_fixture_is_a_failed_attempt_not_a_crash():
    provider = StubProvider({"j": ["ok"]})  # no "grader:j" entry
    result = run_case(judged_case(), provider, {"provider": ProviderGrader(provider)})
    assert not result.passed and result.pass_rate == 0.0
    assert all("MissingFixture" in a.error and a.response == "ok" for a in result.attempts)
    assert "MissingFixture" in result.failure_summary()
    html = render_report([result])
    assert "FAIL error: MissingFixture" in html and "provider error" not in html  # the judge failed, not the provider


def test_missing_grader_fixture_control_with_fixture_present_passes():
    provider = StubProvider({"j": ["ok"], "grader:j": [VERDICT]})
    result = run_case(judged_case(), provider, {"provider": ProviderGrader(provider)})
    assert result.passed and all(not a.error for a in result.attempts)


def test_system_prompt_goes_to_the_model_under_test_but_not_to_the_judge():
    live = FakeLive()
    run_case(judged_case(repeats=1, system="Returns: 30 days."), live, {"provider": ProviderGrader(live)})
    assert live.systems == {"j": "Returns: 30 days.", "grader:j": ""}


def test_record_fixtures_include_grader_entries():
    cases = [judged_case(), Case(id="p", prompt="q", checks=PLAIN, repeats=2)]
    recorded = record_fixtures(cases, FakeLive(), FakeLive())
    assert recorded["j"] == ["ok", "ok"]
    assert recorded["grader:j"] == [VERDICT, VERDICT]
    assert "grader:p" not in recorded  # control: a case with no judged check records no judge entry


def test_recorded_fixtures_replay_without_error():
    cases = [judged_case()]
    stub = StubProvider(record_fixtures(cases, FakeLive(), FakeLive()))
    result = run_case(cases[0], stub, {"provider": ProviderGrader(stub)})
    assert result.passed and not any(a.error for a in result.attempts)
    answers_only = StubProvider({"j": ["ok"]})  # control: the old record output reproduces the failure
    old = run_case(cases[0], answers_only, {"provider": ProviderGrader(answers_only)})
    assert not old.passed and "MissingFixture" in old.attempts[0].error


@pytest.fixture
def one_judged_case_dir(tmp_path):
    d = tmp_path / "cases"
    d.mkdir()
    (d / "c.json").write_text(
        json.dumps([{"id": "j", "prompt": "p", "checks": JUDGED, "repeats": 1}]), encoding="utf-8"
    )
    return d


def test_cli_record_writes_grader_entries(monkeypatch, tmp_path, one_judged_case_dir):
    monkeypatch.setattr(cli, "make_provider", lambda name, fixtures=None, model=None: FakeLive(name, model))
    out = tmp_path / "fx.json"
    code = main(["record", "--provider", "ollama", "--cases", str(one_judged_case_dir), "--fixtures", str(out)])
    assert code == 0
    assert set(json.loads(out.read_text(encoding="utf-8"))) == {"j", "grader:j"}


def test_cli_record_keeps_finished_cases_when_one_fails(monkeypatch, tmp_path, capsys):
    class Breaks(FakeLive):
        def generate(self, prompt, *, key, attempt=0, system=""):
            if key == "bad" and attempt == 1:
                raise TimeoutError("no reply")
            return super().generate(prompt, key=key, attempt=attempt, system=system)

    monkeypatch.setattr(cli, "make_provider", lambda name, fixtures=None, model=None: Breaks(name, model))
    cases = tmp_path / "c.json"
    cases.write_text(json.dumps([{"id": i, "prompt": "p", "checks": PLAIN, "repeats": 2} for i in ("a", "bad", "z")]), encoding="utf-8")
    out = tmp_path / "fx.json"
    out.write_text('{"bad": ["earlier", "earlier"]}', encoding="utf-8")
    assert main(["record", "--provider", "ollama", "--cases", str(cases), "--fixtures", str(out)]) == 1
    # The half-recorded case keeps its earlier recording; the cases before and after it are saved.
    assert json.loads(out.read_text(encoding="utf-8")) == {"bad": ["earlier", "earlier"], "a": ["ok", "ok"], "z": ["ok", "ok"]}
    assert "bad: TimeoutError" in capsys.readouterr().err


@pytest.mark.parametrize("name, expected",[("anthropic", 1), ("typo", 1), ("stub", 0)])  # stub is the control
def test_pytest_fails_when_the_named_provider_is_unavailable(monkeypatch, name, expected):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    suite = str(ROOT / "tests" / "test_eval_suite.py")
    assert pytest.main([suite, "-q", "-k", "refund_window", "--eval-provider", name, "-p", "no:cacheprovider"]) == expected


def _spy(monkeypatch):
    built = []

    def fake(name, fixtures=None, model=None):
        provider = FakeLive(name, model)
        built.append(provider)
        return provider

    monkeypatch.setattr(cli, "make_provider", fake)
    return built


def test_grader_model_builds_a_separate_judge(monkeypatch, tmp_path, one_judged_case_dir):
    built = _spy(monkeypatch)
    args = ["run", "--provider", "ollama", "--cases", str(one_judged_case_dir), "--report", str(tmp_path / "r.html")]
    assert main(args + ["--grader-model", "big-judge", "--baseline", str(tmp_path / "none.json")]) == 0
    assert [p.model for p in built] == [None, "big-judge"]
    main_model, judge = built
    assert main_model.calls == ["j"] and judge.calls == ["grader:j"]


def test_default_judge_is_the_model_under_test(monkeypatch, tmp_path, one_judged_case_dir):
    built = _spy(monkeypatch)
    args = ["run", "--provider", "ollama", "--cases", str(one_judged_case_dir), "--report", str(tmp_path / "r.html")]
    assert main(args + ["--baseline", str(tmp_path / "none.json")]) == 0
    assert len(built) == 1 and built[0].calls == ["j", "grader:j"]  # control: one provider does both jobs
