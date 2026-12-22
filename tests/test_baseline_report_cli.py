import json

import pytest
from conftest import BASELINE, CASES_DIR, FIXTURES

from llm_eval.baseline import compare, load_baseline, save_baseline
from llm_eval.cases import Case
from llm_eval.cli import main
from llm_eval.graders import ProviderGrader
from llm_eval.providers import StubProvider
from llm_eval.report import render_report
from llm_eval.runner import run_case, run_suite


def test_baseline_roundtrip_and_regression_detection(all_cases, tmp_path):
    good = StubProvider.from_file(FIXTURES)
    results = run_suite(all_cases, good, {"provider": ProviderGrader(good)})
    path = tmp_path / "b.json"
    save_baseline(results, path)
    assert load_baseline(path) == {r.case.id: round(r.pass_rate, 4) for r in results}

    worse = StubProvider({**good.fixtures, "refund_window": ["whenever"]})
    regressed = compare(run_suite(all_cases, worse, {"provider": ProviderGrader(worse)}), load_baseline(path))
    assert [d.case_id for d in regressed if d.is_regression] == ["refund_window"]


def test_tolerance_absorbs_small_drop(all_cases):
    results = run_suite([c for c in all_cases if c.id == "math_word_problem"], StubProvider.from_file(FIXTURES), {})
    assert not compare(results, {"math_word_problem": 0.9}, tolerance=0.2)[0].is_regression
    assert compare(results, {"math_word_problem": 0.9}, tolerance=0.0)[0].is_regression


def test_same_result_as_a_rounded_baseline_is_unchanged(tmp_path):
    case = Case(id="c", prompt="p", checks=[{"type": "contains", "value": "ok"}], repeats=3, min_pass_rate=0.6)
    results = [run_case(case, StubProvider({"c": ["ok", "ok", "bad"]}))]  # 2 of 3 is saved as 0.6667
    save_baseline(results, tmp_path / "b.json")
    assert compare(results, load_baseline(tmp_path / "b.json"))[0].kind == "unchanged"


def test_drop_equal_to_the_tolerance_is_not_a_regression():
    case = Case(id="c", prompt="p", checks=[{"type": "contains", "value": "ok"}], repeats=5, min_pass_rate=0.6)
    results = [run_case(case, StubProvider({"c": ["ok", "ok", "ok", "bad", "bad"]}))]  # 0.8 - 0.2 is 0.6000000000000001
    assert compare(results, {"c": 0.8}, tolerance=0.2)[0].kind == "unchanged"
    assert compare(results, {"c": 0.8}, tolerance=0.1)[0].kind == "regression"  # control


def test_new_case_is_not_a_regression(all_cases):
    results = run_suite(all_cases[:1], StubProvider.from_file(FIXTURES), {})
    assert compare(results, {})[0].kind == "new"


def test_committed_baseline_covers_every_case(all_cases):
    assert set(load_baseline(BASELINE)) == {c.id for c in all_cases}


def test_report_contains_cases_escapes_html_and_is_self_contained(all_cases):
    provider = StubProvider({"c": ["<script>alert(1)</script>"]})
    result = run_case(Case(id="c", prompt="p", checks=[{"type": "contains", "value": "zzz"}]), provider)
    html = render_report([result], compare([result], {"c": 1.0}))
    assert "<script>alert" not in html and "&lt;script&gt;" in html
    assert "FAIL" in html and "regression" in html
    assert "http://" not in html.replace("<!doctype", "") and "<script" not in html


def test_cli_run_exit_codes_and_report(tmp_path):
    report = tmp_path / "r.html"
    assert main(["run", "--report", str(report)]) == 0
    assert report.exists() and "LLM evaluation report" in report.read_text(encoding="utf-8")

    bad = tmp_path / "bad.json"
    fixtures = json.loads(FIXTURES.read_text(encoding="utf-8"))
    fixtures["refund_window"] = ["never"]
    bad.write_text(json.dumps(fixtures), encoding="utf-8")
    assert main(["run", "--fixtures", str(bad), "--report", str(report)]) == 1


@pytest.mark.parametrize("command", ["run", "baseline"])
def test_cli_with_no_matching_case_exits_2_and_writes_nothing(command, tmp_path):
    out = tmp_path / "base.json"
    assert main([command, "--tag", "typo", "--baseline", str(out), "--report", str(tmp_path / "r.html")]) == 2
    assert not list(tmp_path.iterdir())


def test_cli_broken_case_file_exits_2(tmp_path, capsys):
    path = tmp_path / "c.json"
    path.write_text('[{"id": "a", "prompt": "p", "checks": [{"type": "length", "max_word": 1}]}]', encoding="utf-8")
    assert main(["run", "--cases", str(path), "--report", str(tmp_path / "r.html")]) == 2
    assert "max_word" in capsys.readouterr().err


def test_cli_baseline_command(tmp_path):
    out = tmp_path / "base.json"
    assert main(["baseline", "--baseline", str(out)]) == 0
    assert out.exists() and json.loads(out.read_text(encoding="utf-8")) == load_baseline(BASELINE)


def test_cli_unavailable_provider_exits_2(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert main(["run", "--provider", "anthropic"]) == 2
