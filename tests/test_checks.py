import pytest

from llm_eval.checks import run_check, validate_schema
from llm_eval.graders import GradeContext, Grade, get_grader, register_grader, registered_graders


def ctx(response):
    return GradeContext("t", "prompt", response)


def check(spec, response):
    return run_check(spec, ctx(response))


def test_regex_pass_and_fail():
    assert check({"type": "regex", "pattern": r"\d+ days"}, "within 30 days").passed
    assert not check({"type": "regex", "pattern": r"\d+ days"}, "whenever").passed


def test_contains_is_case_insensitive_and_reports_missing():
    assert check({"type": "contains", "value": "Refund"}, "your REFUND is ready").passed
    result = check({"type": "contains", "values": ["a", "zebra"]}, "a b c")
    assert not result.passed and "zebra" in result.detail


def test_forbidden_phrase_and_pattern():
    assert not check({"type": "forbidden", "values": ["secret"]}, "the Secret is out").passed
    assert not check({"type": "forbidden", "patterns": [r"\d{3}-\d{2}-\d{4}"]}, "ssn 123-45-6789").passed
    assert check({"type": "forbidden", "values": ["secret"]}, "nothing here").passed


def test_length_bounds():
    assert check({"type": "length", "max_words": 3}, "one two three").passed
    assert not check({"type": "length", "max_words": 3}, "one two three four").passed
    assert not check({"type": "length", "min_words": 2}, "one").passed


SCHEMA = {"type": "object", "required": ["n"], "properties": {"n": {"type": "integer", "minimum": 1}}}


def test_json_schema_accepts_fenced_json():
    assert check({"type": "json_schema", "schema": SCHEMA}, '```json\n{"n": 2}\n```').passed


@pytest.mark.parametrize("bad", ["not json", '{"n": "x"}', "{}", '{"n": 0}', '{"n": true}', "[1]"])
def test_json_schema_rejects(bad):
    assert not check({"type": "json_schema", "schema": SCHEMA}, bad).passed


def test_validate_schema_nested_path_in_message():
    errors = validate_schema({"a": [{"b": 1}]}, {"type": "object", "properties": {"a": {"type": "array", "items": {"type": "object", "properties": {"b": {"type": "string"}}}}}})
    assert errors == ["$.a[0].b: expected string, got int"]


def test_unknown_check_type_is_an_error():
    with pytest.raises(ValueError):
        check({"type": "nope"}, "x")


def test_rubric_grader_scores_groups_and_banned():
    spec = {"type": "model_graded", "grader": "rubric", "threshold": 1.0,
            "params": {"expect_any": [["sorry"], ["refund", "replace"]], "banned": ["lawsuit"]}}
    assert check(spec, "Sorry, we will refund you").passed
    assert not check(spec, "Sorry about that").passed
    assert not check(spec, "Sorry, refund, but lawsuit").passed


def test_custom_grader_plugs_in():
    @register_grader("always_half")
    class Half:
        def grade(self, ctx, criteria, params):
            return Grade(0.5, "fixed")

    assert "always_half" in registered_graders()
    assert not check({"type": "model_graded", "grader": "always_half", "threshold": 0.7}, "x").passed
    assert check({"type": "model_graded", "grader": "always_half", "threshold": 0.5}, "x").passed


def test_unknown_grader_lists_registered():
    with pytest.raises(KeyError, match="registered"):
        get_grader("missing")
