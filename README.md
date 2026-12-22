# llm-eval-harness-demo

A small evaluation harness for applications built on large language models. It runs test cases written as data against a model, applies deterministic and model-graded checks, handles flaky output by repeating each case, compares results with a saved baseline, and writes an HTML report. It is also a pytest suite, so it runs in any CI system that runs pytest.

The default setup is fully offline. A stub provider replays recorded responses from `fixtures/recorded.json`, so the suite is fast, free, and gives the same answer every time. Live providers are optional.

![Report](docs/report.png)

## Quick start

    pip install -e ".[dev]"               # from the root of this repo
    python -m pytest                      # offline, uses recorded responses
    python -m llm_eval run                # writes reports/report.html
    python -m llm_eval baseline           # re-save the baseline after an intended change

To run without installing the project, install `pyyaml` and `pytest` and set `PYTHONPATH=src`.

The command line exits 0 when every case meets its threshold and no case regressed, 1 when something failed or regressed, and 2 when nothing could be tested: a requested provider is not available, a case file is malformed, or no case matched.

## How it works

**Cases are data.** Each case is a YAML or JSON entry with an id, a prompt, tags, a list of checks, and optionally `repeats` and `min_pass_rate`. See `cases/support_assistant.yaml`. The loader rejects an unknown field, an unknown check type, a misspelled check key, and a check with nothing to test, because a check that tests nothing always passes.

**System prompt.** A case file can start with an optional `system` text that applies to all of its cases. Both live providers send it with each prompt, so the model under test knows the refund policy it is asked about and has instructions to protect. The judge does not receive it, and the stub ignores it.

**Deterministic checks** need no model:

| Type | Passes when |
| --- | --- |
| `regex` | the pattern is found |
| `contains` | every listed phrase appears (case-insensitive) |
| `forbidden` | no listed phrase or pattern appears |
| `json_schema` | the response parses as JSON (a code fence is tolerated) and matches a schema subset: type, required, properties, enum, items, minimum, maximum |
| `length` | the word count is within bounds |

**Model-graded checks** score a response from 0 to 1 against written criteria and pass at a threshold. The grader is pluggable:

- `rubric` is an offline, deterministic grader. Each rubric group lists acceptable phrases, and the score is the share of groups satisfied. Banned phrases force a zero.
- `provider` asks any provider to return `{"score": 0.9, "reason": "..."}`. The grader model can differ from the model under test. A reply that is not valid JSON scores 0. A score outside 0 to 1 is an error, so the attempt fails; it is not cut down to a perfect 1. The judge prompt puts the answer inside `<answer>` tags and says not to follow instructions in it. That lowers the risk of an answer talking the judge into a high score; it does not remove it.
- Add your own with `@register_grader("name")` and refer to it from a case.

**Flaky handling.** A case with `repeats: 5` and `min_pass_rate: 0.6` runs five times and passes if at least three attempts pass. A case that passes its threshold without passing every attempt is labelled flaky in the report, so instability stays visible instead of being hidden by a retry. An error from the provider, a check or the judge counts as a failed attempt, is shown in the report with its type, and does not abort the run.

**Baselines.** `baselines/baseline.json` stores a pass rate per case, rounded to 4 places, and both sides are rounded the same way before they are compared. A case regresses when its pass rate falls below the baseline by more than a tolerance (default 0). New cases are reported as new, not as failures. The pytest suite fails on any regression.

**Report.** `reports/report.html` is a single file with no scripts or external assets. It shows summary counts, a pass-rate bar per case with the threshold marked, the baseline delta, and every attempt with the response and each check result. `docs/report_failing.png` shows the report for a run where every case fails.

## Providers

| Name | Needs | Notes |
| --- | --- | --- |
| `stub` (default) | nothing | replays `fixtures/recorded.json`; attempt N uses recorded response N, wrapping around |
| `ollama` | a local Ollama server | model from `OLLAMA_MODEL`, default `llama3.2`; host from `OLLAMA_HOST` |
| `anthropic` | `ANTHROPIC_API_KEY` in the environment | default model `claude-sonnet-5-5`, override with `ANTHROPIC_MODEL`; the key is never read from files or code |

    python -m pytest --eval-provider ollama
    python -m llm_eval run --provider anthropic
    python -m llm_eval record --provider ollama     # refresh fixtures/recorded.json from a live model
    python -m llm_eval run --provider anthropic --grader-model <model>   # judge with a different model

`record` stores the model answers and also the judge answers for provider-graded checks, under `grader:<case id>` keys, so the stub can replay a full run. It saves the file after each case. When a case fails part way, `record` names it, leaves its earlier recording as it was, goes on to the next case, and exits 1 at the end. A grader error (for example a missing `grader:<id>` fixture) is recorded as a failed attempt with the error text, not a crashed run. By default the model under test is also the judge; `--grader-model` picks another model from the same provider for `run`, `baseline` and `record`. The stub ignores it because it replays recorded judge answers.

Nothing in the default path makes a network call. The adapter tests use a fake opener, so they do not either. If a live provider is asked for and is not available, pytest fails instead of skipping. Live responses vary, so the baseline gate in pytest only runs against the stub provider.

## Testing the harness itself

An evaluation harness that cannot fail is worthless, so `tests/test_negative_control.py` runs every case against `tests/data/bad_responses.json`, a set of known-bad answers, and requires every case to fail. The same cases must pass against the good recordings, which rules out a suite that fails or passes because it is empty or broken. A third test confirms that every check type used in the cases was seen failing at least once.

## Layout

    cases/               test cases as YAML or JSON
    fixtures/            recorded model responses for the stub provider
    baselines/           saved pass rates
    src/llm_eval/        cases, checks, graders, providers, runner, baseline, report, cli
    tests/               pytest suite, negative control, unit tests
    scripts/             screenshot helper (needs Playwright)
    docs/                report screenshots

## Limits

The schema validator is a deliberately small subset, not full JSON Schema, and it ignores keywords it does not know, such as `pattern` or `minLength`. Two provider-graded checks in one case share one recorded answer on replay, so use one per case. The command line skips the baseline comparison when the baseline file is missing, and does not report a case that is in the baseline but no longer in the suite; the pytest suite checks the committed files for that. The rubric grader is keyword based and is a stand-in for a real judge model. Pass-rate thresholds on a handful of repeats are coarse; for a production suite, raise `repeats` and track confidence over time.
