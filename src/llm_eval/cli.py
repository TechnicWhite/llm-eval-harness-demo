"""Command line entry: python -m llm_eval run|baseline|record."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .baseline import compare, load_baseline, save_baseline
from .cases import Case, CaseError, load_cases
from .checks import run_check
from .graders import GradeContext, Grader, ProviderGrader
from .providers import Provider, ProviderUnavailable, RecordingProvider, make_provider
from .report import write_report
from .runner import run_suite

ROOT = Path(__file__).resolve().parents[2]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="llm_eval", description="Run an LLM evaluation suite.")
    p.add_argument("command", choices=["run", "baseline", "record"])
    p.add_argument("--cases", type=Path, default=ROOT / "cases")
    p.add_argument("--provider", default="stub", choices=["stub", "ollama", "anthropic"])
    p.add_argument("--fixtures", type=Path, default=ROOT / "fixtures" / "recorded.json")
    p.add_argument("--baseline", type=Path, default=ROOT / "baselines" / "baseline.json")
    p.add_argument("--report", type=Path, default=ROOT / "reports" / "report.html")
    p.add_argument("--grader-model", default=None, help="model name for provider-graded checks (default: the model under test)")
    p.add_argument("--tag", action="append", default=[])
    p.add_argument("--tolerance", type=float, default=0.0)
    return p


def record_fixtures(cases: list[Case], live: Provider, judge: Provider) -> dict[str, list[str]]:
    """Call live models for every case and return fixtures, including the `grader:<id>` judge answers.

    Checks run for real so that any provider-graded check calls the judge and its answer is captured.
    """
    answers = RecordingProvider(live)
    judging = RecordingProvider(judge)
    graders: dict[str, Grader] = {"provider": ProviderGrader(judging)}
    for case in cases:
        for i in range(case.repeats):
            response = answers.generate(case.prompt, key=case.id, attempt=i, system=case.system)
            ctx = GradeContext(case.id, case.prompt, response, i)
            for spec in case.checks:
                run_check(spec, ctx, graders)
    return {**answers.recorded, **judging.recorded}


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        cases = load_cases(args.cases, args.tag)
    except CaseError as exc:
        print(f"case file error: {exc}", file=sys.stderr)
        return 2
    if not cases:  # an empty run would otherwise print "0/0 cases passed" and exit 0
        print(f"no cases to run in {args.cases} (tags: {args.tag or 'any'})", file=sys.stderr)
        return 2

    if args.command == "record":
        if args.provider == "stub":
            print("record needs a live provider (ollama or anthropic)", file=sys.stderr)
            return 2
        try:
            live = make_provider(args.provider)
            judge = make_provider(args.provider, model=args.grader_model) if args.grader_model else live
        except ProviderUnavailable as exc:
            print(f"provider unavailable: {exc}", file=sys.stderr)
            return 2
        recorded = json.loads(args.fixtures.read_text(encoding="utf-8")) if args.fixtures.exists() else {}
        failures = 0
        for case in cases:  # save after each case, so an error costs that case and not the answers before it
            try:
                recorded.update(record_fixtures([case], live, judge))
            except Exception as exc:
                failures += 1
                print(f"not recorded: {case.id}: {type(exc).__name__}: {exc}", file=sys.stderr)
                continue
            args.fixtures.write_text(json.dumps(recorded, indent=2) + "\n", encoding="utf-8")
        print(f"recorded {len(cases) - failures} of {len(cases)} cases to {args.fixtures}")
        return 1 if failures else 0

    try:
        provider = make_provider(args.provider, args.fixtures)
        # The judge defaults to the model under test; --grader-model picks a different live model.
        # The stub replays recorded judge answers, so it ignores the option.
        judge = make_provider(args.provider, args.fixtures, model=args.grader_model) if args.grader_model else provider
    except ProviderUnavailable as exc:
        print(f"provider unavailable: {exc}", file=sys.stderr)
        return 2
    graders: dict[str, Grader] = {"provider": ProviderGrader(judge)}
    results = run_suite(cases, provider, graders)

    if args.command == "baseline":
        save_baseline(results, args.baseline)
        print(f"baseline written to {args.baseline}")
        return 0

    deltas = compare(results, load_baseline(args.baseline), args.tolerance) if args.baseline.exists() else None
    write_report(args.report, results, deltas, provider=provider.name)
    failed = [r for r in results if not r.passed]
    regressed = [d for d in deltas or [] if d.is_regression]
    for r in failed:
        print(r.failure_summary())
    for d in regressed:
        print(f"regression: {d.case_id} {d.baseline:.2f} -> {d.current:.2f}")
    print(f"{len(results) - len(failed)}/{len(results)} cases passed; report at {args.report}")
    return 1 if failed or regressed else 0


if __name__ == "__main__":
    raise SystemExit(main())
