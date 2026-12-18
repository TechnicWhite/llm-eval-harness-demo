"""Command line entry: python -m llm_eval run|baseline|record."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .baseline import compare, load_baseline, save_baseline
from .cases import load_cases
from .graders import Grader, ProviderGrader
from .providers import ProviderUnavailable, make_provider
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
    p.add_argument("--tag", action="append", default=[])
    p.add_argument("--tolerance", type=float, default=0.0)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cases = load_cases(args.cases, args.tag)

    if args.command == "record":
        if args.provider == "stub":
            print("record needs a live provider (ollama or anthropic)", file=sys.stderr)
            return 2
        try:
            live = make_provider(args.provider)
        except ProviderUnavailable as exc:
            print(f"provider unavailable: {exc}", file=sys.stderr)
            return 2
        recorded = {c.id: [live.generate(c.prompt, key=c.id, attempt=i) for i in range(c.repeats)] for c in cases}
        args.fixtures.write_text(json.dumps(recorded, indent=2) + "\n", encoding="utf-8")
        print(f"recorded {len(recorded)} cases to {args.fixtures}")
        return 0

    try:
        provider = make_provider(args.provider, args.fixtures)
    except ProviderUnavailable as exc:
        print(f"provider unavailable: {exc}", file=sys.stderr)
        return 2
    graders: dict[str, Grader] = {"provider": ProviderGrader(provider)}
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
