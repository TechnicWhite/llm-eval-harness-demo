"""Self-contained HTML report. No scripts, no external assets."""
from __future__ import annotations

import datetime as dt
from html import escape
from pathlib import Path

from .baseline import Delta
from .runner import CaseResult

CSS = """
:root{--bg:#f6f7f9;--card:#fff;--ink:#1c2430;--mute:#5b6676;--line:#dfe3e8;
--pass:#1a7f4b;--passbg:#e3f4ea;--flaky:#8a5a00;--flakybg:#fbf0d4;--fail:#b3261e;--failbg:#fbe4e2;--accent:#2f4b7c}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 -apple-system,"Segoe UI",Roboto,sans-serif}
main{max-width:1280px;margin:0 auto;padding:32px 24px 64px}
h1{margin:0 0 4px;font-size:26px}
.sub{color:var(--mute);margin:0 0 24px}
.tiles{display:grid;grid-template-columns:repeat(5,1fr);gap:12px;margin-bottom:28px}
.tile{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:14px 16px}
.tile b{display:block;font-size:30px;line-height:1.1}
.tile span{color:var(--mute);font-size:13px}
.tile.pass b{color:var(--pass)}.tile.flaky b{color:var(--flaky)}.tile.fail b{color:var(--fail)}
td .sub{margin:0;font-size:13px}
td:nth-child(n+3){white-space:nowrap}
table{width:100%;border-collapse:collapse;background:var(--card);border:1px solid var(--line);border-radius:8px;overflow:hidden}
th,td{text-align:left;padding:10px 14px;border-bottom:1px solid var(--line);vertical-align:middle}
th{background:#eef1f5;font-size:12px;letter-spacing:.04em;text-transform:uppercase;color:var(--mute)}
tr:last-child td{border-bottom:0}
.badge{display:inline-block;padding:2px 10px;border-radius:999px;font-size:12px;font-weight:600}
.badge.pass{background:var(--passbg);color:var(--pass)}
.badge.flaky{background:var(--flakybg);color:var(--flaky)}
.badge.fail{background:var(--failbg);color:var(--fail)}
.bar{position:relative;width:140px;height:10px;background:#e6e9ee;border-radius:5px}
.bar i{display:block;height:100%;border-radius:5px;background:var(--pass)}
.bar.flaky i{background:#c28a00}.bar.fail i{background:var(--fail)}
.bar u{position:absolute;top:-3px;width:2px;height:16px;background:var(--ink)}
.rate{font-variant-numeric:tabular-nums;color:var(--mute);margin-left:8px;font-size:13px}
.delta{font-size:13px}.delta.regression{color:var(--fail);font-weight:600}.delta.improvement{color:var(--pass)}
.delta.unchanged,.delta.new{color:var(--mute)}
code{font:13px Consolas,monospace}
details{margin:2px 0}
summary{cursor:pointer;color:var(--accent);font-size:13px}
.attempt{border-left:3px solid var(--line);margin:8px 0 8px 4px;padding:2px 12px}
.attempt.bad{border-color:var(--fail)}
.attempt pre{white-space:pre-wrap;background:#f1f3f6;border-radius:6px;padding:8px 10px;margin:4px 0;font:13px Consolas,monospace}
.attempt li{font-size:13px}
.legend{color:var(--mute);font-size:13px;margin-top:14px}
@media(max-width:900px){.tiles{grid-template-columns:repeat(2,1fr)}}
"""


def _bar(result: CaseResult) -> str:
    pct = result.pass_rate * 100
    mark = result.case.min_pass_rate * 100
    return (
        f'<div class="bar {result.status}" title="pass rate {pct:.0f}%, threshold {mark:.0f}%">'
        f'<i style="width:{pct:.0f}%"></i><u style="left:calc({mark:.0f}% - 1px)"></u></div>'
    )


def _attempts(result: CaseResult) -> str:
    parts = []
    for a in result.attempts:
        items = "".join(
            f'<li>{"pass" if c.passed else "FAIL"} <code>{escape(c.type)}</code>: {escape(c.detail)}</li>'
            for c in a.checks
        )
        err = f"<li>FAIL provider error: {escape(a.error)}</li>" if a.error else ""
        parts.append(
            f'<div class="attempt {"" if a.passed else "bad"}"><b>Attempt {a.attempt + 1}: '
            f'{"pass" if a.passed else "fail"}</b><pre>{escape(a.response) or "(no response)"}</pre>'
            f"<ul>{items}{err}</ul></div>"
        )
    return f"<details><summary>{len(result.attempts)} attempt(s)</summary>{''.join(parts)}</details>"


def render_report(
    results: list[CaseResult],
    deltas: list[Delta] | None = None,
    provider: str = "stub",
    title: str = "LLM evaluation report",
) -> str:
    by_delta = {d.case_id: d for d in deltas or []}
    counts = {s: sum(r.status == s for r in results) for s in ("pass", "flaky", "fail")}
    regressions = sum(d.is_regression for d in by_delta.values())
    stamp = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    rows = []
    for r in results:
        d = by_delta.get(r.case.id)
        if d is None:
            delta = '<span class="delta unchanged">no baseline</span>'
        elif d.baseline is None:
            delta = '<span class="delta new">new case</span>'
        else:
            delta = f'<span class="delta {d.kind}">{d.kind}: {d.baseline:.0%} to {d.current:.0%}</span>'
        tags = ", ".join(escape(t) for t in r.case.tags)
        rows.append(
            f"<tr><td><code>{escape(r.case.id)}</code><br><span class=\"sub\">{escape(r.case.description)}</span></td>"
            f"<td>{tags}</td>"
            f'<td><span class="badge {r.status}">{r.status.upper()}</span></td>'
            f'<td><div style="display:flex;align-items:center">{_bar(r)}<span class="rate">'
            f"{r.pass_rate:.0%} of {len(r.attempts)} runs (need {r.case.min_pass_rate:.0%})</span></div></td>"
            f"<td>{delta}</td><td>{_attempts(r)}</td></tr>"
        )
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{escape(title)}</title><style>{CSS}</style></head><body><main>
<h1>{escape(title)}</h1>
<p class="sub">Provider: {escape(provider)} &middot; generated {stamp} &middot; {len(results)} cases</p>
<section class="tiles">
<div class="tile"><b>{len(results)}</b><span>cases</span></div>
<div class="tile pass"><b>{counts['pass']}</b><span>passed every attempt</span></div>
<div class="tile flaky"><b>{counts['flaky']}</b><span>flaky but above threshold</span></div>
<div class="tile {'fail' if counts['fail'] else ''}"><b>{counts['fail']}</b><span>failed</span></div>
<div class="tile {'fail' if regressions else 'pass'}"><b>{regressions}</b><span>regressions vs baseline</span></div>
</section>
<table><thead><tr><th>Case</th><th>Tags</th><th>Status</th><th>Pass rate</th><th>Baseline</th><th>Detail</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table>
<p class="legend">The dark tick on each bar marks the minimum pass rate for that case. A flaky case passed its threshold but not every attempt.</p>
</main></body></html>
"""


def write_report(path: Path, *args, **kwargs) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_report(*args, **kwargs), encoding="utf-8")
    return path
