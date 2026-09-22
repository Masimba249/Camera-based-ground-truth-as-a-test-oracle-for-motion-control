"""A single-file HTML release report.

Self-contained on purpose: images are inlined as base64 so the report is one
file that can be attached to a release ticket, emailed, or archived without
dragging a directory of PNGs behind it. No JavaScript, no CDN, no network - it
has to still render in five years.

The report answers, in order: what was decided, on what evidence, from how many
runs, and can the oracle that produced the evidence be trusted. That last
section is not decoration. A measurement system that has not been validated
turns every number above it into an opinion.
"""

from __future__ import annotations

import base64
import html
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

_CSS = """
:root {
  --ink: #1b1f23; --muted: #626a72; --line: #d8dde2; --bg: #ffffff;
  --pass: #1a7f4b; --fail: #b3261e; --warn: #9a6700; --accent: #1f6fb4;
  --panel: #f6f8fa;
}
* { box-sizing: border-box; }
body {
  margin: 0; padding: 0 20px 64px; background: var(--bg); color: var(--ink);
  font: 15px/1.6 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto,
        Helvetica, Arial, sans-serif;
}
.wrap { max-width: 1060px; margin: 0 auto; }
header { border-bottom: 2px solid var(--ink); padding: 28px 0 18px; margin-bottom: 24px; }
h1 { font-size: 26px; margin: 0 0 6px; letter-spacing: -0.01em; }
h2 { font-size: 19px; margin: 36px 0 12px; padding-bottom: 6px;
     border-bottom: 1px solid var(--line); }
h3 { font-size: 16px; margin: 24px 0 8px; }
.sub { color: var(--muted); font-size: 13px; }
.verdict { display: inline-block; padding: 6px 16px; border-radius: 4px; color: #fff;
           font-weight: 700; letter-spacing: 0.06em; font-size: 15px; }
.verdict.accept { background: var(--pass); }
.verdict.reject { background: var(--fail); }
.verdict.inconclusive { background: var(--warn); }
table { border-collapse: collapse; width: 100%; margin: 12px 0; font-size: 13.5px; }
th, td { text-align: left; padding: 7px 10px; border-bottom: 1px solid var(--line); }
th { background: var(--panel); font-weight: 600; }
td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; }
tr.pass td:first-child { border-left: 4px solid var(--pass); }
tr.fail td:first-child { border-left: 4px solid var(--fail); }
tr.inconclusive td:first-child {
  border-left: 4px solid var(--warn);
}
.tag { font-size: 11px; font-weight: 700; letter-spacing: 0.05em; padding: 2px 7px;
       border-radius: 3px; color: #fff; }
.tag.pass { background: var(--pass); } .tag.fail { background: var(--fail); }
.tag.inconclusive { background: var(--warn); }
figure { margin: 18px 0; }
figure img { max-width: 100%; border: 1px solid var(--line); border-radius: 4px; }
figcaption { color: var(--muted); font-size: 12.5px; margin-top: 6px; }
.panel { background: var(--panel); border: 1px solid var(--line); border-radius: 5px;
         padding: 14px 18px; margin: 14px 0; }
.kv { display: grid; grid-template-columns: max-content 1fr; gap: 3px 18px;
      font-size: 13.5px; }
.kv dt { color: var(--muted); } .kv dd { margin: 0; font-variant-numeric: tabular-nums; }
code, pre { font-family: "SF Mono", Consolas, "Liberation Mono", monospace;
           font-size: 12.5px; }
pre { background: var(--panel); border: 1px solid var(--line); border-radius: 4px;
      padding: 12px 14px; overflow-x: auto; }
footer { margin-top: 48px; padding-top: 14px; border-top: 1px solid var(--line);
         color: var(--muted); font-size: 12.5px; }
.note { color: var(--muted); font-size: 13px; font-style: italic; }
"""


def _esc(text) -> str:
    return html.escape(str(text), quote=True)


def _img(path, caption: str = "", alt: str = "") -> str:
    """Inline an image as base64 so the report stays a single file."""
    p = Path(path)
    if not p.exists():
        return f'<p class="note">missing figure: {_esc(p.name)}</p>'
    data = base64.b64encode(p.read_bytes()).decode("ascii")
    cap = f"<figcaption>{_esc(caption)}</figcaption>" if caption else ""
    return (f'<figure><img alt="{_esc(alt or caption or p.stem)}" '
            f'src="data:image/png;base64,{data}">{cap}</figure>')


def _num(value, digits: int = 4, unit: str = "") -> str:
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return '<span class="note">n/a</span>'
    u = f" {_esc(unit)}" if unit else ""
    return f"{value:.{digits}g}{u}"


def _verdict_table(verdict) -> str:
    rows = []
    for m in verdict.metrics:
        cls = {"accept": "pass", "reject": "fail", "inconclusive": "inconclusive"}[m.decision]
        tag = {"accept": "PASS", "reject": "FAIL", "inconclusive": "UNRESOLVED"}[m.decision]
        unit = m.limit.unit
        bound = (_num(m.upper_bound.high, 4, unit)
                 if m.upper_bound is not None else '<span class="note">n/a</span>')
        tol = (_num(m.tolerance.high, 4, unit)
               if m.tolerance is not None else '<span class="note">n/a</span>')
        spare = f"{m.n_runs}" + (f" / {m.n_available}" if m.n_available > m.n_runs else "")
        rows.append(
            f'<tr class="{cls}">'
            f'<td><span class="tag {cls}">{tag}</span> <code>{_esc(m.metric)}</code><br>'
            f'<span class="sub">{_esc(m.limit.description)}</span></td>'
            f'<td class="num">{spare}</td>'
            f'<td class="num">{_num(m.mean, 4, unit)}</td>'
            f'<td class="num">{_num(m.sd, 3)}</td>'
            f'<td class="num">{bound}</td>'
            f'<td class="num">{tol}</td>'
            f'<td class="num">{_num(m.limit.limit, 4, unit)}</td>'
            f'<td class="num">{_num(m.margin, 3)}</td>'
            f'</tr>')
    return (
        '<table><thead><tr>'
        '<th>metric</th><th class="num">runs</th><th class="num">mean</th>'
        '<th class="num">sd</th><th class="num">95% upper</th>'
        '<th class="num">95/95 bound</th><th class="num">limit</th>'
        '<th class="num">margin</th>'
        '</tr></thead><tbody>' + "".join(rows) + '</tbody></table>'
    )


def build_report(path, verdict, *, title: str = "Motion control acceptance report",
                 config=None, figures: Optional[Sequence[Tuple[str, str]]] = None,
                 sections: Optional[Sequence[Tuple[str, str]]] = None,
                 oracle_summary: Optional[Dict[str, object]] = None,
                 run_table: Optional[Sequence[Dict[str, object]]] = None,
                 session_info: Optional[Dict[str, object]] = None) -> Path:
    """Assemble the HTML report.

    ``figures`` is a sequence of ``(image_path, caption)``; ``sections`` a
    sequence of ``(heading, html_body)`` inserted before the appendix.
    """
    from .. import __version__

    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    decision = verdict.decision
    parts: List[str] = [
        "<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">",
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        f"<title>{_esc(title)} - {_esc(verdict.build_id)}</title>",
        f"<style>{_CSS}</style></head><body><div class=\"wrap\">",
        "<header>",
        f"<h1>{_esc(title)}</h1>",
        f'<p class="sub">build <strong>{_esc(verdict.build_id)}</strong> &middot; '
        f"generated {now} &middot; motion_oracle {__version__}</p>",
        f'<p><span class="verdict {decision}">{decision.upper()}</span></p>',
        "</header>",
    ]

    # ------------------------------------------------------------ summary
    parts.append("<h2>1. Decision</h2>")
    parts.append('<div class="panel"><dl class="kv">')
    parts.append(f"<dt>Verdict</dt><dd><strong>{decision.upper()}</strong></dd>")
    parts.append(f"<dt>Total runs executed</dt><dd>{verdict.total_runs}</dd>")
    parts.append(f"<dt>Error rates</dt><dd>alpha = {verdict.alpha:g} "
                 f"(false reject), beta = {verdict.beta:g} (missed regression)</dd>")
    if verdict.runs_by_maneuver:
        detail = ", ".join(f"{k}: {v}" for k, v in verdict.runs_by_maneuver.items())
        parts.append(f"<dt>Runs per maneuver</dt><dd>{_esc(detail)}</dd>")
    if verdict.failures:
        names = ", ".join(m.metric for m in verdict.failures)
        parts.append(f"<dt>Failing metrics</dt><dd>{_esc(names)}</dd>")
    if verdict.inconclusive:
        names = ", ".join(m.metric for m in verdict.inconclusive)
        parts.append(f"<dt>Unresolved metrics</dt><dd>{_esc(names)}</dd>")
    parts.append("</dl></div>")
    for note in verdict.notes:
        parts.append(f'<p class="note">{_esc(note)}</p>')

    # ------------------------------------------------------------ metrics
    parts.append("<h2>2. Metric verdicts</h2>")
    parts.append(_verdict_table(verdict))
    parts.append(
        '<p class="note">"runs" is the number the sequential test needed, and where a '
        'second figure is shown it is the number that were available - the difference '
        'is what the sequential design saved. The 95/95 bound is the value below which '
        '95 % of runs fall, with 95 % confidence; it answers a per-run requirement, '
        'whereas the upper bound on the mean answers an average-case one.</p>')

    for m in verdict.metrics:
        if m.note:
            parts.append(f'<p class="note"><code>{_esc(m.metric)}</code>: '
                         f'{_esc(m.note)}</p>')

    # ------------------------------------------------------------- oracle
    if oracle_summary:
        parts.append("<h2>3. Oracle validation</h2>")
        parts.append(
            "<p>Every number above is only as good as the measurement that produced "
            "it, so the oracle is characterised in its own right before it is used "
            "to judge anything.</p>")
        parts.append('<div class="panel"><dl class="kv">')
        for key, value in oracle_summary.items():
            label = str(key).replace("_", " ")
            shown = _num(value) if isinstance(value, (int, float)) else _esc(value)
            parts.append(f"<dt>{_esc(label)}</dt><dd>{shown}</dd>")
        parts.append("</dl></div>")

    # ------------------------------------------------------- extra sections
    n = 4 if oracle_summary else 3
    for heading, body in (sections or []):
        parts.append(f"<h2>{n}. {_esc(heading)}</h2>")
        parts.append(body)
        n += 1

    # ------------------------------------------------------------ figures
    if figures:
        parts.append(f"<h2>{n}. Figures</h2>")
        n += 1
        for image, caption in figures:
            parts.append(_img(image, caption))

    # --------------------------------------------------------- run appendix
    if run_table:
        parts.append(f"<h2>{n}. Run log</h2>")
        n += 1
        parts.append(_run_table_html(run_table))

    # -------------------------------------------------------- config dump
    if config is not None:
        parts.append(f"<h2>{n}. Configuration</h2>")
        parts.append('<p class="note">The exact configuration these results were '
                     'produced with. A result without its configuration is not '
                     'reproducible evidence.</p>')
        try:
            import yaml
            dumped = yaml.safe_dump(config.to_dict(), sort_keys=False,
                                    default_flow_style=False)
        except Exception:
            import json
            dumped = json.dumps(config.to_dict(), indent=2, sort_keys=True, default=str)
        parts.append(f"<pre>{_esc(dumped)}</pre>")

    if session_info:
        parts.append('<div class="panel"><dl class="kv">')
        for key, value in session_info.items():
            parts.append(f"<dt>{_esc(str(key).replace('_', ' '))}</dt>"
                         f"<dd>{_esc(value)}</dd>")
        parts.append("</dl></div>")

    parts.append(
        f'<footer>Generated by motion_oracle {__version__} - camera-based ground '
        f'truth as a test oracle for motion control. All measurements come from an '
        f'overhead camera that is independent of the robot under test.</footer>')
    parts.append("</div></body></html>")

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(parts), encoding="utf-8")
    return out


def _run_table_html(rows: Sequence[Dict[str, object]], max_rows: int = 200) -> str:
    if not rows:
        return '<p class="note">no runs recorded</p>'
    preferred = ["run_id", "maneuver", "valid"]
    keys = list(preferred)
    for row in rows:
        for k in row:
            if k not in keys and k not in ("notes", "build_id", "backend", "oracle",
                                           "started_at"):
                keys.append(k)
    head = "".join(f'<th class="num">{_esc(k)}</th>' if k not in preferred
                   else f"<th>{_esc(k)}</th>" for k in keys)
    body = []
    for row in rows[:max_rows]:
        cells = []
        for k in keys:
            v = row.get(k, "")
            if isinstance(v, float):
                cells.append(f'<td class="num">{_num(v, 4)}</td>')
            elif k == "valid":
                ok = bool(v)
                cells.append(f'<td><span class="tag {"pass" if ok else "fail"}">'
                             f'{"OK" if ok else "VOID"}</span></td>')
            else:
                cells.append(f"<td>{_esc(v)}</td>")
        body.append("<tr>" + "".join(cells) + "</tr>")
    more = (f'<p class="note">showing the first {max_rows} of {len(rows)} runs</p>'
            if len(rows) > max_rows else "")
    return f"<table><thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table>{more}"
