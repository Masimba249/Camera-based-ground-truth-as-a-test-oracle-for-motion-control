"""JUnit XML output, so a release gate can live in CI.

Every CI system on earth reads JUnit XML, so emitting it is the cheapest way to
make this suite a merge gate rather than a thing somebody remembers to run. One
``<testcase>`` per gated metric, with the statistical evidence in the failure
text - a developer looking at a red build should not have to open another tool
to find out by how much and on how many runs.

An inconclusive metric is reported as a *failure*, not a skip. A gate that could
not reach a verdict has not cleared the build, and "skipped" is the one status
that CI dashboards are trained to ignore.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from pathlib import Path
from xml.dom import minidom


def write_junit(verdict, path, suite_name: str = "motion-oracle",
                duration_s: float = 0.0) -> Path:
    """Write an acceptance verdict as a JUnit XML report."""
    failures = sum(1 for m in verdict.metrics if m.decision != "accept")
    suite = ET.Element("testsuite", {
        "name": suite_name,
        "tests": str(len(verdict.metrics)),
        "failures": str(failures),
        "errors": "0",
        "skipped": "0",
        "time": f"{duration_s:.3f}",
    })
    props = ET.SubElement(suite, "properties")
    for key, value in (("build_id", verdict.build_id),
                       ("decision", verdict.decision),
                       ("total_runs", verdict.total_runs),
                       ("alpha", verdict.alpha),
                       ("beta", verdict.beta)):
        ET.SubElement(props, "property", {"name": key, "value": str(value)})
    for maneuver, count in verdict.runs_by_maneuver.items():
        ET.SubElement(props, "property",
                      {"name": f"runs.{maneuver}", "value": str(count)})

    for m in verdict.metrics:
        case = ET.SubElement(suite, "testcase", {
            "classname": f"{suite_name}.{verdict.build_id}",
            "name": m.metric,
            "time": "0.000",
        })
        if m.decision == "accept":
            ET.SubElement(case, "system-out").text = _evidence(m)
            continue
        kind = "regression" if m.decision == "reject" else "inconclusive"
        failure = ET.SubElement(case, "failure", {
            "type": kind,
            "message": _headline(m),
        })
        failure.text = _evidence(m)

    return _write(suite, path)


def _headline(m) -> str:
    unit = f" {m.limit.unit}" if m.limit.unit else ""
    if m.decision == "reject":
        return (f"{m.metric} = {m.mean:.4g}{unit} exceeds the "
                f"{m.limit.limit:.4g}{unit} limit (rejected after {m.n_runs} runs)")
    return (f"{m.metric} inconclusive after {m.n_runs} runs - "
            f"the sequential test reached neither boundary")


def _evidence(m) -> str:
    unit = f" {m.limit.unit}" if m.limit.unit else ""
    lines = [
        f"metric      : {m.metric}  ({m.limit.description or 'no description'})",
        f"decision    : {m.decision}",
        f"runs used   : {m.n_runs}" + (f" of {m.n_available} available"
                                       if m.n_available > m.n_runs else ""),
        f"mean        : {m.mean:.5g}{unit}",
        f"sd          : {m.sd:.5g}{unit}" if math.isfinite(m.sd) else "sd          : n/a",
        f"limit       : {m.limit.limit:.5g}{unit} ({m.limit.direction} bound, "
        f"indifference {m.limit.indifference:.5g}{unit})",
        f"margin      : {m.margin:+.5g}{unit}",
        f"alpha used  : {m.alpha_used:.4f}",
    ]
    if m.upper_bound is not None and math.isfinite(m.upper_bound.high):
        lines.append(f"upper bound : {m.upper_bound.high:.5g}{unit} "
                     f"({100 * m.upper_bound.confidence:.0f}% one-sided)")
    if m.tolerance is not None and math.isfinite(m.tolerance.high):
        lines.append(f"95/95 bound : {m.tolerance.high:.5g}{unit} "
                     f"(95% of runs below this, 95% confidence)")
    if m.sprt is not None:
        lines.append(f"sequential  : {m.sprt.summary()}")
    if m.note:
        lines.append(f"note        : {m.note}")
    return "\n".join(lines)


def _write(element: ET.Element, path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = ET.tostring(element, encoding="utf-8")
    pretty = minidom.parseString(raw).toprettyxml(indent="  ", encoding="utf-8")
    path.write_bytes(pretty)
    return path
