"""On-disk result store.

A results directory is self-describing: every run keeps its own CSV tracks and
JSON sidecar, and the store maintains an ``index.csv`` of one row per run. The
index is what the statistics, the plots and the report all read, and it can be
opened in a spreadsheet by someone who has never seen this code - which is the
practical test of whether a test-report format is any good.

Layout::

    results/<session>/
        session.json          config, build id, tool version, timestamps
        index.csv             one row per run: id, maneuver, valid, all metrics
        runs/<run_id>/
            run.json          per-run metadata and metrics
            commanded.csv     the intended trajectory
            odometry.csv      what the robot believed
            camera.csv        what the oracle measured
            truth.csv         simulation only
"""

from __future__ import annotations

import csv
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from ..types import RunRecord, _json_default


def slugify(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", str(text)).strip("-") or "unnamed"


class ResultStore:
    """Creates and reads a results session directory."""

    def __init__(self, root, session: Optional[str] = None, create: bool = True):
        self.root = Path(root)
        if session is None:
            session = datetime.now().strftime("%Y%m%d-%H%M%S")
        self.session = slugify(session)
        self.path = self.root / self.session
        self.runs_dir = self.path / "runs"
        if create:
            self.runs_dir.mkdir(parents=True, exist_ok=True)
        self._counters: Dict[str, int] = {}
        self._rows: List[Dict[str, object]] = []
        self._metric_keys: List[str] = []

    # ------------------------------------------------------------- session

    def write_session(self, config, build_id: str, extra: Optional[Dict] = None) -> Path:
        from .. import __version__
        payload = {
            "session": self.session,
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "tool_version": __version__,
            "build_id": build_id,
            "fault": config.fault.describe(),
            "config": config.to_dict(),
        }
        payload.update(extra or {})
        out = self.path / "session.json"
        out.write_text(json.dumps(payload, indent=2, sort_keys=True, default=_json_default),
                       encoding="utf-8")
        return out

    # ----------------------------------------------------------------- ids

    def next_run_id(self, maneuver: str) -> str:
        key = slugify(maneuver)
        self._counters[key] = self._counters.get(key, 0) + 1
        return f"{key}-{self._counters[key]:04d}"

    # --------------------------------------------------------------- write

    def save(self, record: RunRecord) -> Path:
        out = record.save(self.runs_dir)
        row: Dict[str, object] = {
            "run_id": record.run_id,
            "maneuver": record.maneuver,
            "build_id": record.build_id,
            "backend": record.backend,
            "oracle": record.oracle,
            "started_at": record.started_at,
            "valid": int(bool(record.valid)),
            "notes": " | ".join(record.notes),
        }
        for key, value in record.metrics.items():
            if key not in self._metric_keys:
                self._metric_keys.append(key)
            row[key] = value
        self._rows.append(row)
        self.write_index()
        return out

    def write_index(self) -> Path:
        head = ["run_id", "maneuver", "build_id", "backend", "oracle", "started_at",
                "valid"]
        columns = head + sorted(self._metric_keys) + ["notes"]
        out = self.path / "index.csv"
        with out.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            for row in self._rows:
                writer.writerow({c: _fmt(row.get(c, "")) for c in columns})
        return out

    # ---------------------------------------------------------------- read

    @property
    def rows(self) -> List[Dict[str, object]]:
        return list(self._rows)

    def metric_series(self, metric: str, maneuver: Optional[str] = None,
                      valid_only: bool = True) -> List[float]:
        """Every value of ``metric``, in run order - the input to the statistics."""
        out = []
        for row in self._rows:
            if valid_only and not row.get("valid"):
                continue
            if maneuver is not None and row.get("maneuver") != maneuver:
                continue
            value = row.get(metric)
            if value is None or value == "":
                continue
            try:
                out.append(float(value))
            except (TypeError, ValueError):
                continue
        return out

    @classmethod
    def load(cls, path) -> "ResultStore":
        """Re-open an existing session directory."""
        p = Path(path)
        store = cls(p.parent, p.name, create=False)
        index = p / "index.csv"
        if index.exists():
            with index.open("r", newline="", encoding="utf-8") as fh:
                for raw in csv.DictReader(fh):
                    row: Dict[str, object] = {}
                    for k, v in raw.items():
                        if k in ("run_id", "maneuver", "build_id", "backend",
                                 "oracle", "started_at", "notes"):
                            row[k] = v
                        elif k == "valid":
                            row[k] = int(v or 0)
                        else:
                            row[k] = _maybe_float(v)
                            if k not in store._metric_keys and v not in ("", None):
                                store._metric_keys.append(k)
                    store._rows.append(row)
        return store

    def load_record(self, run_id: str) -> RunRecord:
        return RunRecord.load(self.runs_dir / run_id)

    def iter_records(self, maneuver: Optional[str] = None) -> Iterable[RunRecord]:
        for row in self._rows:
            if maneuver is not None and row.get("maneuver") != maneuver:
                continue
            yield self.load_record(str(row["run_id"]))

    def maneuvers(self) -> List[str]:
        seen: List[str] = []
        for row in self._rows:
            name = str(row.get("maneuver", ""))
            if name and name not in seen:
                seen.append(name)
        return seen


def _fmt(value) -> str:
    if isinstance(value, float):
        return f"{value:.6g}"
    return "" if value is None else str(value)


def _maybe_float(value):
    if value in ("", None):
        return float("nan")
    try:
        return float(value)
    except (TypeError, ValueError):
        return value
