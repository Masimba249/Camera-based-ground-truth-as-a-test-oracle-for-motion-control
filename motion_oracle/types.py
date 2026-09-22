"""Core data types: poses, trajectories and the on-disk run record.

Everything the runner produces and everything the metrics consume flows through
:class:`Trajectory`. Keeping one container - with explicit timestamps, an
explicit frame name and an explicit source name - is what makes the three-way
comparison (commanded vs odometry vs camera) tractable.
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .geometry import (angle_diff, estimate_position_noise, measured_path_length,
                       path_length, unwrap_angle, wrap_angle)


@dataclass(frozen=True)
class Pose2D:
    """A planar pose. ``x``/``y`` in cm, ``theta`` in rad."""

    x: float
    y: float
    theta: float

    def as_tuple(self) -> Tuple[float, float, float]:
        return (self.x, self.y, self.theta)

    @property
    def theta_deg(self) -> float:
        return math.degrees(self.theta)

    def distance_to(self, other: "Pose2D") -> float:
        return float(math.hypot(self.x - other.x, self.y - other.y))

    def heading_error_to(self, other: "Pose2D") -> float:
        return float(angle_diff(self.theta, other.theta))


@dataclass(frozen=True)
class TimedPose:
    """A pose with a timestamp and an optional per-sample quality figure."""

    t: float
    pose: Pose2D
    quality: float = 1.0


@dataclass(frozen=True)
class TwistCommand:
    """A commanded body twist: ``v`` cm/s forward, ``w`` rad/s yaw rate."""

    t: float
    v: float
    w: float


class Trajectory:
    """A time-stamped planar trajectory.

    Stored column-wise as float arrays so that metrics are vectorised. The
    ``source`` tag ("camera", "odometry", "commanded", "truth") is carried along
    because half the bugs in a multi-sensor test rig are somebody comparing two
    trajectories that came from the same place.
    """

    __slots__ = ("t", "x", "y", "theta", "quality", "source", "frame", "meta")

    def __init__(self, t, x, y, theta, quality=None,
                 source: str = "unknown", frame: str = "floor",
                 meta: Optional[Dict] = None):
        self.t = np.asarray(t, dtype=float).ravel()
        self.x = np.asarray(x, dtype=float).ravel()
        self.y = np.asarray(y, dtype=float).ravel()
        self.theta = np.asarray(theta, dtype=float).ravel()
        n = len(self.t)
        if not (len(self.x) == len(self.y) == len(self.theta) == n):
            raise ValueError("trajectory columns must have equal length")
        self.quality = (np.ones(n) if quality is None
                        else np.asarray(quality, dtype=float).ravel())
        if len(self.quality) != n:
            raise ValueError("quality column length mismatch")
        self.source = source
        self.frame = frame
        self.meta: Dict = dict(meta or {})

    # ---------------------------------------------------------------- basics

    def __len__(self) -> int:
        return len(self.t)

    def __repr__(self) -> str:
        span = f"{self.duration:.2f}s" if len(self) else "empty"
        return f"<Trajectory source={self.source!r} n={len(self)} {span}>"

    @property
    def duration(self) -> float:
        return float(self.t[-1] - self.t[0]) if len(self) > 1 else 0.0

    @property
    def xy(self) -> np.ndarray:
        return np.column_stack([self.x, self.y])

    def pose_at_index(self, i: int) -> Pose2D:
        return Pose2D(float(self.x[i]), float(self.y[i]), float(self.theta[i]))

    @property
    def start(self) -> Pose2D:
        return self.pose_at_index(0)

    @property
    def end(self) -> Pose2D:
        return self.pose_at_index(-1)

    def path_length(self) -> float:
        """Raw polyline length. Biased upwards on noisy data - see
        :meth:`measured_path_length`."""
        return path_length(self.x, self.y)

    def measured_path_length(self, sigma: Optional[float] = None) -> float:
        """Distance travelled, corrected for measurement noise.

        This is what the distance metrics use. On a 30 Hz camera track the raw
        sum over-reports by several per cent, which is the same order as the
        wheel-radius fault the project exists to detect.
        """
        return measured_path_length(self.x, self.y, sigma=sigma)

    def position_noise(self) -> float:
        """Estimated per-axis measurement noise (1 sigma) of this track."""
        return estimate_position_noise(self.x, self.y)

    def total_rotation(self) -> float:
        """Accumulated (unwrapped) heading change over the whole trajectory."""
        if len(self) < 2:
            return 0.0
        u = unwrap_angle(self.theta)
        return float(u[-1] - u[0])

    def speed(self) -> np.ndarray:
        """Finite-difference ground speed in cm/s (same length as the trajectory)."""
        if len(self) < 2:
            return np.zeros(len(self))
        dt = np.gradient(self.t)
        dt[dt <= 0] = np.nan
        return np.hypot(np.gradient(self.x), np.gradient(self.y)) / dt

    # ------------------------------------------------------------ resampling

    @classmethod
    def from_timed_poses(cls, samples: Sequence[TimedPose], source: str = "unknown",
                         frame: str = "floor", meta: Optional[Dict] = None) -> "Trajectory":
        if not samples:
            return cls([], [], [], [], source=source, frame=frame, meta=meta)
        return cls([s.t for s in samples],
                   [s.pose.x for s in samples],
                   [s.pose.y for s in samples],
                   [s.pose.theta for s in samples],
                   [s.quality for s in samples],
                   source=source, frame=frame, meta=meta)

    def time_shift(self, dt: float) -> "Trajectory":
        """Return a copy with all timestamps shifted by ``dt`` seconds."""
        return Trajectory(self.t + dt, self.x, self.y, self.theta, self.quality,
                          self.source, self.frame, dict(self.meta))

    def resample(self, times) -> "Trajectory":
        """Linearly interpolate onto ``times``.

        Heading is unwrapped before interpolation and re-wrapped afterwards, so
        a sample straddling +/- pi does not produce a spurious full rotation.
        """
        times = np.asarray(times, dtype=float).ravel()
        if len(self) == 0:
            raise ValueError("cannot resample an empty trajectory")
        if len(self) == 1:
            n = len(times)
            return Trajectory(times, np.full(n, self.x[0]), np.full(n, self.y[0]),
                              np.full(n, self.theta[0]), np.full(n, self.quality[0]),
                              self.source, self.frame, dict(self.meta))
        th = unwrap_angle(self.theta)
        return Trajectory(
            times,
            np.interp(times, self.t, self.x),
            np.interp(times, self.t, self.y),
            wrap_angle(np.interp(times, self.t, th)),
            np.interp(times, self.t, self.quality),
            self.source, self.frame, dict(self.meta),
        )

    def clip(self, t0: Optional[float] = None, t1: Optional[float] = None) -> "Trajectory":
        """Return the sub-trajectory inside ``[t0, t1]`` (inclusive)."""
        mask = np.ones(len(self), dtype=bool)
        if t0 is not None:
            mask &= self.t >= t0 - 1e-12
        if t1 is not None:
            mask &= self.t <= t1 + 1e-12
        return Trajectory(self.t[mask], self.x[mask], self.y[mask], self.theta[mask],
                          self.quality[mask], self.source, self.frame, dict(self.meta))

    def drop_invalid(self, min_quality: float = 0.0) -> "Trajectory":
        """Remove NaN samples and anything below ``min_quality``.

        A dropped camera frame (marker occluded, motion blur) must not silently
        become a (0, 0) pose; it has to disappear from the record entirely so
        that the metrics see a gap rather than a fabricated measurement.
        """
        mask = (np.isfinite(self.t) & np.isfinite(self.x)
                & np.isfinite(self.y) & np.isfinite(self.theta)
                & (self.quality >= min_quality))
        return Trajectory(self.t[mask], self.x[mask], self.y[mask], self.theta[mask],
                          self.quality[mask], self.source, self.frame, dict(self.meta))

    def transformed(self, pose: Tuple[float, float, float]) -> "Trajectory":
        """Apply a rigid SE(2) transform to every sample."""
        tx, ty, tth = pose
        c, s = math.cos(tth), math.sin(tth)
        return Trajectory(self.t,
                          tx + c * self.x - s * self.y,
                          ty + s * self.x + c * self.y,
                          wrap_angle(self.theta + tth),
                          self.quality, self.source, self.frame, dict(self.meta))

    def to_origin(self) -> "Trajectory":
        """Re-express the trajectory in its own starting frame.

        The camera oracle and the robot odometry use different world frames.
        Expressing both relative to their own first sample makes them directly
        comparable without any fitted alignment - which matters, because a
        fitted alignment can hide part of the very error being measured.
        """
        from .geometry import se2_inverse
        if len(self) == 0:
            return self
        return self.transformed(se2_inverse(self.x[0], self.y[0], self.theta[0]))

    # ------------------------------------------------------------------- io

    COLUMNS = ("t", "x_cm", "y_cm", "theta_rad", "quality")

    def to_csv(self, path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(self.COLUMNS)
            for i in range(len(self)):
                w.writerow([f"{self.t[i]:.6f}", f"{self.x[i]:.4f}", f"{self.y[i]:.4f}",
                            f"{self.theta[i]:.6f}", f"{self.quality[i]:.4f}"])
        return path

    @classmethod
    def from_csv(cls, path, source: str = "unknown", frame: str = "floor") -> "Trajectory":
        path = Path(path)
        cols: List[List[float]] = [[], [], [], [], []]
        with path.open("r", newline="", encoding="utf-8") as fh:
            r = csv.reader(fh)
            header = next(r, None)
            if header is None:
                return cls([], [], [], [], source=source, frame=frame)
            for row in r:
                if not row:
                    continue
                for i in range(5):
                    cols[i].append(float(row[i]))
        return cls(cols[0], cols[1], cols[2], cols[3], cols[4], source=source, frame=frame)


@dataclass
class RunRecord:
    """Everything produced by one execution of one maneuver.

    A run is the atomic unit of evidence for the statistical layer: one run
    yields one value of each metric, and the SPRT consumes those values one at
    a time until it can stop.
    """

    run_id: str
    maneuver: str
    started_at: str
    build_id: str = "unknown"
    backend: str = "unknown"
    oracle: str = "unknown"
    commanded: Optional[Trajectory] = None
    odometry: Optional[Trajectory] = None
    camera: Optional[Trajectory] = None
    truth: Optional[Trajectory] = None
    metrics: Dict[str, float] = field(default_factory=dict)
    config: Dict = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)
    valid: bool = True

    TRACKS = ("commanded", "odometry", "camera", "truth")

    def save(self, directory) -> Path:
        """Write the run to ``directory/<run_id>/`` as CSV tracks + a JSON sidecar."""
        out = Path(directory) / self.run_id
        out.mkdir(parents=True, exist_ok=True)
        for name in self.TRACKS:
            traj = getattr(self, name)
            if traj is not None and len(traj):
                traj.to_csv(out / f"{name}.csv")
        meta = {
            "run_id": self.run_id,
            "maneuver": self.maneuver,
            "started_at": self.started_at,
            "build_id": self.build_id,
            "backend": self.backend,
            "oracle": self.oracle,
            "metrics": self.metrics,
            "config": self.config,
            "notes": self.notes,
            "valid": self.valid,
            "tracks": [n for n in self.TRACKS
                       if getattr(self, n) is not None and len(getattr(self, n))],
        }
        (out / "run.json").write_text(json.dumps(meta, indent=2, sort_keys=True,
                                                 default=_json_default),
                                      encoding="utf-8")
        return out

    @classmethod
    def load(cls, directory) -> "RunRecord":
        d = Path(directory)
        meta = json.loads((d / "run.json").read_text(encoding="utf-8"))
        rec = cls(
            run_id=meta["run_id"], maneuver=meta["maneuver"],
            started_at=meta["started_at"], build_id=meta.get("build_id", "unknown"),
            backend=meta.get("backend", "unknown"), oracle=meta.get("oracle", "unknown"),
            metrics=meta.get("metrics", {}), config=meta.get("config", {}),
            notes=meta.get("notes", []), valid=meta.get("valid", True),
        )
        for name in cls.TRACKS:
            f = d / f"{name}.csv"
            if f.exists():
                setattr(rec, name, Trajectory.from_csv(f, source=name))
        return rec


def _json_default(obj):
    """Make numpy scalars and Paths JSON-serialisable."""
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        value = float(obj)
        return value if math.isfinite(value) else None
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    if hasattr(obj, "__dataclass_fields__"):
        return asdict(obj)
    raise TypeError(f"not JSON serialisable: {type(obj)!r}")
