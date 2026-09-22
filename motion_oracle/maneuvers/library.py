"""Standard maneuvers: straight line, rotate in place, square, figure eight.

Each maneuver is a list of constant-twist segments plus a rule for ending each
one. The rule matters more than it looks:

    A real robot does not drive "1 m" by driving for 3.3 seconds. It drives
    until *its own odometry* says it has gone 1 m, and then it stops.

So the default terminator is ``distance`` or ``rotation`` measured on the
robot's odometry, not ``time``. That single choice is what makes the camera
oracle indispensable rather than merely convenient: with a 3 % wheel-radius
error the robot stops the instant it believes it has travelled 100 cm, having
actually travelled 103 cm, and *every signal available to the robot agrees it
did the right thing*. Only an external measurement disagrees.

Time-terminated variants are provided too, because they separate a
kinematic-calibration fault (visible in distance mode) from a velocity-tracking
fault (visible in time mode).

Workspace
---------
Every maneuver declares a ``start_pose`` and the runner checks the resulting
extent against the camera footprint before the robot moves. A run that leaves
the field of view halfway through is not a failed test, it is a void one, and
the two must never be confused.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple


from ..geometry import wrap_angle
from ..types import Trajectory


@dataclass(frozen=True)
class Terminator:
    """When a segment ends.

    ``kind`` is one of:

    ``time``      after ``value`` seconds.
    ``distance``  when the robot's own odometry has advanced ``value`` cm.
    ``rotation``  when the robot's own odometry has turned ``value`` rad.
    """

    kind: str
    value: float
    timeout_s: float = 40.0

    def __post_init__(self):
        if self.kind not in ("time", "distance", "rotation"):
            raise ValueError(f"unknown terminator kind {self.kind!r}")

    def nominal_duration(self, v_cm_s: float, w_rad_s: float) -> float:
        """How long this segment should take if everything is perfect."""
        if self.kind == "time":
            return float(self.value)
        if self.kind == "distance":
            return float(self.value) / max(abs(v_cm_s), 1e-6)
        return float(self.value) / max(abs(w_rad_s), 1e-9)

    def reached(self, elapsed_s: float, distance_cm: float, rotation_rad: float) -> bool:
        if self.kind == "time":
            return elapsed_s >= self.value
        if self.kind == "distance":
            return abs(distance_cm) >= abs(self.value)
        return abs(rotation_rad) >= abs(self.value)


@dataclass(frozen=True)
class Segment:
    """A constant commanded twist held until its terminator fires."""

    v_cm_s: float
    w_rad_s: float
    terminator: Terminator
    label: str = ""
    hold_s: float = 0.0        # zero-velocity dwell after the segment

    def nominal_duration(self) -> float:
        return self.terminator.nominal_duration(self.v_cm_s, self.w_rad_s) + self.hold_s


@dataclass(frozen=True)
class Maneuver:
    """A named, repeatable motion with the metrics it is meant to expose."""

    name: str
    description: str
    segments: Tuple[Segment, ...]
    start_pose: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    primary_metrics: Tuple[str, ...] = ()
    tags: Tuple[str, ...] = ()
    #: Seconds of zero-velocity recording after the last segment. The stopping
    #: distance lives entirely inside this window.
    coast_s: float = 2.0

    # ---------------------------------------------------------- timing

    def nominal_duration(self) -> float:
        return sum(s.nominal_duration() for s in self.segments) + self.coast_s

    def segment_boundaries(self) -> List[float]:
        """Nominal end time of each segment, relative to the start of motion."""
        out, t = [], 0.0
        for s in self.segments:
            t += s.nominal_duration()
            out.append(t)
        return out

    @property
    def stop_time(self) -> float:
        """Nominal time at which the last motion command becomes zero."""
        return sum(s.nominal_duration() for s in self.segments)

    # ------------------------------------------------------- reference

    def reference_trajectory(self, dt: float = 0.02,
                             start_pose: Optional[Tuple[float, float, float]] = None
                             ) -> Trajectory:
        """The commanded (intended) trajectory: ideal unicycle, no dynamics.

        This is the *intent*, not a prediction. It deliberately excludes motor
        lag, so comparing a measured trajectory against it captures tracking
        error and steady-state error together. Where the two need separating,
        the metrics module also reports a timing-independent path deviation.
        """
        x, y, th = start_pose if start_pose is not None else self.start_pose
        ts, xs, ys, ths = [0.0], [x], [y], [th]
        t = 0.0

        def emit(time, px, py, pth):
            ts.append(time)
            xs.append(px)
            ys.append(py)
            ths.append(pth)

        for seg in self.segments:
            duration = seg.terminator.nominal_duration(seg.v_cm_s, seg.w_rad_s)
            n = max(1, int(round(duration / dt)))
            h = duration / n
            for _ in range(n):
                x, y, th = _integrate(x, y, th, seg.v_cm_s, seg.w_rad_s, h)
                t += h
                emit(t, x, y, th)
            for _ in range(max(0, int(round(seg.hold_s / dt)))):
                t += dt
                emit(t, x, y, th)
        for _ in range(max(0, int(round(self.coast_s / dt)))):
            t += dt
            emit(t, x, y, th)
        return Trajectory(ts, xs, ys, ths, source="commanded", frame="floor",
                          meta={"maneuver": self.name})

    def nominal_path_length_cm(self) -> float:
        return float(sum(abs(s.v_cm_s) * s.terminator.nominal_duration(s.v_cm_s, s.w_rad_s)
                         for s in self.segments))

    def nominal_rotation_rad(self) -> float:
        return float(sum(s.w_rad_s * s.terminator.nominal_duration(s.v_cm_s, s.w_rad_s)
                         for s in self.segments))

    def extent_cm(self, margin_cm: float = 15.0,
                  start_pose: Optional[Tuple[float, float, float]] = None
                  ) -> Tuple[float, float, float, float]:
        """Bounding box ``(xmin, ymin, xmax, ymax)`` of the reference path plus margin.

        ``start_pose`` defaults to the maneuver's nominal mark, but the runner
        passes the pose the robot is *actually* sitting at, measured by the
        oracle. That is the check that matters: a robot placed 30 cm off its
        mark will drive out of frame regardless of how good the maneuver is.

        The margin covers the robot's own footprint and the overshoot a faulty
        build is allowed to produce before the run is called void.
        """
        ref = self.reference_trajectory(dt=0.05, start_pose=start_pose)
        return (float(ref.x.min()) - margin_cm, float(ref.y.min()) - margin_cm,
                float(ref.x.max()) + margin_cm, float(ref.y.max()) + margin_cm)

    def summary(self) -> str:
        return (f"{self.name}: {self.description} "
                f"[{len(self.segments)} segments, ~{self.nominal_duration():.1f} s, "
                f"{self.nominal_path_length_cm():.0f} cm, "
                f"{math.degrees(self.nominal_rotation_rad()):.0f} deg]")


def _integrate(x: float, y: float, th: float, v: float, w: float, h: float):
    """One exact-arc step of an ideal unicycle."""
    if abs(w) < 1e-12:
        return x + v * h * math.cos(th), y + v * h * math.sin(th), th
    dth = w * h
    r = v / w
    return (x + r * (math.sin(th + dth) - math.sin(th)),
            y + r * (math.cos(th) - math.cos(th + dth)),
            wrap_angle(th + dth))


# --------------------------------------------------------------- library

_CRUISE = 30.0        # cm/s, comfortable for a small indoor robot
_SPIN = 1.2           # rad/s, about 69 deg/s


def _straight(distance_cm: float, v: float = _CRUISE, label: str = "drive") -> Segment:
    return Segment(v, 0.0, Terminator("distance", distance_cm), label=label)


def _turn(angle_rad: float, w: float = _SPIN, label: str = "turn") -> Segment:
    sign = 1.0 if angle_rad >= 0 else -1.0
    return Segment(0.0, sign * abs(w), Terminator("rotation", abs(angle_rad)), label=label)


def _build_library() -> Dict[str, Maneuver]:
    m: Dict[str, Maneuver] = {}

    m["straight_1m"] = Maneuver(
        name="straight_1m",
        description="Drive 1 m in a straight line, stopping on odometry",
        segments=(_straight(100.0, label="drive 100 cm"),),
        start_pose=(-55.0, 0.0, 0.0),
        primary_metrics=("final_position_error_cm", "odometry_distance_error_pct",
                         "lateral_deviation_max_cm", "heading_drift_deg_per_m"),
        tags=("basic", "kinematic-calibration"),
    )

    m["straight_1m_timed"] = Maneuver(
        name="straight_1m_timed",
        description="Drive straight for a fixed 3.33 s - isolates velocity tracking",
        segments=(Segment(_CRUISE, 0.0, Terminator("time", 100.0 / _CRUISE),
                          label="drive 3.33 s"),),
        start_pose=(-55.0, 0.0, 0.0),
        primary_metrics=("final_position_error_cm", "ate_rmse_cm"),
        tags=("basic", "velocity-tracking"),
    )

    m["rotate_360"] = Maneuver(
        name="rotate_360",
        description="Rotate 360 deg in place - exposes track-width and wheel-balance error",
        segments=(_turn(2 * math.pi, label="spin 360 deg"),),
        start_pose=(0.0, 0.0, 0.0),
        primary_metrics=("final_heading_error_deg", "rotation_error_pct",
                         "position_drift_cm"),
        tags=("basic", "kinematic-calibration"),
    )

    m["rotate_720"] = Maneuver(
        name="rotate_720",
        description="Two full turns - doubles the leverage on rotational scale error",
        segments=(_turn(4 * math.pi, label="spin 720 deg"),),
        start_pose=(0.0, 0.0, 0.0),
        primary_metrics=("final_heading_error_deg", "rotation_error_pct",
                         "position_drift_cm"),
        tags=("sensitivity", "kinematic-calibration"),
    )

    side = 80.0
    m["square_80"] = Maneuver(
        name="square_80",
        description="80 cm square, four sides and four 90 deg turns, returning to start",
        segments=tuple(
            seg for i in range(4)
            for seg in (_straight(side, label=f"side {i + 1}"),
                        Segment(0.0, _SPIN, Terminator("rotation", math.pi / 2),
                                label=f"corner {i + 1}", hold_s=0.3))
        ),
        start_pose=(-40.0, -40.0, 0.0),
        primary_metrics=("loop_closure_error_cm", "ate_rmse_cm",
                         "final_heading_error_deg", "heading_drift_deg_per_m"),
        tags=("composite", "closed-loop"),
    )

    # Figure eight: one full circle left, then one full circle right. The
    # curvature reversal cancels a constant yaw bias but *accumulates* a
    # left/right wheel imbalance, which is what makes it worth running.
    radius = 30.0
    w_arc = _CRUISE / radius
    m["figure_eight"] = Maneuver(
        name="figure_eight",
        description=f"Figure eight of two {radius:.0f} cm circles, opposite curvature",
        segments=(
            Segment(_CRUISE, w_arc, Terminator("rotation", 2 * math.pi), label="left loop"),
            Segment(_CRUISE, -w_arc, Terminator("rotation", 2 * math.pi), label="right loop"),
        ),
        start_pose=(0.0, 0.0, 0.0),
        primary_metrics=("loop_closure_error_cm", "ate_rmse_cm",
                         "path_deviation_rmse_cm", "heading_drift_deg_per_m"),
        tags=("composite", "curvature"),
    )

    m["stop_distance"] = Maneuver(
        name="stop_distance",
        description="Cruise then command an immediate stop - measures overshoot",
        segments=(Segment(40.0, 0.0, Terminator("distance", 70.0), label="cruise 40 cm/s"),),
        start_pose=(-60.0, 0.0, 0.0),
        primary_metrics=("stopping_distance_cm", "stopping_time_s"),
        tags=("basic", "dynamics"),
        coast_s=2.5,
    )

    m["slow_straight_50"] = Maneuver(
        name="slow_straight_50",
        description="50 cm at 8 cm/s - exposes friction deadband and low-speed stiction",
        segments=(_straight(50.0, v=8.0, label="creep 50 cm"),),
        start_pose=(-30.0, 0.0, 0.0),
        primary_metrics=("final_position_error_cm", "ate_rmse_cm"),
        tags=("low-speed", "dynamics"),
    )

    return m


MANEUVERS: Dict[str, Maneuver] = _build_library()

#: The default acceptance suite: one maneuver per failure mode, no redundancy.
DEFAULT_SUITE: Tuple[str, ...] = ("straight_1m", "rotate_360", "square_80",
                                  "figure_eight", "stop_distance")


def get_maneuver(name: str) -> Maneuver:
    key = str(name).strip()
    if key not in MANEUVERS:
        raise KeyError(f"unknown maneuver {name!r}; available: {', '.join(sorted(MANEUVERS))}")
    return MANEUVERS[key]


def list_maneuvers() -> List[Maneuver]:
    return [MANEUVERS[k] for k in sorted(MANEUVERS)]


def resolve_suite(names: Optional[Sequence[str]]) -> List[Maneuver]:
    """Resolve a list of maneuver names, with ``all`` and ``default`` shortcuts."""
    if not names:
        return [get_maneuver(n) for n in DEFAULT_SUITE]
    out: List[Maneuver] = []
    for name in names:
        key = str(name).strip().lower()
        if key == "all":
            out.extend(list_maneuvers())
        elif key == "default":
            out.extend(get_maneuver(n) for n in DEFAULT_SUITE)
        else:
            out.append(get_maneuver(name))
    seen, unique = set(), []
    for man in out:
        if man.name not in seen:
            seen.add(man.name)
            unique.append(man)
    return unique
