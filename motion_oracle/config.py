"""Typed configuration for the rig, the oracle and the acceptance criteria.

Design notes
------------
Two separate parameter sets describe the drivetrain, and the difference between
them is the whole point of the project:

``RobotConfig``     the *plant*: what the wheels physically are.
``OdometryConfig``  the *firmware's belief*: what the wheels are assumed to be
                    when integrating encoder counts.

A 3 % wheel-radius regression is nothing more than those two disagreeing. The
robot's own odometry cannot see the difference by construction - only an
external oracle can - which is exactly the test-oracle problem this project
addresses.
"""

from __future__ import annotations

import copy
import json
import math
from dataclasses import dataclass, field, asdict, fields, is_dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, get_type_hints

PACKAGE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_ROOT.parent
# Shipped inside the package so an installed copy (wheel or .deb) finds the
# golden defaults and the named regression configs, not just a source checkout.
CONFIG_DIR = PACKAGE_ROOT / "configs"
DEFAULT_CONFIG = CONFIG_DIR / "default.yaml"

M_TO_CM = 100.0


# --------------------------------------------------------------------- yaml

def _require_yaml():
    try:
        import yaml  # noqa: F401
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise ImportError(
            "PyYAML is required to read .yaml configs. Install it with "
            "'pip install PyYAML', or pass a .json config instead."
        ) from exc
    return yaml


def load_mapping(path) -> Dict[str, Any]:
    """Load a YAML or JSON mapping from disk."""
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        data = json.loads(text)
    else:
        data = _require_yaml().safe_load(text)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a mapping at the top level")
    return data


def dump_mapping(data: Dict[str, Any], path) -> Path:
    """Write a mapping as YAML (or JSON if the suffix says so)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".json":
        path.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
    else:
        yaml = _require_yaml()
        path.write_text(yaml.safe_dump(data, sort_keys=False, default_flow_style=False),
                        encoding="utf-8")
    return path


def deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge ``override`` into a copy of ``base``."""
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def apply_overrides(data: Dict[str, Any], assignments: List[str]) -> Dict[str, Any]:
    """Apply ``a.b.c=value`` CLI overrides onto a config mapping.

    Values are parsed as YAML scalars, so ``true``, ``3``, ``0.03`` and
    ``[1, 2]`` all do the sensible thing. This is how a CI job injects a
    deliberate regression without editing any file on disk.
    """
    out = copy.deepcopy(data)
    for item in assignments or []:
        if "=" not in item:
            raise ValueError(f"override {item!r} is not of the form key.path=value")
        dotted, raw = item.split("=", 1)
        try:
            value = _require_yaml().safe_load(raw)
        except Exception:
            value = raw
        node = out
        parts = [p for p in dotted.strip().split(".") if p]
        if not parts:
            raise ValueError(f"override {item!r} has an empty key path")
        for part in parts[:-1]:
            nxt = node.get(part)
            if not isinstance(nxt, dict):
                nxt = {}
                node[part] = nxt
            node = nxt
        node[parts[-1]] = value
    return out


def _build(cls, data: Optional[Dict[str, Any]]):
    """Construct a dataclass from a mapping, rejecting unknown keys loudly.

    A typo in a config file must not silently leave a parameter at its default:
    on a test rig that turns into a result nobody can reproduce.
    """
    data = dict(data or {})
    known = {f.name for f in fields(cls)}
    unknown = sorted(set(data) - known)
    if unknown:
        raise ValueError(f"{cls.__name__}: unknown config keys {unknown}")
    # ``from __future__ import annotations`` makes f.type a string, so nested
    # dataclasses have to be resolved through the real type hints.
    hints = get_type_hints(cls)
    kwargs = {}
    for f in fields(cls):
        if f.name not in data:
            continue
        value = data[f.name]
        hint = hints.get(f.name)
        if is_dataclass(hint) and isinstance(value, dict):
            kwargs[f.name] = _build(hint, value)
        else:
            kwargs[f.name] = value
    return cls(**kwargs)


# ------------------------------------------------------------------ sections

@dataclass
class PidConfig:
    """Per-wheel velocity-loop gains. The regression knob for control tuning."""

    kp: float = 2.4
    ki: float = 47.0
    kd: float = 0.0
    i_limit: float = 12.0          # anti-windup clamp on the integral term


@dataclass
class RobotConfig:
    """Physical plant parameters (ground truth of the drivetrain)."""

    wheel_radius_m: float = 0.0325
    track_width_m: float = 0.160
    max_wheel_speed_rad_s: float = 20.0
    motor_time_constant_s: float = 0.075
    control_rate_hz: float = 100.0
    sim_rate_hz: float = 400.0
    pid: PidConfig = field(default_factory=PidConfig)
    # Stochastic plant behaviour. These make repeated physical runs noisy, which
    # is the reason a single run proves nothing.
    wheel_slip_std: float = 0.004       # per-step multiplicative slip, 1-sigma
    heading_disturbance_std: float = 0.0015   # rad/s of floor-induced yaw noise
    static_friction_cm_s: float = 0.35  # deadband: commands below this do nothing

    @property
    def wheel_radius_cm(self) -> float:
        return self.wheel_radius_m * M_TO_CM

    @property
    def track_width_cm(self) -> float:
        return self.track_width_m * M_TO_CM


@dataclass
class OdometryConfig:
    """What the firmware believes about the drivetrain, plus sensing noise."""

    rate_hz: float = 50.0
    nominal_wheel_radius_m: float = 0.0325
    nominal_track_width_m: float = 0.160
    encoder_counts_per_rev: int = 1440
    encoder_noise_counts: float = 0.0
    publish_latency_s: float = 0.005

    @property
    def nominal_wheel_radius_cm(self) -> float:
        return self.nominal_wheel_radius_m * M_TO_CM

    @property
    def nominal_track_width_cm(self) -> float:
        return self.nominal_track_width_m * M_TO_CM


@dataclass
class CameraConfig:
    """Overhead camera: geometry, timing and noise.

    ``fx``/``fy``/``cx``/``cy``/``dist`` are overwritten by a real calibration
    file when one is supplied; the defaults approximate a Raspberry Pi Camera
    Module 3 at 1536x864.
    """

    width: int = 1536
    height: int = 864
    fx: float = 1180.0
    fy: float = 1180.0
    cx: float = 768.0
    cy: float = 432.0
    dist: Tuple[float, ...] = (-0.062, 0.021, 0.0, 0.0, 0.0)
    rate_hz: float = 30.0
    # Mounting: the camera looks down at the floor from ``height_cm``, with
    # small tilts because no ceiling mount is ever perfectly level.
    height_cm: float = 245.0
    tilt_x_deg: float = 1.2
    tilt_y_deg: float = -0.8
    yaw_deg: float = 0.0
    origin_x_cm: float = 0.0
    origin_y_cm: float = 0.0
    # Sensing imperfections used by the synthetic renderer and modelled by the
    # oracle's uncertainty budget.
    latency_s: float = 0.035
    timestamp_jitter_s: float = 0.002
    pixel_noise_std: float = 0.12
    motion_blur: bool = True
    dropout_rate: float = 0.01

    def intrinsic_matrix(self):
        import numpy as np
        return np.array([[self.fx, 0.0, self.cx],
                         [0.0, self.fy, self.cy],
                         [0.0, 0.0, 1.0]], dtype=float)

    def distortion(self):
        import numpy as np
        return np.array(self.dist, dtype=float).reshape(-1, 1)


@dataclass
class MarkerConfig:
    """The ArUco fiducial carried by the robot."""

    dictionary: str = "DICT_4X4_50"
    marker_id: int = 7
    size_cm: float = 10.0
    # Height of the marker plane above the floor. Ignoring this is the single
    # biggest systematic error in a naive overhead tracker: with a 245 cm
    # mounting height and a 12 cm tall robot, a marker 100 cm off the optical
    # axis is displaced by ~5 cm in the image-to-floor projection.
    height_cm: float = 12.0
    yaw_offset_deg: float = 0.0     # marker x-axis vs robot forward axis
    offset_x_cm: float = 0.0        # marker centre vs wheel-axle centre
    offset_y_cm: float = 0.0


@dataclass
class OracleConfig:
    """How the camera measurement is turned into a robot pose."""

    mode: str = "homography"        # "homography" (plane-constrained) | "pnp"
    corner_refine: bool = True
    compensate_latency: bool = True
    min_corner_sharpness: float = 0.0
    max_reprojection_px: float = 2.5
    smoothing_window: int = 1       # 1 = no smoothing; the oracle stays raw by default
    require_marker_id: bool = True


@dataclass
class StereoConfig:
    """On-robot stereo camera used as an independent second source."""

    enabled: bool = False
    baseline_cm: float = 6.0
    fx: float = 700.0
    fy: float = 700.0
    cx: float = 320.0
    cy: float = 240.0
    width: int = 640
    height: int = 480
    rate_hz: float = 15.0
    max_features: int = 400
    ransac_reproj_px: float = 2.0
    min_inliers: int = 12
    feature_noise_px: float = 0.35


@dataclass
class FaultConfig:
    """Deliberate regressions. All are multiplicative scales or additive biases.

    Everything defaults to "no fault", so a golden build is simply the config
    with an untouched ``fault`` section.
    """

    wheel_radius_scale: float = 1.0        # 1.03 = the classic 3 % radius error
    wheel_radius_imbalance: float = 0.0    # left/right relative difference
    track_width_scale: float = 1.0
    kp_scale: float = 1.0
    ki_scale: float = 1.0
    command_latency_s: float = 0.0
    systematic_yaw_bias_rad_s: float = 0.0
    extra_slip: float = 0.0

    def is_nominal(self) -> bool:
        return (math.isclose(self.wheel_radius_scale, 1.0)
                and math.isclose(self.wheel_radius_imbalance, 0.0)
                and math.isclose(self.track_width_scale, 1.0)
                and math.isclose(self.kp_scale, 1.0)
                and math.isclose(self.ki_scale, 1.0)
                and math.isclose(self.command_latency_s, 0.0)
                and math.isclose(self.systematic_yaw_bias_rad_s, 0.0)
                and math.isclose(self.extra_slip, 0.0))

    def describe(self) -> str:
        if self.is_nominal():
            return "nominal (no injected fault)"
        parts = []
        for f in fields(self):
            value = getattr(self, f.name)
            if not math.isclose(value, f.default):
                parts.append(f"{f.name}={value:g}")
        return ", ".join(parts)


@dataclass
class MetricLimit:
    """One acceptance criterion on one metric.

    ``limit``        the specification bound, in the metric's own unit.
    ``direction``    "upper" (smaller is better) or "lower".
    ``indifference`` the width of the indifference zone used by the SPRT. The
                     test is built to accept when the true mean is at the
                     ``limit - indifference`` side and reject at ``limit``;
                     inside the zone either decision is acceptable, and that is
                     what keeps the expected sample size finite.
    """

    limit: float
    direction: str = "upper"
    indifference: float = 0.0
    unit: str = ""
    description: str = ""

    def __post_init__(self):
        if self.direction not in ("upper", "lower"):
            raise ValueError("direction must be 'upper' or 'lower'")
        if self.indifference < 0:
            raise ValueError("indifference must be non-negative")

    @property
    def h0_mean(self) -> float:
        """Mean under "the build is good" (H0: acceptable)."""
        if self.direction == "upper":
            return self.limit - self.indifference
        return self.limit + self.indifference

    @property
    def h1_mean(self) -> float:
        """Mean under "the build is bad" (H1: reject)."""
        return self.limit


@dataclass
class AcceptanceConfig:
    """Statistical decision policy for a release.

    Limits live at two levels. ``limits`` are defaults that apply to any
    maneuver; ``gates`` names, per maneuver, exactly which metrics are gated and
    with what bounds.

    Per-maneuver gating is not a convenience, it is a correctness requirement. A
    golden build closes an 80 cm square to about 7 cm and a 1 m straight line to
    about 1 cm, because the square accumulates four corner overshoots and the
    line accumulates none. One global ``final_position_error_cm`` limit would
    have to be loose enough for the square, and would then be blind to a robot
    that missed a straight line by 6 cm.
    """

    alpha: float = 0.05             # P(reject a good build)
    beta: float = 0.10              # P(accept a bad build)
    confidence: float = 0.95
    n_min: int = 5
    n_max: int = 40
    bootstrap_resamples: int = 5000
    truncation_rule: str = "likelihood"   # "likelihood" | "conservative"
    limits: Dict[str, MetricLimit] = field(default_factory=dict)
    gates: Dict[str, Dict[str, MetricLimit]] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "AcceptanceConfig":
        data = dict(data or {})
        raw_limits = data.pop("limits", {}) or {}
        raw_gates = data.pop("gates", {}) or {}
        obj = _build(cls, data)
        obj.limits = {k: _build(MetricLimit, v) for k, v in raw_limits.items()}
        obj.gates = {man: {m: _build(MetricLimit, v) for m, v in (spec or {}).items()}
                     for man, spec in raw_gates.items()}
        return obj

    def limits_for(self, maneuver: Optional[str]) -> Dict[str, MetricLimit]:
        """The metrics gated for ``maneuver``, with their bounds.

        A maneuver named in ``gates`` uses exactly that specification. Anything
        else falls back to the global ``limits``, so adding a maneuver never
        silently leaves it ungated.
        """
        if maneuver and maneuver in self.gates:
            return dict(self.gates[maneuver])
        return dict(self.limits)

    @property
    def gated_maneuvers(self) -> List[str]:
        return sorted(self.gates)

    def total_gate_count(self, maneuvers: Optional[List[str]] = None) -> int:
        """How many (maneuver, metric) decisions a suite makes.

        This is the multiplicity the family-wise error rate has to be split
        across, and it is easy to underestimate: five maneuvers with four gates
        each is twenty simultaneous tests, not four.
        """
        names = maneuvers if maneuvers is not None else (self.gated_maneuvers or [None])
        return sum(max(1, len(self.limits_for(m))) for m in names)


@dataclass
class RunnerConfig:
    """Execution policy for the automated test runner."""

    results_dir: str = "results"
    settle_time_s: float = 0.7      # quiet period before a run starts recording
    post_run_hold_s: float = 1.5    # keep watching after the command stops
    max_run_duration_s: float = 90.0
    return_to_start: bool = True
    abort_on_marker_loss_s: float = 1.0
    # How far off its mark the robot may sit before the run is flagged. This is
    # advisory, not a void: the metrics rebuild the reference from the measured
    # start pose, so a small placement error costs nothing. What voids a run is
    # the maneuver no longer fitting inside the camera footprint from there.
    placement_tolerance_cm: float = 10.0
    seed: Optional[int] = None


@dataclass
class Config:
    """Top-level configuration object handed to every subsystem."""

    robot: RobotConfig = field(default_factory=RobotConfig)
    odometry: OdometryConfig = field(default_factory=OdometryConfig)
    camera: CameraConfig = field(default_factory=CameraConfig)
    marker: MarkerConfig = field(default_factory=MarkerConfig)
    oracle: OracleConfig = field(default_factory=OracleConfig)
    stereo: StereoConfig = field(default_factory=StereoConfig)
    fault: FaultConfig = field(default_factory=FaultConfig)
    acceptance: AcceptanceConfig = field(default_factory=AcceptanceConfig)
    runner: RunnerConfig = field(default_factory=RunnerConfig)
    build_id: str = "dev"

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "Config":
        data = dict(data or {})
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(data) - known)
        if unknown:
            raise ValueError(f"Config: unknown top-level sections {unknown}")
        return cls(
            robot=_build(RobotConfig, data.get("robot")),
            odometry=_build(OdometryConfig, data.get("odometry")),
            camera=_build(CameraConfig, data.get("camera")),
            marker=_build(MarkerConfig, data.get("marker")),
            oracle=_build(OracleConfig, data.get("oracle")),
            stereo=_build(StereoConfig, data.get("stereo")),
            fault=_build(FaultConfig, data.get("fault")),
            acceptance=AcceptanceConfig.from_dict(data.get("acceptance")),
            runner=_build(RunnerConfig, data.get("runner")),
            build_id=data.get("build_id", "dev"),
        )

    @classmethod
    def load(cls, path=None, overrides: Optional[List[str]] = None) -> "Config":
        """Load defaults, merge a user file over them, then apply CLI overrides."""
        data: Dict[str, Any] = {}
        if DEFAULT_CONFIG.exists():
            data = load_mapping(DEFAULT_CONFIG)
        if path is not None:
            user_path = Path(path)
            if not user_path.exists():
                candidate = CONFIG_DIR / str(path)
                if candidate.exists():
                    user_path = candidate
                else:
                    raise FileNotFoundError(f"config not found: {path}")
            if user_path.resolve() != DEFAULT_CONFIG.resolve():
                data = deep_merge(data, load_mapping(user_path))
        if overrides:
            data = apply_overrides(data, overrides)
        return cls.from_dict(data)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["camera"]["dist"] = list(self.camera.dist)
        return d

    def save(self, path) -> Path:
        return dump_mapping(self.to_dict(), path)

    def with_fault(self, **kwargs) -> "Config":
        """Return a copy with fault parameters replaced - used by the studies."""
        clone = copy.deepcopy(self)
        for key, value in kwargs.items():
            if not hasattr(clone.fault, key):
                raise ValueError(f"unknown fault parameter {key!r}")
            setattr(clone.fault, key, value)
        return clone
