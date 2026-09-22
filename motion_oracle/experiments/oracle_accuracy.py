"""Study 1 - how accurate is the oracle?

Everything else in this project rests on the camera being right, so it is
measured rather than assumed. Four parts, each answering a different objection:

**A. Static accuracy against known positions.** Put the robot at surveyed marks
and compare. In simulation the mark is exact; on hardware it is a tape measure,
and the same analysis code reads a CSV of measured positions. Reported as bias
and RMS with a Bland-Altman plot, not a correlation - a correlation coefficient
is near 1.0 even with a 5 cm constant offset, which is exactly the failure a
measurement reference must not have.

**B. Calibration error budget.** The honest limit on a real rig is not sensor
noise, it is how well the camera pose is known. This part perturbs the oracle's
believed ground plane - mounting height, tilt, marker height - away from the one
used to render, and reports the resulting position error per unit of
mis-calibration. That gives a defensible accuracy budget instead of a single
optimistic number.

**C. Mode agreement.** The plane-constrained and free-PnP modes are run on
identical frames. They share the calibration but nothing else, so a disagreement
between them is evidence of a geometric problem that neither would reveal alone.

**D. Dynamic accuracy.** Static accuracy is the easy case. This part measures
the oracle against truth *while the robot moves*, which folds in motion blur,
exposure timing and latency compensation.
"""

from __future__ import annotations

import copy
import csv
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..config import Config
from ..geometry import angle_diff
from ..maneuvers.library import get_maneuver
from ..sim.synthetic_camera import SyntheticOverheadCamera
from ..stats.intervals import mean_ci_t
from ..vision.ground_plane import GroundPlane
from ..vision.oracle import OverheadOracle
from .common import run_batch


@dataclass
class AccuracySample:
    """One comparison of an oracle measurement against a known position."""

    true_x: float
    true_y: float
    true_theta: float
    measured_x: float
    measured_y: float
    measured_theta: float

    @property
    def error_x(self) -> float:
        return self.measured_x - self.true_x

    @property
    def error_y(self) -> float:
        return self.measured_y - self.true_y

    @property
    def error_r(self) -> float:
        return float(math.hypot(self.error_x, self.error_y))

    @property
    def error_theta_deg(self) -> float:
        return float(math.degrees(angle_diff(self.measured_theta, self.true_theta)))

    @property
    def radius_cm(self) -> float:
        """Distance from the optical axis - errors grow with it."""
        return float(math.hypot(self.true_x, self.true_y))


@dataclass
class OracleAccuracyReport:
    """Results of the whole oracle-validation study."""

    static: Dict[str, object] = field(default_factory=dict)
    calibration_budget: List[Dict[str, object]] = field(default_factory=list)
    mode_agreement: Dict[str, object] = field(default_factory=dict)
    dynamic: Dict[str, object] = field(default_factory=dict)
    samples: List[AccuracySample] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)

    def summary(self) -> str:
        lines = ["Oracle accuracy study", "=" * 60]
        s = self.static
        if s:
            lines += [
                "A. Static accuracy against known positions",
                f"   points        : {s.get('n', 0)}",
                f"   bias          : {s.get('bias_x_cm', float('nan')):+.4f}, "
                f"{s.get('bias_y_cm', float('nan')):+.4f} cm",
                f"   RMS error     : {s.get('rms_cm', float('nan')):.4f} cm",
                f"   max error     : {s.get('max_cm', float('nan')):.4f} cm",
                f"   95th pct      : {s.get('p95_cm', float('nan')):.4f} cm",
                "   heading RMS   : "
                f"{s.get('heading_rms_deg', float('nan')):.4f} deg",
                "   error vs radius: "
                f"{s.get('slope_cm_per_m', float('nan')):.4f} cm per metre off axis",
            ]
        if self.calibration_budget:
            lines += ["", "B. Calibration error budget (added position error)"]
            for row in self.calibration_budget:
                lines.append(f"   {row['perturbation']:<34} "
                             f"RMS {row['rms_cm']:.3f} cm, max {row['max_cm']:.3f} cm")
        if self.mode_agreement:
            m = self.mode_agreement
            nan = float("nan")
            lines += ["", "C. Agreement between measurement modes",
                      "   plane-constrained RMS : "
                      f"{m.get('homography_rms_cm', nan):.4f} cm",
                      f"   free PnP RMS          : {m.get('pnp_rms_cm', nan):.4f} cm",
                      "   mode disagreement RMS : "
                      f"{m.get('disagreement_rms_cm', nan):.4f} cm"]
        if self.dynamic:
            d = self.dynamic
            lines += ["",
                      "D. Dynamic accuracy (oracle vs truth while moving)",
                      f"   runs          : {d.get('n_runs', 0)}",
                      f"   RMS error     : {d.get('rms_cm', float('nan')):.4f} cm",
                      f"   max error     : {d.get('max_cm', float('nan')):.4f} cm",
                      f"   heading RMS   : {d.get('heading_rms_deg', float('nan')):.4f} deg"]
        lines += [""] + [f"note: {n}" for n in self.notes]
        return "\n".join(lines)

    def to_dict(self) -> Dict[str, object]:
        return {"static": self.static, "calibration_budget": self.calibration_budget,
                "mode_agreement": self.mode_agreement, "dynamic": self.dynamic,
                "notes": self.notes,
                "samples": [{"true_x": s.true_x, "true_y": s.true_y,
                             "true_theta": s.true_theta, "measured_x": s.measured_x,
                             "measured_y": s.measured_y,
                             "measured_theta": s.measured_theta}
                            for s in self.samples]}


# ------------------------------------------------------------------ helpers

def _grid_poses(config: Config, nx: int = 7, ny: int = 5,
                margin: float = 0.80) -> List[Tuple[float, float, float]]:
    """A grid of test positions spanning the usable field of view."""
    plane = GroundPlane.from_config(config.camera)
    corners = np.array([[0, 0], [config.camera.width - 1, 0],
                        [config.camera.width - 1, config.camera.height - 1],
                        [0, config.camera.height - 1]], dtype=float)
    pts = plane.pixel_to_plane(corners, z_cm=config.marker.height_cm)
    xy = pts[np.isfinite(pts).all(axis=1)][:, :2]
    cx, cy = xy[:, 0].mean(), xy[:, 1].mean()
    hx = margin * 0.5 * (xy[:, 0].max() - xy[:, 0].min())
    hy = margin * 0.5 * (xy[:, 1].max() - xy[:, 1].min())
    poses = []
    for i, x in enumerate(np.linspace(cx - hx, cx + hx, nx)):
        for j, y in enumerate(np.linspace(cy - hy, cy + hy, ny)):
            # Vary heading across the grid so heading accuracy is exercised too.
            theta = (i * ny + j) * (2 * math.pi / (nx * ny))
            poses.append((float(x), float(y), float(theta)))
    return poses


def measure_static(config: Config, poses: Sequence[Tuple[float, float, float]],
                   oracle_plane: Optional[GroundPlane] = None,
                   true_plane: Optional[GroundPlane] = None,
                   repeats: int = 1, seed: int = 4242,
                   oracle_cfg=None) -> List[AccuracySample]:
    """Render the marker at each pose and measure it back."""
    rng = np.random.default_rng(seed)
    truth = true_plane or GroundPlane.from_config(config.camera)
    believed = oracle_plane or GroundPlane.from_config(config.camera)
    camera = SyntheticOverheadCamera(config.camera, config.marker,
                                     ground_plane=truth, rng=rng)
    out: List[AccuracySample] = []
    for pose in poses:
        for _ in range(max(1, repeats)):
            oracle = OverheadOracle(believed, config.marker,
                                    oracle_cfg or config.oracle, config.camera)
            stamp, frame = camera.render(pose, 0.0, allow_dropout=False)
            if frame is None:
                continue
            sample = oracle.measure(frame, stamp)
            if not sample.valid or sample.pose is None:
                continue
            out.append(AccuracySample(pose[0], pose[1], pose[2],
                                      sample.pose.x, sample.pose.y, sample.pose.theta))
    return out


def summarise_samples(samples: Sequence[AccuracySample]) -> Dict[str, object]:
    """Bias, spread and the off-axis trend of a set of accuracy samples."""
    if not samples:
        return {"n": 0}
    ex = np.array([s.error_x for s in samples])
    ey = np.array([s.error_y for s in samples])
    er = np.array([s.error_r for s in samples])
    eh = np.array([s.error_theta_deg for s in samples])
    radius = np.array([s.radius_cm for s in samples])

    slope = float("nan")
    if len(samples) >= 3 and float(np.std(radius)) > 1e-6:
        # Error against off-axis distance, in cm per metre - the number that
        # says whether the calibration is good across the whole arena or only
        # near the middle.
        slope = float(np.polyfit(radius / 100.0, er, 1)[0])

    ci = mean_ci_t(er)
    return {
        "n": int(len(samples)),
        "bias_x_cm": float(ex.mean()), "bias_y_cm": float(ey.mean()),
        "rms_cm": float(np.sqrt(np.mean(er ** 2))),
        "mean_cm": float(er.mean()),
        "sd_cm": float(er.std(ddof=1)) if len(er) > 1 else float("nan"),
        "max_cm": float(er.max()), "p95_cm": float(np.percentile(er, 95)),
        "mean_ci_low_cm": ci.low, "mean_ci_high_cm": ci.high,
        "heading_bias_deg": float(eh.mean()),
        "heading_rms_deg": float(np.sqrt(np.mean(eh ** 2))),
        "heading_max_deg": float(np.abs(eh).max()),
        "slope_cm_per_m": slope,
    }


def load_tape_measure_csv(path) -> List[Tuple[float, float, float]]:
    """Read surveyed reference positions for a hardware accuracy check.

    Expected columns: ``x_cm, y_cm, theta_deg`` (theta optional). These are the
    marks the operator measured with a tape and placed the robot on.
    """
    out: List[Tuple[float, float, float]] = []
    with Path(path).open("r", newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            try:
                x = float(row["x_cm"])
                y = float(row["y_cm"])
            except (KeyError, TypeError, ValueError):
                continue
            theta = math.radians(float(row.get("theta_deg") or 0.0))
            out.append((x, y, theta))
    if not out:
        raise ValueError(f"no usable rows in {path}; expected columns x_cm, y_cm[, theta_deg]")
    return out


# -------------------------------------------------------------------- study

def run_oracle_accuracy(config: Config, nx: int = 7, ny: int = 5, repeats: int = 3,
                        dynamic_runs: int = 3, seed: int = 4242,
                        reference_csv: Optional[str] = None,
                        include_calibration_budget: bool = True,
                        log=None) -> OracleAccuracyReport:
    """Run the full oracle-validation study."""
    log = log or (lambda msg: None)
    report = OracleAccuracyReport()

    # ---- A. static accuracy -------------------------------------------
    if reference_csv:
        poses = load_tape_measure_csv(reference_csv)
        report.notes.append(f"static reference positions read from {reference_csv}")
    else:
        poses = _grid_poses(config, nx, ny)
        report.notes.append(
            f"static reference positions are an {nx}x{ny} grid over 80 % of the "
            "field of view; on hardware, pass --reference-csv with tape-measured marks")
    log(f"A. static accuracy: {len(poses)} positions x {repeats} repeats")
    samples = measure_static(config, poses, repeats=repeats, seed=seed)
    report.samples = samples
    report.static = summarise_samples(samples)

    # ---- B. calibration error budget -----------------------------------
    if include_calibration_budget:
        log("B. calibration error budget")
        report.calibration_budget = _calibration_budget(config, poses, seed)

    # ---- C. mode agreement ---------------------------------------------
    log("C. measurement-mode agreement")
    report.mode_agreement = _mode_agreement(config, poses, seed)

    # ---- D. dynamic accuracy -------------------------------------------
    if dynamic_runs > 0:
        log(f"D. dynamic accuracy: {dynamic_runs} runs of figure_eight")
        batch = run_batch(config, get_maneuver("figure_eight"), dynamic_runs,
                          label="oracle-dynamic", seed0=seed,
                          metrics=("oracle_error_rmse_cm", "oracle_error_max_cm",
                                   "oracle_heading_rmse_deg", "oracle_yield"))
        report.dynamic = {
            "n_runs": batch.n_valid,
            "rms_cm": batch.mean("oracle_error_rmse_cm"),
            "max_cm": float(batch.series("oracle_error_max_cm").max())
            if batch.series("oracle_error_max_cm").size else float("nan"),
            "heading_rms_deg": batch.mean("oracle_heading_rmse_deg"),
            "yield": batch.mean("oracle_yield"),
        }
    return report


def _perturbed_plane(config: Config, *, height_cm: float = 0.0,
                     tilt_deg: float = 0.0, yaw_deg: float = 0.0,
                     focal_pct: float = 0.0) -> GroundPlane:
    """The ground plane the oracle would believe in given a calibration error."""
    cam = copy.deepcopy(config.camera)
    cam.height_cm += height_cm
    cam.tilt_x_deg += tilt_deg
    cam.yaw_deg += yaw_deg
    cam.fx *= (1.0 + focal_pct / 100.0)
    cam.fy *= (1.0 + focal_pct / 100.0)
    return GroundPlane.from_config(cam)


def _calibration_budget(config: Config, poses, seed: int) -> List[Dict[str, object]]:
    """How much position error each realistic calibration error contributes."""
    cases = [
        ("mounting height off by 1 cm", dict(height_cm=1.0), None),
        ("mounting height off by 5 cm", dict(height_cm=5.0), None),
        ("tilt off by 0.5 deg", dict(tilt_deg=0.5), None),
        ("tilt off by 2.0 deg", dict(tilt_deg=2.0), None),
        ("focal length off by 1 %", dict(focal_pct=1.0), None),
        ("marker height off by 1 cm", {}, 1.0),
        ("marker height off by 3 cm", {}, 3.0),
    ]
    truth = GroundPlane.from_config(config.camera)
    out: List[Dict[str, object]] = []
    for label, plane_kwargs, marker_error in cases:
        # The renderer always uses the true geometry; only the oracle's belief
        # is perturbed. That is what a real mis-calibration looks like.
        if marker_error:
            samples = _remeasure_with_marker_error(config, poses, marker_error,
                                                   truth, seed)
        else:
            samples = measure_static(config, poses,
                                     oracle_plane=_perturbed_plane(config, **plane_kwargs),
                                     true_plane=truth, repeats=1, seed=seed)
        stats = summarise_samples(samples)
        out.append({"perturbation": label, "rms_cm": stats.get("rms_cm", float("nan")),
                    "max_cm": stats.get("max_cm", float("nan")),
                    "bias_x_cm": stats.get("bias_x_cm", float("nan")),
                    "bias_y_cm": stats.get("bias_y_cm", float("nan")),
                    "slope_cm_per_m": stats.get("slope_cm_per_m", float("nan"))})
    return out


def _remeasure_with_marker_error(config: Config, poses, error_cm: float,
                                 truth: GroundPlane, seed: int) -> List[AccuracySample]:
    """Render at the true marker height but measure assuming a wrong one."""
    rng = np.random.default_rng(seed)
    camera = SyntheticOverheadCamera(config.camera, config.marker,
                                     ground_plane=truth, rng=rng)
    wrong = copy.deepcopy(config.marker)
    wrong.height_cm += error_cm
    believed = GroundPlane.from_config(config.camera)
    out: List[AccuracySample] = []
    for pose in poses:
        oracle = OverheadOracle(believed, wrong, config.oracle, config.camera)
        stamp, frame = camera.render(pose, 0.0, allow_dropout=False)
        if frame is None:
            continue
        s = oracle.measure(frame, stamp)
        if s.valid and s.pose is not None:
            out.append(AccuracySample(pose[0], pose[1], pose[2],
                                      s.pose.x, s.pose.y, s.pose.theta))
    return out


def _mode_agreement(config: Config, poses, seed: int) -> Dict[str, object]:
    """Compare the plane-constrained and free-PnP modes on identical frames."""
    results: Dict[str, List[AccuracySample]] = {}
    for mode in ("homography", "pnp"):
        cfg = copy.deepcopy(config.oracle)
        cfg.mode = mode
        results[mode] = measure_static(config, poses, repeats=1, seed=seed,
                                       oracle_cfg=cfg)
    h = summarise_samples(results["homography"])
    p = summarise_samples(results["pnp"])

    # Pair the two modes by position so the disagreement is like-for-like.
    disagreement = float("nan")
    if len(results["homography"]) == len(results["pnp"]):
        dx = np.array([a.measured_x - b.measured_x
                       for a, b in zip(results["homography"], results["pnp"])])
        dy = np.array([a.measured_y - b.measured_y
                       for a, b in zip(results["homography"], results["pnp"])])
        disagreement = float(np.sqrt(np.mean(dx ** 2 + dy ** 2)))
    return {"homography_rms_cm": h.get("rms_cm", float("nan")),
            "homography_max_cm": h.get("max_cm", float("nan")),
            "pnp_rms_cm": p.get("rms_cm", float("nan")),
            "pnp_max_cm": p.get("max_cm", float("nan")),
            "disagreement_rms_cm": disagreement,
            "n": min(len(results["homography"]), len(results["pnp"]))}
