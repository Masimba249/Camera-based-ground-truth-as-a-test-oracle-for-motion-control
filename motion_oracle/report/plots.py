"""Figures for the release report.

Deliberately plain: one idea per figure, axes labelled with units, and no
colour used as the only carrier of meaning. These end up in a release record
that somebody has to read six months later, possibly printed.

A consistent colour role is used throughout:

commanded  grey dashed     what the robot was told to do
odometry   orange          what the robot believes it did
camera     blue            what the oracle measured - the trusted track
truth      green dotted    simulation only
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np

import matplotlib
matplotlib.use("Agg")           # must precede the pyplot import: no display
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

COLOURS = {
    "commanded": "#8a8f98",
    "odometry": "#e07b39",
    "camera": "#1f6fb4",
    "truth": "#2e8b57",
    "limit": "#c0392b",
    "accept": "#2e8b57",
    "reject": "#c0392b",
    "band": "#1f6fb4",
}
_STYLE = {
    "figure.dpi": 110,
    "savefig.dpi": 140,
    "font.size": 9,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "figure.autolayout": True,
}


def _new(figsize=(7.0, 4.2)) -> Tuple[Figure, plt.Axes]:
    with plt.rc_context(_STYLE):
        fig, ax = plt.subplots(figsize=figsize)
    return fig, ax


def _save(fig: Figure, path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


# ------------------------------------------------------------- trajectories

def _figure_size_for(record, base: float = 6.6) -> Tuple[float, float]:
    """Pick a figure shape matching the data, so equal aspect does not waste it.

    Trajectory plots must use an equal aspect ratio - a square that renders as a
    rectangle is worse than no plot. But a 1 m straight line in a square figure
    leaves nine tenths of the frame empty, so the *figure* is shaped to the data
    instead of the axes being stretched to the figure.
    """
    spans = []
    for name in ("commanded", "camera", "truth"):
        traj = getattr(record, name, None)
        if traj is not None and len(traj) > 1:
            spans.append((float(traj.x.max() - traj.x.min()),
                          float(traj.y.max() - traj.y.min())))
    if not spans:
        return (base, base)
    dx = max(s[0] for s in spans) + 20.0
    dy = max(s[1] for s in spans) + 20.0
    ratio = float(np.clip(dx / max(dy, 1e-6), 0.45, 2.2))
    if ratio >= 1.0:
        return (base, base / ratio + 0.6)
    return (base * ratio + 0.6, base)


def plot_trajectories(record, path, title: Optional[str] = None) -> Path:
    """Overlay the commanded, odometry and camera tracks in the floor plane.

    Odometry is drawn in its own start frame mapped onto the camera's start
    pose, because the two frames have no common origin and overlaying them raw
    would show a meaningless offset rather than the disagreement that matters.
    """
    fig, ax = _new(_figure_size_for(record))
    for name in ("commanded", "truth", "odometry", "camera"):
        traj = getattr(record, name, None)
        if traj is None or len(traj) < 2:
            continue
        t = traj
        if name == "odometry" and record.camera is not None and len(record.camera) > 1:
            from ..geometry import se2_compose, se2_inverse
            cam0 = record.camera.start
            odo0 = t.start
            t = t.transformed(se2_compose(cam0.as_tuple(),
                                          se2_inverse(*odo0.as_tuple())))
        style = {"commanded": dict(ls="--", lw=1.6), "truth": dict(ls=":", lw=1.4),
                 "odometry": dict(lw=1.4), "camera": dict(lw=1.8)}[name]
        label = name if name != "odometry" else "odometry (start-aligned)"
        ax.plot(t.x, t.y, color=COLOURS[name], label=label, **style)

    cam = record.camera
    if cam is not None and len(cam):
        ax.plot(cam.x[0], cam.y[0], "o", color=COLOURS["camera"], ms=7, label="start")
        ax.plot(cam.x[-1], cam.y[-1], "s", color=COLOURS["camera"], ms=7, label="end")
        _draw_heading(ax, cam.x[-1], cam.y[-1], cam.theta[-1], COLOURS["camera"])

    ax.set_xlabel("x (cm)")
    ax.set_ylabel("y (cm)")
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_title(title or f"{record.maneuver} - {record.run_id}")
    ax.legend(loc="best", fontsize=8)
    return _save(fig, path)


def _draw_heading(ax, x, y, theta, colour, length=8.0):
    ax.arrow(float(x), float(y), length * math.cos(theta), length * math.sin(theta),
             head_width=2.5, head_length=3.0, fc=colour, ec=colour, alpha=0.8,
             length_includes_head=True)


def plot_error_timeseries(record, maneuver, path) -> Path:
    """Position and heading error against time, camera versus commanded."""
    from ..metrics.alignment import align_trajectories, heading_errors, position_errors

    cam = record.camera
    ref = record.commanded
    if cam is None or ref is None or len(cam) < 3 or len(ref) < 3:
        raise ValueError("need both a camera and a commanded track to plot errors")
    align = align_trajectories(ref, cam, mode="none", sync_clocks=False)
    t = align.times - align.times[0]

    with plt.rc_context(_STYLE):
        fig, axes = plt.subplots(2, 1, figsize=(7.2, 5.2), sharex=True)
    axes[0].plot(t, position_errors(align), color=COLOURS["camera"], lw=1.4)
    axes[0].set_ylabel("position error (cm)")
    axes[1].plot(t, np.degrees(heading_errors(align)), color=COLOURS["camera"], lw=1.4)
    axes[1].set_ylabel("heading error (deg)")
    axes[1].set_xlabel("time since start of motion (s)")

    stop_t = record.config.get("stop_command_t")
    motion_t = record.config.get("motion_start_t")
    if stop_t is not None and motion_t is not None:
        for ax in axes:
            ax.axvline(float(stop_t) - float(motion_t), color=COLOURS["limit"],
                       ls=":", lw=1.2)
        axes[0].text(float(stop_t) - float(motion_t), axes[0].get_ylim()[1] * 0.95,
                     " stop command", color=COLOURS["limit"], fontsize=8, va="top")
    axes[0].set_title(f"{record.maneuver} - {record.run_id}: error against commanded")
    return _save(fig, path)


# ---------------------------------------------------------------- statistics

def plot_metric_distribution(values: Sequence[float], metric: str, path,
                             limit: Optional[float] = None,
                             indifference: Optional[float] = None,
                             unit: str = "", ci: Optional[Tuple[float, float]] = None,
                             title: Optional[str] = None) -> Path:
    """Run-by-run values with the spec limit, the indifference zone and a CI."""
    v = np.asarray([x for x in values if math.isfinite(x)], dtype=float)
    fig, ax = _new((7.0, 3.8))
    if v.size:
        runs = np.arange(1, v.size + 1)
        ax.plot(runs, v, "o-", color=COLOURS["camera"], ms=4, lw=1.0, label="run value")
        ax.axhline(float(v.mean()), color=COLOURS["camera"], ls="--", lw=1.0,
                   label=f"mean {v.mean():.3g}")
        if ci is not None and all(math.isfinite(c) for c in ci):
            ax.axhspan(ci[0], ci[1], color=COLOURS["band"], alpha=0.12,
                       label="95% CI on the mean")
    if limit is not None:
        ax.axhline(limit, color=COLOURS["limit"], lw=1.6, label=f"limit {limit:g}")
        if indifference:
            ax.axhspan(limit - indifference, limit, color=COLOURS["limit"], alpha=0.10,
                       label="indifference zone")
    ax.set_xlabel("run")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_ylabel(f"{metric}" + (f" ({unit})" if unit else ""))
    ax.set_title(title or metric)
    ax.legend(loc="best", fontsize=8)
    return _save(fig, path)


def plot_sprt_path(sprt_result, path, metric: str = "", unit: str = "") -> Path:
    """The accumulated log-likelihood ratio against run number, with boundaries.

    The picture that makes a sequential test explainable: the walk starts at
    zero and the run stops the first time it leaves the corridor.
    """
    llr = np.asarray(sprt_result.llr_path, dtype=float)
    n = np.arange(1, len(llr) + 1)
    b = sprt_result.boundaries
    fig, ax = _new((7.0, 4.0))
    ax.axhline(b.upper, color=COLOURS["reject"], lw=1.5,
               label=f"reject boundary ({b.upper:+.2f})")
    ax.axhline(b.lower, color=COLOURS["accept"], lw=1.5,
               label=f"accept boundary ({b.lower:+.2f})")
    ax.axhspan(b.lower, b.upper, color="#cccccc", alpha=0.18, label="keep testing")
    ax.plot(n, llr, "o-", color="#222222", ms=4, lw=1.2, label="log-likelihood ratio")
    if len(n):
        final = COLOURS["accept"] if sprt_result.accepted else (
            COLOURS["reject"] if sprt_result.rejected else "#888888")
        ax.plot(n[-1], llr[-1], "o", ms=10, mfc="none", mec=final, mew=2.0)
        ax.annotate(sprt_result.decision.value.upper(), (n[-1], llr[-1]),
                    textcoords="offset points", xytext=(8, 8), color=final,
                    fontweight="bold", fontsize=9)
    ax.set_xlabel("run number")
    ax.set_ylabel("cumulative log-likelihood ratio")
    ax.set_title(f"Sequential test{' - ' + metric if metric else ''} "
                 f"(stopped after {sprt_result.n} runs)")
    # Runs are counted, so fractional ticks are meaningless.
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.legend(loc="best", fontsize=8)
    return _save(fig, path)


def plot_operating_characteristic(comparison, path, unit: str = "") -> Path:
    """P(accept) and expected run count against the true mean, with the fixed-n line."""
    oc = comparison.oc
    with plt.rc_context(_STYLE):
        fig, axes = plt.subplots(2, 1, figsize=(7.2, 6.0), sharex=True)

    axes[0].plot(oc.mu_values, oc.p_accept, "o-", color=COLOURS["camera"], ms=4)
    axes[0].axvline(comparison.mu0, color=COLOURS["accept"], ls="--", lw=1.2,
                    label=f"mu0 (good) = {comparison.mu0:g}")
    axes[0].axvline(comparison.mu1, color=COLOURS["reject"], ls="--", lw=1.2,
                    label=f"mu1 (bad) = {comparison.mu1:g}")
    axes[0].axhline(1 - comparison.alpha, color=COLOURS["accept"], ls=":", lw=1.0)
    axes[0].axhline(comparison.beta, color=COLOURS["reject"], ls=":", lw=1.0)
    axes[0].set_ylabel("P(accept)")
    axes[0].set_ylim(-0.03, 1.03)
    axes[0].set_title(f"Operating characteristic "
                      f"(realised alpha={comparison.realised_alpha:.3f}, "
                      f"beta={comparison.realised_beta:.3f})")
    axes[0].legend(loc="best", fontsize=8)

    axes[1].plot(oc.mu_values, oc.mean_n, "o-", color=COLOURS["camera"], ms=4,
                 label="SPRT mean runs")
    axes[1].plot(oc.mu_values, oc.p95_n, ":", color=COLOURS["camera"], lw=1.2,
                 label="SPRT 95th percentile")
    axes[1].axhline(comparison.fixed_n, color=COLOURS["limit"], lw=1.6,
                    label=f"fixed-n test = {comparison.fixed_n} runs")
    axes[1].set_xlabel("true mean" + (f" ({unit})" if unit else ""))
    axes[1].set_ylabel("runs required")
    axes[1].legend(loc="best", fontsize=8)
    return _save(fig, path)


def plot_sensitivity(effects: Sequence[float], detection: Sequence[float], path,
                     target_power: float = 0.90, unit: str = "",
                     xlabel: str = "injected regression",
                     smallest: Optional[float] = None,
                     title: Optional[str] = None) -> Path:
    """Detection probability against regression magnitude - the sensitivity curve."""
    fig, ax = _new((7.0, 4.2))
    ax.plot(effects, detection, "o-", color=COLOURS["camera"], ms=5)
    ax.axhline(target_power, color=COLOURS["limit"], ls="--", lw=1.2,
               label=f"target power {target_power:.0%}")
    if smallest is not None and math.isfinite(smallest):
        ax.axvline(smallest, color=COLOURS["accept"], ls=":", lw=1.4,
                   label=f"smallest detectable = {smallest:.3g}{unit}")
    ax.set_xlabel(xlabel + (f" ({unit})" if unit else ""))
    ax.set_ylabel("P(detect)")
    ax.set_ylim(-0.03, 1.03)
    ax.set_title(title or "Regression sensitivity")
    ax.legend(loc="best", fontsize=8)
    return _save(fig, path)


def plot_oracle_accuracy(reference_cm: Sequence[float], measured_cm: Sequence[float],
                         path, label: str = "tape measure",
                         title: Optional[str] = None) -> Path:
    """Bland-Altman agreement plot: difference against mean, with limits of agreement.

    Preferred over a correlation plot, which would look excellent even with a
    large constant offset. What matters for an oracle is bias and spread, and
    this shows both directly.
    """
    ref = np.asarray(reference_cm, dtype=float)
    mea = np.asarray(measured_cm, dtype=float)
    ok = np.isfinite(ref) & np.isfinite(mea)
    ref, mea = ref[ok], mea[ok]
    diff = mea - ref
    avg = 0.5 * (mea + ref)
    bias = float(np.mean(diff)) if diff.size else float("nan")
    sd = float(np.std(diff, ddof=1)) if diff.size > 1 else float("nan")

    fig, ax = _new((7.0, 4.2))
    ax.plot(avg, diff, "o", color=COLOURS["camera"], ms=5)
    ax.axhline(bias, color=COLOURS["camera"], lw=1.4, label=f"bias {bias:+.3f} cm")
    if math.isfinite(sd):
        ax.axhline(bias + 1.96 * sd, color=COLOURS["limit"], ls="--", lw=1.1,
                   label=f"95% limits of agreement +/-{1.96 * sd:.3f} cm")
        ax.axhline(bias - 1.96 * sd, color=COLOURS["limit"], ls="--", lw=1.1)
    ax.axhline(0.0, color="#000000", lw=0.8, alpha=0.4)
    ax.set_xlabel(f"mean of oracle and {label} (cm)")
    ax.set_ylabel(f"oracle - {label} (cm)")
    ax.set_title(title or f"Oracle agreement with {label}")
    ax.legend(loc="best", fontsize=8)
    return _save(fig, path)


def save_all_run_plots(record, maneuver, out_dir) -> List[Path]:
    """Trajectory and error plots for one run."""
    out_dir = Path(out_dir)
    paths = [plot_trajectories(record, out_dir / f"{record.run_id}-trajectory.png")]
    try:
        paths.append(plot_error_timeseries(record, maneuver,
                                           out_dir / f"{record.run_id}-error.png"))
    except ValueError:
        pass
    return paths
