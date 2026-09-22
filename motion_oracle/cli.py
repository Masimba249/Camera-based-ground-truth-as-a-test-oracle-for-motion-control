"""Command line interface.

Everything the project does is reachable from here, grouped by what a user is
actually trying to do:

    set up      make-marker, make-board, calibrate-intrinsics,
                calibrate-ground-plane, check
    test        run, analyze, decide, gate
    evaluate    experiment oracle-accuracy | sensitivity | sprt-vs-fixed
    inspect     maneuvers, config, backends, demo

``gate`` is the one a CI job calls: it runs the suite, decides, writes the
report and the JUnit XML, and sets the exit code. Everything else exists so that
a person can understand or reproduce what ``gate`` did.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import __version__
from .config import Config

EXIT_OK = 0
EXIT_FAIL = 1        # the build was rejected
EXIT_ERROR = 2       # the tooling or the rig failed
EXIT_INCONCLUSIVE = 3


# --------------------------------------------------------------------- utils

def _log(quiet: bool = False) -> Callable[[str], None]:
    def log(msg: str) -> None:
        if not quiet:
            print(msg, flush=True)
    return log


def _load_config(args) -> Config:
    overrides = list(getattr(args, "set", None) or [])
    for item in getattr(args, "fault", None) or []:
        overrides.append(f"fault.{item}")
    if getattr(args, "build_id", None):
        overrides.append(f"build_id={args.build_id}")
    return Config.load(getattr(args, "config", None), overrides)


def _build_oracle(config: Config, plane_file: Optional[str] = None):
    from .vision.ground_plane import GroundPlane
    from .vision.oracle import OverheadOracle
    plane = (GroundPlane.load(plane_file) if plane_file
             else GroundPlane.from_config(config.camera))
    return OverheadOracle(plane, config.marker, config.oracle, config.camera), plane


def _build_backend(config: Config, args):
    from .robot import make_backend
    kwargs: Dict[str, object] = {}
    name = getattr(args, "backend", "sim")
    if name == "sim":
        kwargs["seed"] = getattr(args, "seed", None)
    elif name == "serial":
        kwargs["port"] = getattr(args, "port", None)
        if getattr(args, "baud", None):
            kwargs["baud"] = args.baud
    elif name in ("ros2", "ros"):
        if getattr(args, "cmd_topic", None):
            kwargs["cmd_topic"] = args.cmd_topic
        if getattr(args, "odom_topic", None):
            kwargs["odom_topic"] = args.odom_topic
    return make_backend(name, config, **kwargs)


def _resolve_maneuvers(names: Optional[Sequence[str]]):
    from .maneuvers.library import resolve_suite
    return resolve_suite(names)


# ------------------------------------------------------------------- set up

def cmd_make_marker(args) -> int:
    import cv2
    from .vision.markers import generate_marker
    config = _load_config(args)
    marker_id = args.id if args.id is not None else config.marker.marker_id
    img = generate_marker(marker_id, side_px=args.size_px,
                          dictionary=args.dictionary or config.marker.dictionary,
                          border_px=max(1, args.size_px // 8))
    out = Path(args.output or f"marker_{marker_id}.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), img)
    size_cm = args.print_size_cm or config.marker.size_cm
    total_cm = size_cm * img.shape[0] / args.size_px
    print(f"wrote {out}")
    print(f"print it so the BLACK SQUARE measures exactly {size_cm:g} cm on a side")
    print(f"(the whole sheet including the white quiet zone is then "
          f"{total_cm:.2f} cm)")
    print("mount it flat and rigid - a marker that bows by 2 mm is a "
          "measurable heading error")
    return EXIT_OK


def cmd_make_board(args) -> int:
    import cv2
    from .vision.calibration import make_charuco_board
    board = make_charuco_board(args.squares_x, args.squares_y,
                               args.square_cm, args.marker_cm, args.dictionary)
    px_per_cm = args.dpi / 2.54
    w = int(round(args.squares_x * args.square_cm * px_per_cm))
    h = int(round(args.squares_y * args.square_cm * px_per_cm))
    img = board.generateImage((w, h))
    out = Path(args.output or "charuco_board.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), img)
    print(f"wrote {out} ({w}x{h} px at {args.dpi} dpi)")
    print(f"print at 100 % scale; each square must measure {args.square_cm:g} cm")
    print("verify with a ruler after printing - printer scaling is the single "
          "most common cause of a calibration that is confidently wrong")
    return EXIT_OK


def cmd_calibrate_intrinsics(args) -> int:
    from .vision.calibration import calibrate_intrinsics, make_charuco_board
    board = None
    chessboard = None
    if args.chessboard:
        cols, rows = (int(v) for v in args.chessboard.lower().split("x"))
        chessboard = (cols, rows)
    else:
        board = make_charuco_board(args.squares_x, args.squares_y,
                                   args.square_cm, args.marker_cm, args.dictionary)
    try:
        result = calibrate_intrinsics(args.images, board=board, chessboard=chessboard,
                                      square_cm=args.square_cm, min_views=args.min_views)
    except (FileNotFoundError, RuntimeError) as exc:
        print(f"calibration failed: {exc}", file=sys.stderr)
        return EXIT_ERROR

    print(result.summary())
    worst = sorted(zip(result.per_view_error_px, result.used_images), reverse=True)[:3]
    for err, name in worst:
        print(f"  worst view {err:.3f} px: {Path(name).name}")
    if result.rms > 1.0:
        print("WARNING: an RMS above ~1 px usually means blurred images, a "
              "mis-measured square size, or too little pose variety. "
              "Do not measure with this calibration.")
    out = Path(args.output or "calibration/intrinsics.yaml")
    result.save(out)
    result.intrinsics.save(out.with_name(out.stem + "_camera.yaml"))
    print(f"wrote {out}")
    return EXIT_OK


def cmd_calibrate_ground_plane(args) -> int:
    import cv2
    from .vision.calibration import CameraIntrinsics, make_charuco_board
    from .vision.ground_plane import GroundPlane
    config = _load_config(args)
    intrinsics = (CameraIntrinsics.load(args.intrinsics) if args.intrinsics
                  else CameraIntrinsics.from_config(config.camera))
    image = cv2.imread(str(args.image), cv2.IMREAD_GRAYSCALE)
    if image is None:
        print(f"cannot read {args.image}", file=sys.stderr)
        return EXIT_ERROR
    board = make_charuco_board(args.squares_x, args.squares_y,
                               args.square_cm, args.marker_cm, args.dictionary)
    try:
        plane = GroundPlane.from_board_image(image, board, intrinsics,
                                             board_origin_cm=(args.origin_x,
                                                              args.origin_y))
    except RuntimeError as exc:
        print(f"ground-plane calibration failed: {exc}", file=sys.stderr)
        return EXIT_ERROR

    print(f"camera position   : {np.round(plane.camera_position_cm, 2)} cm (floor frame)")
    print(f"mounting height   : {plane.height_cm:.2f} cm")
    print(f"optical axis tilt : {plane.optical_axis_tilt_deg():.3f} deg from vertical")
    print(f"scale at centre   : {plane.scale_cm_per_pixel():.4f} cm/px")
    if plane.fit:
        print(plane.fit.summary())
        if plane.fit.rms_cm > 0.3:
            print("WARNING: floor residuals above ~3 mm. Every position this "
                  "oracle reports inherits that error.")
    print()
    print("Accuracy note: a 0.5 deg error in the recovered tilt costs about "
          f"{plane.height_cm * math.tan(math.radians(0.5)):.1f} cm of position error "
          "at this mounting height. The tilt above is only as good as the board "
          "being genuinely flat on the floor.")
    out = Path(args.output or "calibration/ground_plane.yaml")
    plane.save(out)
    print(f"wrote {out}")
    return EXIT_OK


def cmd_check(args) -> int:
    """Self-test: can the oracle see and measure the marker right now?"""
    import cv2
    config = _load_config(args)
    oracle, plane = _build_oracle(config, args.plane)

    print(f"oracle            : {oracle.description}")
    print(f"mounting height   : {plane.height_cm:.1f} cm")
    print(f"optical axis tilt : {plane.optical_axis_tilt_deg():.2f} deg")
    print(f"scale at centre   : {plane.scale_cm_per_pixel(config.marker.height_cm):.4f} cm/px")
    corners = np.array([[0, 0], [config.camera.width - 1, 0],
                        [config.camera.width - 1, config.camera.height - 1],
                        [0, config.camera.height - 1]], dtype=float)
    pts = plane.pixel_to_plane(corners, z_cm=config.marker.height_cm)[:, :2]
    print(f"arena covered     : x [{pts[:, 0].min():.0f}, {pts[:, 0].max():.0f}] cm, "
          f"y [{pts[:, 1].min():.0f}, {pts[:, 1].max():.0f}] cm")

    if args.image:
        frame = cv2.imread(str(args.image), cv2.IMREAD_GRAYSCALE)
        if frame is None:
            print(f"cannot read {args.image}", file=sys.stderr)
            return EXIT_ERROR
    else:
        from .sim.synthetic_camera import SyntheticOverheadCamera
        cam = SyntheticOverheadCamera(config.camera, config.marker,
                                      rng=np.random.default_rng(0))
        pose = (args.at_x, args.at_y, math.radians(args.at_theta_deg))
        _, frame = cam.render(pose, 0.0, allow_dropout=False)
        print(f"\nno --image given, so a synthetic frame was rendered with the "
              f"marker at ({pose[0]:g}, {pose[1]:g}) cm, "
              f"{args.at_theta_deg:g} deg")

    sample = oracle.measure(frame, 0.0)
    print()
    if not sample.valid:
        print(f"MARKER NOT MEASURED: {sample.reason}")
        print("check: is marker id "
              f"{config.marker.marker_id} from {config.marker.dictionary} in view, "
              "lit evenly, and in focus?")
        return EXIT_FAIL
    print(f"measured pose     : x={sample.pose.x:.3f} cm, y={sample.pose.y:.3f} cm, "
          f"theta={math.degrees(sample.pose.theta):.3f} deg")
    print(f"1-sigma estimate  : {sample.sigma_cm:.4f} cm")
    if math.isfinite(sample.reprojection_px):
        print(f"reprojection      : {sample.reprojection_px:.3f} px")
    if not args.image:
        err = math.hypot(sample.pose.x - args.at_x, sample.pose.y - args.at_y)
        print(f"error vs truth    : {err:.4f} cm")
    if args.save_overlay:
        from .vision.markers import draw_detections
        overlay = draw_detections(frame, [sample.detection] if sample.detection else [],
                                  plane.intrinsics)
        cv2.imwrite(str(args.save_overlay), overlay)
        print(f"wrote overlay     : {args.save_overlay}")
    return EXIT_OK


# --------------------------------------------------------------------- test

def _sequential_stopper(config: Config, maneuver, metric_names: Sequence[str]):
    """Stop a run session once every gated metric has reached a verdict.

    This is what converts the statistics from an after-the-fact analysis into a
    saving of laboratory time. The session asks after each run; the answer is
    yes as soon as one metric rejects, or all of them accept.
    """
    from .stats.acceptance import evaluate_metric
    available = config.acceptance.limits_for(maneuver.name)
    limits = {m: available[m] for m in metric_names if m in available}
    if not limits:
        return None
    # Match the alpha split the final verdict will use - across every
    # (maneuver, metric) gate in the suite, not just this maneuver's - so that
    # stopping early cannot be more lenient than the report claims.
    alpha_each = config.acceptance.alpha / max(1, config.acceptance.total_gate_count())

    def stop_after(outcomes) -> bool:
        decisions = []
        for name, limit in limits.items():
            values = [o.metrics.values.get(name) for o in outcomes]
            values = [v for v in values if v is not None and math.isfinite(v)]
            if not values:
                return False
            verdict = evaluate_metric(name, values, limit, config.acceptance,
                                      alpha=alpha_each)
            if verdict.decision == "reject":
                return True
            decisions.append(verdict.decision)
        return all(d == "accept" for d in decisions)

    return stop_after


def _gated_metrics_for(config: Config, maneuver) -> List[str]:
    """The metrics gated for this maneuver."""
    return list(config.acceptance.limits_for(maneuver.name))


def _suite_series(store, config: Config, maneuver: Optional[str] = None):
    """``{maneuver: {metric: [values]}}`` for everything in a results session."""
    names = [maneuver] if maneuver else store.maneuvers()
    out: Dict[str, Dict[str, List[float]]] = {}
    for name in names:
        gated = config.acceptance.limits_for(name)
        series = {m: store.metric_series(m, maneuver=name) for m in gated}
        out[name] = {k: v for k, v in series.items() if v}
    return {k: v for k, v in out.items() if v}


def _runs_by_maneuver(store) -> Dict[str, int]:
    return {m: sum(1 for r in store.rows
                   if r.get("maneuver") == m and r.get("valid"))
            for m in store.maneuvers()}


def cmd_run(args) -> int:
    from .runner import ResultStore, RunSession, TestRunner
    from .robot.interface import BackendError

    config = _load_config(args)
    log = _log(args.quiet)
    maneuvers = _resolve_maneuvers(args.maneuvers)

    store = ResultStore(args.results_dir or config.runner.results_dir, args.session)
    store.write_session(config, config.build_id)
    # Hand the exact session back to the caller (cmd_gate) rather than making
    # it re-derive one from the directory listing.
    args._session_dir = store.path
    log(f"session      : {store.path}")
    log(f"build        : {config.build_id}")
    log(f"fault        : {config.fault.describe()}")
    log(f"maneuvers    : {', '.join(m.name for m in maneuvers)}")
    log(f"runs each    : up to {args.runs}"
        + ("  (sequential stopping enabled)" if args.sequential else "  (fixed count)"))
    log("")

    try:
        backend = _build_backend(config, args)
        backend.connect()
    except BackendError as exc:
        print(f"cannot reach the robot: {exc}", file=sys.stderr)
        return EXIT_ERROR

    oracle, _ = _build_oracle(config, args.plane)
    runner = TestRunner(config, backend, oracle, log=log)
    session = RunSession(runner, store, config.build_id, log=log)

    started = time.monotonic()
    try:
        for maneuver in maneuvers:
            log(f"{maneuver.summary()}")
            stop_after = (_sequential_stopper(config, maneuver,
                                              _gated_metrics_for(config, maneuver))
                          if args.sequential else None)
            results = session.run_many(maneuver, args.runs, stop_after=stop_after,
                                       seed0=args.seed)
            log(f"  -> {len(results)} valid runs\n")
    finally:
        backend.stop()
        backend.close()

    elapsed = time.monotonic() - started
    store.write_index()
    valid = sum(1 for o in session.outcomes if o.valid)
    log(f"{valid}/{len(session.outcomes)} runs valid in {elapsed:.1f} s")
    log(f"index: {store.path / 'index.csv'}")
    return EXIT_OK if valid else EXIT_ERROR


def cmd_decide(args) -> int:
    from .runner import ResultStore
    from .stats import evaluate_suite

    config = _load_config(args)
    store = ResultStore.load(args.session_dir)
    if not store.rows:
        print(f"no runs found in {args.session_dir}", file=sys.stderr)
        return EXIT_ERROR

    series = _suite_series(store, config, args.maneuver)
    if not series:
        print("no gated metrics found in this session", file=sys.stderr)
        return EXIT_ERROR
    build_id = args.build_id or (store.rows[0].get("build_id") or config.build_id)
    verdict = evaluate_suite(series, config.acceptance, str(build_id),
                             runs_by_maneuver=_runs_by_maneuver(store),
                             test_kind=args.test)
    print(verdict.summary())

    if args.json:
        Path(args.json).write_text(json.dumps(verdict.to_dict(), indent=2, default=str),
                                   encoding="utf-8")
        print(f"\nwrote {args.json}")
    if args.junit:
        from .report import write_junit
        write_junit(verdict, args.junit)
        print(f"wrote {args.junit}")
    return {"accept": EXIT_OK, "reject": EXIT_FAIL,
            "inconclusive": EXIT_INCONCLUSIVE}[verdict.decision]


def cmd_analyze(args) -> int:
    """Recompute metrics for stored runs - used after a metric definition changes."""
    from .maneuvers.library import get_maneuver
    from .metrics.trajectory import compute_metrics
    from .runner import ResultStore

    config = _load_config(args)
    store = ResultStore.load(args.session_dir)
    updated = 0
    for row in list(store.rows):
        record = store.load_record(str(row["run_id"]))
        try:
            maneuver = get_maneuver(record.maneuver)
        except KeyError:
            continue
        metrics = compute_metrics(record, maneuver, config=config)
        record.metrics = dict(metrics.values)
        record.valid = metrics.valid
        record.save(store.runs_dir)
        row.update(record.metrics)
        row["valid"] = int(metrics.valid)
        for key in record.metrics:
            if key not in store._metric_keys:
                store._metric_keys.append(key)
        updated += 1
    store.write_index()
    print(f"recomputed metrics for {updated} runs")
    print(f"index: {store.path / 'index.csv'}")
    return EXIT_OK


def cmd_gate(args) -> int:
    """Run the suite, decide, report - the single command a CI job calls."""
    config = _load_config(args)
    log = _log(args.quiet)
    started = time.monotonic()

    rc = cmd_run(args)
    if rc == EXIT_ERROR:
        return rc

    from .runner import ResultStore
    # cmd_run records the session it created. Guessing it from the directory
    # listing would silently pick up someone else's session the moment two runs
    # share a results directory.
    session_dir = getattr(args, "_session_dir", None)
    if session_dir is None:
        print("internal error: the run did not report a session directory",
              file=sys.stderr)
        return EXIT_ERROR
    store = ResultStore.load(session_dir)

    from .stats import evaluate_suite
    verdict = evaluate_suite(_suite_series(store, config), config.acceptance,
                             config.build_id,
                             runs_by_maneuver=_runs_by_maneuver(store))
    log("")
    print(verdict.summary())

    out_dir = Path(args.report_dir or (session_dir / "report"))
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_reports(config, store, verdict, out_dir,
                   duration_s=time.monotonic() - started, log=log)
    return {"accept": EXIT_OK, "reject": EXIT_FAIL,
            "inconclusive": EXIT_INCONCLUSIVE}[verdict.decision]


def _write_reports(config, store, verdict, out_dir: Path, duration_s: float = 0.0,
                   log=None) -> Dict[str, Path]:
    """Figures, HTML and JUnit for a finished session."""
    from .metrics.trajectory import METRIC_UNITS
    from .report import (build_report, plot_metric_distribution, plot_sprt_path,
                         plot_trajectories, write_junit)
    log = log or (lambda msg: None)
    out_dir = Path(out_dir)
    figures: List[Tuple[Path, str]] = []

    # One representative trajectory per maneuver.
    for maneuver in store.maneuvers():
        for row in store.rows:
            if row.get("maneuver") == maneuver and row.get("valid"):
                record = store.load_record(str(row["run_id"]))
                try:
                    path = plot_trajectories(
                        record, out_dir / f"traj-{maneuver}.png",
                        title=f"{maneuver}: commanded, odometry and oracle")
                    figures.append((path, f"{maneuver}: a representative run. The "
                                          "oracle track is the only one that is "
                                          "independent of the robot."))
                except Exception:
                    pass
                break

    for m in verdict.metrics:
        values = store.metric_series(m.metric, maneuver=m.maneuver or None)
        if not values:
            continue
        tag = f"{m.maneuver}-{m.metric}" if m.maneuver else m.metric
        label = f"{m.maneuver}/{m.metric}" if m.maneuver else m.metric
        unit = METRIC_UNITS.get(m.metric, m.limit.unit)
        ci = ((m.upper_bound.low, m.upper_bound.high)
              if m.upper_bound and math.isfinite(m.upper_bound.high) else None)
        path = plot_metric_distribution(
            values, m.metric, out_dir / f"metric-{tag}.png",
            limit=m.limit.limit, indifference=m.limit.indifference, unit=unit,
            ci=(None if ci is None else (min(values), ci[1])), title=label)
        figures.append((path, f"{label}: every run against the "
                              f"{m.limit.limit:g} {unit} limit."))
        if m.sprt is not None and len(m.sprt.llr_path) > 1:
            path = plot_sprt_path(m.sprt, out_dir / f"sprt-{tag}.png", label, unit)
            figures.append((path, f"{label}: the sequential test stopped after "
                                  f"{m.sprt.n} runs."))

    html = build_report(out_dir / "report.html", verdict, config=config,
                        figures=[(str(p), c) for p, c in figures],
                        run_table=store.rows,
                        session_info={"session directory": str(store.path),
                                      "wall clock": f"{duration_s:.1f} s"})
    junit = write_junit(verdict, out_dir / "junit.xml", duration_s=duration_s)
    json_path = out_dir / "verdict.json"
    json_path.write_text(json.dumps(verdict.to_dict(), indent=2, default=str),
                         encoding="utf-8")
    log(f"\nreport : {html}")
    log(f"junit  : {junit}")
    log(f"json   : {json_path}")
    return {"html": html, "junit": junit, "json": json_path}


def cmd_report(args) -> int:
    from .runner import ResultStore
    from .stats import evaluate_suite
    config = _load_config(args)
    store = ResultStore.load(args.session_dir)
    if not store.rows:
        print(f"no runs found in {args.session_dir}", file=sys.stderr)
        return EXIT_ERROR
    build_id = args.build_id or (store.rows[0].get("build_id") or config.build_id)
    verdict = evaluate_suite(_suite_series(store, config), config.acceptance,
                             str(build_id),
                             runs_by_maneuver=_runs_by_maneuver(store))
    out_dir = Path(args.output or (Path(args.session_dir) / "report"))
    _write_reports(config, store, verdict, out_dir, log=_log(args.quiet))
    return EXIT_OK


# --------------------------------------------------------------- experiments

def cmd_experiment(args) -> int:
    config = _load_config(args)
    log = _log(args.quiet)
    out_dir = Path(args.output or "results/experiments")
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.study == "oracle-accuracy":
        from .experiments import run_oracle_accuracy
        from .report import plot_oracle_accuracy
        report = run_oracle_accuracy(config, nx=args.grid_x, ny=args.grid_y,
                                     repeats=args.repeats,
                                     dynamic_runs=args.runs,
                                     reference_csv=args.reference_csv, log=log)
        print()
        print(report.summary())
        if report.samples:
            ref = [math.hypot(s.true_x, s.true_y) for s in report.samples]
            mea = [math.hypot(s.measured_x, s.measured_y) for s in report.samples]
            plot_oracle_accuracy(ref, mea, out_dir / "oracle-agreement.png",
                                 label="known position")
            print(f"\nwrote {out_dir / 'oracle-agreement.png'}")
        payload = report.to_dict()

    elif args.study == "sensitivity":
        from .experiments import run_sensitivity
        from .report import plot_sensitivity
        report = run_sensitivity(config, fault=args.fault_type,
                                 maneuver=args.maneuver or "straight_1m",
                                 runs_per_point=args.runs,
                                 target_power=args.power, log=log)
        print()
        print(report.summary())
        best = report.best
        if best is not None:
            plot_sensitivity(best.magnitudes, best.detection,
                             out_dir / f"sensitivity-{args.fault_type}.png",
                             target_power=args.power, unit=report.fault_unit,
                             xlabel=report.fault_label,
                             smallest=best.smallest_detectable,
                             title=f"Detecting {report.fault_label} "
                                   f"via {best.metric}")
            print(f"\nwrote {out_dir / f'sensitivity-{args.fault_type}.png'}")
        payload = report.to_dict()

    elif args.study == "sprt-vs-fixed":
        from .experiments import run_sprt_vs_fixed
        from .report import plot_operating_characteristic
        regression = {}
        for item in args.regression or ["wheel_radius_scale=1.03"]:
            key, value = item.split("=", 1)
            regression[key] = float(value)
        report = run_sprt_vs_fixed(config, metric=args.metric,
                                   maneuver=args.maneuver or "straight_1m",
                                   regression=regression,
                                   runs_per_condition=args.runs,
                                   n_trials=args.trials, log=log)
        print()
        print(report.summary())
        if report.comparison is not None:
            plot_operating_characteristic(
                report.comparison, out_dir / f"sprt-oc-{args.metric}.png",
                unit=report.unit)
            print(f"\nwrote {out_dir / f'sprt-oc-{args.metric}.png'}")
        payload = report.to_dict()

    else:
        print(f"unknown study {args.study!r}", file=sys.stderr)
        return EXIT_ERROR

    path = out_dir / f"{args.study}.json"
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    print(f"wrote {path}")
    return EXIT_OK


# ------------------------------------------------------------------ inspect

def cmd_maneuvers(args) -> int:
    from .maneuvers.library import DEFAULT_SUITE, list_maneuvers
    print(f"{'maneuver':<20} {'dur':>6} {'dist':>8} {'rot':>8}  tags / primary metrics")
    print("-" * 100)
    for m in list_maneuvers():
        star = "*" if m.name in DEFAULT_SUITE else " "
        print(f"{star}{m.name:<19} {m.nominal_duration():>5.1f}s "
              f"{m.nominal_path_length_cm():>7.0f}cm "
              f"{math.degrees(m.nominal_rotation_rad()):>7.0f}deg  "
              f"{','.join(m.tags)}")
        print(f"{'':<20} {'':>6} {'':>8} {'':>8}  {m.description}")
        print(f"{'':<20} {'':>6} {'':>8} {'':>8}  detects via: "
              f"{', '.join(m.primary_metrics)}")
    print("\n* = member of the default acceptance suite")
    return EXIT_OK


def cmd_config(args) -> int:
    config = _load_config(args)
    if args.output:
        config.save(args.output)
        print(f"wrote {args.output}")
        return EXIT_OK
    import yaml
    print(yaml.safe_dump(config.to_dict(), sort_keys=False, default_flow_style=False))
    return EXIT_OK


def cmd_backends(args) -> int:
    from .robot import available_backends
    print("backend   available  notes")
    print("-" * 64)
    hints = {"sim": "always available; renders synthetic overhead frames",
             "ros2": "needs rclpy (source a ROS 2 workspace)",
             "serial": "needs pyserial and --port"}
    for name, ok in sorted(available_backends().items()):
        print(f"{name:<9} {'yes' if ok else 'no ':<10} {hints.get(name, '')}")
    return EXIT_OK


def cmd_demo(args) -> int:
    """End-to-end demonstration: golden build passes, regressed build fails."""
    log = _log(False)
    out_root = Path(args.output or "results/demo")
    log("=" * 78)
    log("Camera-based ground truth as a test oracle for motion control")
    log("=" * 78)
    log("")
    log("This runs the whole pipeline twice on a simulated rig: once on a golden")
    log("build and once with a 3 % wheel-radius regression injected. The robot's")
    log("own odometry is self-consistent in both cases - only the camera can tell")
    log("them apart.")
    log("")

    results = {}
    for label, overrides in (("golden", []),
                             ("regressed", ["fault.wheel_radius_scale=1.03"])):
        log("-" * 78)
        log(f"BUILD: {label}")
        log("-" * 78)
        ns = argparse.Namespace(
            config=args.config, set=overrides, fault=None, build_id=label,
            backend="sim", seed=args.seed, quiet=False,
            maneuvers=args.maneuvers or ["straight_1m", "figure_eight"],
            runs=args.runs, sequential=True, plane=None,
            results_dir=str(out_root), session=label,
            report_dir=str(out_root / label / "report"),
            port=None, baud=None, cmd_topic=None, odom_topic=None)
        rc = cmd_gate(ns)
        results[label] = rc
        log("")

    log("=" * 78)
    log("DEMONSTRATION SUMMARY")
    log("=" * 78)
    names = {EXIT_OK: "ACCEPTED", EXIT_FAIL: "REJECTED",
             EXIT_INCONCLUSIVE: "INCONCLUSIVE", EXIT_ERROR: "ERROR"}
    for label, rc in results.items():
        log(f"  {label:<12} {names.get(rc, rc)}")
    log("")
    ok = results.get("golden") == EXIT_OK and results.get("regressed") == EXIT_FAIL
    if ok:
        log("The oracle accepted the golden build and rejected the regression.")
    else:
        log("Unexpected outcome - see the reports for why.")
    log(f"Reports under {out_root}")
    return EXIT_OK if ok else EXIT_FAIL


# ------------------------------------------------------------------- parser

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="motion_oracle",
        description="Camera-based ground truth as a test oracle for motion control.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""examples:
  python -m motion_oracle demo
      the whole pipeline, golden build versus a 3 %% wheel-radius regression

  python -m motion_oracle run --maneuvers straight_1m --runs 10 --sequential
      run a maneuver, stopping as soon as the statistics are conclusive

  python -m motion_oracle gate --build-id rc-7 --runs 20 --sequential
      the CI entry point: run, decide, report, and set the exit code

  python -m motion_oracle experiment sensitivity --fault-type wheel_radius
      find the smallest wheel-radius error the suite reliably detects

exit codes: 0 accepted, 1 rejected, 2 tooling or rig error, 3 inconclusive
""")
    p.add_argument("--version", action="version", version=f"motion_oracle {__version__}")
    sub = p.add_subparsers(dest="command", metavar="<command>")

    def common(sp, backend: bool = False):
        sp.add_argument("-c", "--config", help="config YAML (merged over defaults)")
        sp.add_argument("--set", action="append", metavar="KEY=VALUE",
                        help="override any config value, e.g. --set robot.pid.kp=2.0")
        sp.add_argument("--fault", action="append", metavar="NAME=VALUE",
                        help="inject a regression, e.g. --fault wheel_radius_scale=1.03")
        sp.add_argument("--build-id", help="identifier recorded with every run")
        sp.add_argument("-q", "--quiet", action="store_true")
        if backend:
            sp.add_argument("--backend", default="sim",
                            choices=["sim", "ros2", "serial"],
                            help="device under test (default: sim)")
            sp.add_argument("--seed", type=int, help="random seed for the simulator")
            sp.add_argument("--plane", help="ground-plane calibration YAML")
            sp.add_argument("--port", help="serial port, for --backend serial")
            sp.add_argument("--baud", type=int, help="serial baud rate")
            sp.add_argument("--cmd-topic", help="ROS 2 twist topic")
            sp.add_argument("--odom-topic", help="ROS 2 odometry topic")

    # -- set up ----------------------------------------------------------
    sp = sub.add_parser("make-marker", help="render a printable ArUco marker")
    common(sp)
    sp.add_argument("--id", type=int, help="marker id (default: from config)")
    sp.add_argument("--dictionary", help="ArUco dictionary")
    sp.add_argument("--size-px", type=int, default=1200)
    sp.add_argument("--print-size-cm", type=float, help="side of the black square")
    sp.add_argument("-o", "--output")
    sp.set_defaults(func=cmd_make_marker)

    sp = sub.add_parser("make-board", help="render a printable ChArUco calibration board")
    common(sp)
    sp.add_argument("--squares-x", type=int, default=7)
    sp.add_argument("--squares-y", type=int, default=5)
    sp.add_argument("--square-cm", type=float, default=4.0)
    sp.add_argument("--marker-cm", type=float, default=3.0)
    sp.add_argument("--dictionary", default="DICT_5X5_100")
    sp.add_argument("--dpi", type=int, default=300)
    sp.add_argument("-o", "--output")
    sp.set_defaults(func=cmd_make_board)

    sp = sub.add_parser("calibrate-intrinsics", help="calibrate the camera from board images")
    common(sp)
    sp.add_argument("images", nargs="+", help="image files, globs or directories")
    sp.add_argument("--squares-x", type=int, default=7)
    sp.add_argument("--squares-y", type=int, default=5)
    sp.add_argument("--square-cm", type=float, default=4.0)
    sp.add_argument("--marker-cm", type=float, default=3.0)
    sp.add_argument("--dictionary", default="DICT_5X5_100")
    sp.add_argument("--chessboard", help="use a plain chessboard instead, e.g. 9x6")
    sp.add_argument("--min-views", type=int, default=6)
    sp.add_argument("-o", "--output")
    sp.set_defaults(func=cmd_calibrate_intrinsics)

    sp = sub.add_parser("calibrate-ground-plane",
                        help="locate the camera relative to the floor")
    common(sp)
    sp.add_argument("image", help="one image of a ChArUco board lying on the floor")
    sp.add_argument("--intrinsics", help="intrinsics YAML from calibrate-intrinsics")
    sp.add_argument("--squares-x", type=int, default=7)
    sp.add_argument("--squares-y", type=int, default=5)
    sp.add_argument("--square-cm", type=float, default=4.0)
    sp.add_argument("--marker-cm", type=float, default=3.0)
    sp.add_argument("--dictionary", default="DICT_5X5_100")
    sp.add_argument("--origin-x", type=float, default=0.0,
                    help="floor x of the board origin, in cm")
    sp.add_argument("--origin-y", type=float, default=0.0)
    sp.add_argument("-o", "--output")
    sp.set_defaults(func=cmd_calibrate_ground_plane)

    sp = sub.add_parser("check", help="verify the oracle can see and measure the marker")
    common(sp)
    sp.add_argument("--image", help="a frame to measure (default: render one)")
    sp.add_argument("--plane", help="ground-plane calibration YAML")
    sp.add_argument("--at-x", type=float, default=40.0)
    sp.add_argument("--at-y", type=float, default=25.0)
    sp.add_argument("--at-theta-deg", type=float, default=30.0)
    sp.add_argument("--save-overlay", help="write an annotated image here")
    sp.set_defaults(func=cmd_check)

    # -- test -------------------------------------------------------------
    sp = sub.add_parser("run", help="execute maneuvers and record the results")
    common(sp, backend=True)
    sp.add_argument("-m", "--maneuvers", nargs="+",
                    help="maneuver names, or 'all' / 'default'")
    sp.add_argument("-n", "--runs", type=int, default=10,
                    help="runs per maneuver (an upper bound when --sequential)")
    sp.add_argument("--sequential", action="store_true",
                    help="stop as soon as the statistics are conclusive")
    sp.add_argument("--results-dir")
    sp.add_argument("--session", help="session name (default: a timestamp)")
    sp.set_defaults(func=cmd_run)

    sp = sub.add_parser("decide", help="apply the acceptance statistics to stored runs")
    common(sp)
    sp.add_argument("session_dir")
    sp.add_argument("--maneuver", help="restrict to one maneuver")
    sp.add_argument("--test", default="gaussian", choices=["gaussian", "t"],
                    help="sequential test variant (default: gaussian)")
    sp.add_argument("--json", help="write the verdict as JSON")
    sp.add_argument("--junit", help="write JUnit XML")
    sp.set_defaults(func=cmd_decide)

    sp = sub.add_parser("analyze", help="recompute metrics for stored runs")
    common(sp)
    sp.add_argument("session_dir")
    sp.set_defaults(func=cmd_analyze)

    sp = sub.add_parser("gate", help="run, decide and report - the CI entry point")
    common(sp, backend=True)
    sp.add_argument("-m", "--maneuvers", nargs="+")
    sp.add_argument("-n", "--runs", type=int, default=20)
    sp.add_argument("--sequential", action="store_true", default=True)
    sp.add_argument("--fixed-count", dest="sequential", action="store_false",
                    help="always execute the full run count")
    sp.add_argument("--results-dir")
    sp.add_argument("--session")
    sp.add_argument("--report-dir")
    sp.set_defaults(func=cmd_gate)

    sp = sub.add_parser("report", help="build an HTML report from a session")
    common(sp)
    sp.add_argument("session_dir")
    sp.add_argument("-o", "--output")
    sp.set_defaults(func=cmd_report)

    # -- evaluate ----------------------------------------------------------
    sp = sub.add_parser("experiment", help="run one of the three evaluation studies")
    common(sp)
    sp.add_argument("study", choices=["oracle-accuracy", "sensitivity", "sprt-vs-fixed"])
    sp.add_argument("-n", "--runs", type=int, default=8,
                    help="runs per condition")
    sp.add_argument("-o", "--output", help="output directory")
    sp.add_argument("--maneuver")
    sp.add_argument("--grid-x", type=int, default=7, help="oracle-accuracy grid")
    sp.add_argument("--grid-y", type=int, default=5)
    sp.add_argument("--repeats", type=int, default=3,
                    help="repeat measurements per grid point")
    sp.add_argument("--reference-csv",
                    help="tape-measured reference positions (hardware accuracy check)")
    sp.add_argument("--fault-type", default="wheel_radius",
                    choices=["wheel_radius", "wheel_imbalance", "track_width",
                             "pid_gain", "command_latency"])
    sp.add_argument("--power", type=float, default=0.90)
    sp.add_argument("--metric", default="odometry_distance_error_pct")
    sp.add_argument("--regression", action="append",
                    help="fault for sprt-vs-fixed, e.g. wheel_radius_scale=1.03")
    sp.add_argument("--trials", type=int, default=2000)
    sp.set_defaults(func=cmd_experiment)

    # -- inspect -----------------------------------------------------------
    sp = sub.add_parser("maneuvers", help="list the maneuver library")
    common(sp)
    sp.set_defaults(func=cmd_maneuvers)

    sp = sub.add_parser("config", help="show the fully resolved configuration")
    common(sp)
    sp.add_argument("-o", "--output")
    sp.set_defaults(func=cmd_config)

    sp = sub.add_parser("backends", help="show which robot backends are available")
    common(sp)
    sp.set_defaults(func=cmd_backends)

    sp = sub.add_parser("demo", help="end-to-end demonstration on the simulator")
    common(sp)
    sp.add_argument("-n", "--runs", type=int, default=12)
    sp.add_argument("-m", "--maneuvers", nargs="+")
    sp.add_argument("--seed", type=int, default=7)
    sp.add_argument("-o", "--output")
    sp.set_defaults(func=cmd_demo)

    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "command", None):
        parser.print_help()
        return EXIT_OK
    try:
        return int(args.func(args))
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        return EXIT_ERROR
    except (ValueError, KeyError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_ERROR


if __name__ == "__main__":
    sys.exit(main())
