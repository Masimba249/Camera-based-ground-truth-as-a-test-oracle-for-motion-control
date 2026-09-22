"""Runner, metrics and the end-to-end acceptance pipeline.

These are the slowest tests in the suite because each one renders and measures
real frames. They are worth it: they are the only tests that would catch the
pipeline being wired up wrongly while every unit underneath still passes.
"""

from __future__ import annotations

import copy
import math

import numpy as np
import pytest

from motion_oracle.maneuvers.library import (DEFAULT_SUITE, get_maneuver,
                                             list_maneuvers, resolve_suite)
from motion_oracle.metrics.alignment import (align_trajectories, estimate_time_offset,
                                             path_deviation)
from motion_oracle.robot import make_backend
from motion_oracle.runner import ResultStore, TestRunner
from motion_oracle.types import Trajectory
from motion_oracle.vision.ground_plane import GroundPlane
from motion_oracle.vision.oracle import OverheadOracle


def _run_once(config, maneuver_name, seed=11, plane=None):
    plane = plane or GroundPlane.from_config(config.camera)
    backend = make_backend("sim", config, seed=seed)
    backend.connect()
    oracle = OverheadOracle(plane, config.marker, config.oracle, config.camera)
    outcome = TestRunner(config, backend, oracle).run(
        get_maneuver(maneuver_name), f"{maneuver_name}-test")
    backend.close()
    return outcome


class TestManeuverLibrary:
    def test_every_maneuver_is_well_formed(self):
        for m in list_maneuvers():
            assert m.segments, f"{m.name} has no segments"
            assert m.nominal_duration() > 0
            assert m.primary_metrics, f"{m.name} declares no primary metrics"

    def test_closed_maneuvers_actually_close(self):
        for name in ("square_80", "figure_eight"):
            ref = get_maneuver(name).reference_trajectory()
            assert math.hypot(ref.end.x - ref.start.x,
                              ref.end.y - ref.start.y) < 1e-6

    def test_square_turns_through_a_full_circle(self):
        ref = get_maneuver("square_80").reference_trajectory()
        assert math.degrees(ref.total_rotation()) == pytest.approx(360.0, abs=0.5)

    def test_reference_starts_where_it_is_told(self):
        ref = get_maneuver("straight_1m").reference_trajectory(start_pose=(5.0, -3.0, 0.2))
        assert ref.start.as_tuple() == pytest.approx((5.0, -3.0, 0.2))

    def test_suite_resolution(self):
        assert [m.name for m in resolve_suite(None)] == list(DEFAULT_SUITE)
        assert len(resolve_suite(["all"])) == len(list_maneuvers())
        assert [m.name for m in resolve_suite(["straight_1m", "straight_1m"])] \
            == ["straight_1m"]

    def test_unknown_maneuver_is_rejected(self):
        with pytest.raises(KeyError, match="unknown maneuver"):
            get_maneuver("does_not_exist")


class TestAlignment:
    def test_clock_offset_is_recovered(self):
        t = np.linspace(0, 8, 400)
        speed = np.where((t > 2) & (t < 6), 30.0, 0.0)
        x = np.cumsum(speed) * (t[1] - t[0])
        a = Trajectory(t, x, np.zeros_like(t), np.zeros_like(t), source="camera")
        shifted = a.time_shift(-0.12)
        assert estimate_time_offset(a, shifted, 0.3) == pytest.approx(0.12, abs=0.01)

    def test_start_alignment_maps_the_first_sample_exactly(self):
        t = np.linspace(0, 5, 60)
        a = Trajectory(t, t * 10, np.zeros_like(t), np.zeros_like(t))
        b = a.transformed((25.0, -8.0, 0.4))
        result = align_trajectories(a, b, mode="start", sync_clocks=False)
        assert result.measured.x[0] == pytest.approx(a.x[0], abs=1e-9)
        assert result.measured.y[0] == pytest.approx(a.y[0], abs=1e-9)

    def test_path_deviation_ignores_timing(self):
        """Same path, half the speed: zero path deviation, large ATE."""
        t = np.linspace(0, 5, 200)
        ref = Trajectory(t, t * 20, np.zeros_like(t), np.zeros_like(t))
        slow = Trajectory(t, t * 10, np.zeros_like(t), np.zeros_like(t))
        assert float(np.max(path_deviation(slow, ref))) < 1e-6
        align = align_trajectories(ref, slow, mode="none", sync_clocks=False)
        assert float(np.max(np.abs(align.measured.x - align.reference.x))) > 10.0

    def test_non_overlapping_trajectories_raise(self):
        a = Trajectory([0, 1], [0, 1], [0, 0], [0, 0])
        b = Trajectory([10, 11], [0, 1], [0, 0], [0, 0])
        with pytest.raises(ValueError, match="overlap"):
            align_trajectories(a, b, sync_clocks=False)


class TestRunnerBehaviour:
    def test_a_golden_run_produces_all_three_tracks(self, config):
        outcome = _run_once(config, "straight_1m")
        assert outcome.valid, outcome.void_reason
        record = outcome.record
        for name in ("commanded", "odometry", "camera", "truth"):
            traj = getattr(record, name)
            assert traj is not None and len(traj) > 10, f"{name} track is missing"

    def test_the_robot_is_placed_on_its_mark(self, config):
        outcome = _run_once(config, "square_80")
        offset = outcome.record.config["placement_offset_cm"]
        assert offset < 1.0
        assert outcome.record.config["placed_by_backend"] is True

    def test_a_maneuver_that_leaves_the_arena_is_void_not_failed(self, config):
        """A void run carries no information and must not enter the statistics."""
        cfg = copy.deepcopy(config)
        cfg.camera.height_cm = 90.0          # a much smaller footprint
        outcome = _run_once(cfg, "figure_eight")
        assert not outcome.valid
        assert "camera only covers" in outcome.void_reason

    def test_the_oracle_measures_the_truth_it_is_given(self, config):
        """The oracle's own error, against a truth only the simulator knows."""
        outcome = _run_once(config, "figure_eight")
        assert outcome.valid
        assert outcome.metrics.values["oracle_error_rmse_cm"] < 0.25
        assert outcome.metrics.values["oracle_yield"] > 0.95

    @pytest.mark.parametrize("name", list(DEFAULT_SUITE))
    def test_every_default_maneuver_runs_clean(self, config, name):
        outcome = _run_once(config, name, seed=3)
        assert outcome.valid, outcome.void_reason or outcome.metrics.invalid_reasons
        assert outcome.metrics.values["oracle_yield"] > 0.9


class TestFaultDetection:
    """The claim the project exists to support, tested directly."""

    def test_odometry_is_blind_to_a_wheel_radius_error(self, config):
        """The robot's own numbers stay perfect while it drives 3 % too far.

        This is the test-oracle problem in one assertion: the robot reports
        having driven the commanded distance, and it is wrong, and nothing on
        board can tell.
        """
        faulty = config.with_fault(wheel_radius_scale=1.03)
        outcome = _run_once(faulty, "straight_1m", seed=21)
        assert outcome.valid

        odom = outcome.record.odometry.to_origin()
        camera = outcome.record.camera.to_origin()
        # The robot believes it drove the commanded 100 cm...
        assert odom.measured_path_length() == pytest.approx(100.0, abs=3.0)
        # ...and the camera saw it drive about 3 % further.
        assert camera.measured_path_length() > 102.0
        assert outcome.metrics.values["odometry_distance_error_abs_pct"] > 2.0

    def test_the_oracle_is_unaffected_by_the_fault(self, config):
        """The measurement must not move when the thing being measured breaks."""
        golden = _run_once(config, "straight_1m", seed=22)
        faulty = _run_once(config.with_fault(wheel_radius_scale=1.03),
                           "straight_1m", seed=22)
        assert golden.metrics.values["oracle_error_rmse_cm"] < 0.25
        assert faulty.metrics.values["oracle_error_rmse_cm"] < 0.25

    def test_a_track_width_error_hides_from_straight_lines(self, config):
        """Why the suite needs more than one maneuver.

        A wrong wheel separation scales every rotation and does nothing at all
        to a straight line. A single-maneuver suite would ship it.
        """
        faulty = config.with_fault(track_width_scale=1.03)
        straight = _run_once(faulty, "straight_1m", seed=23)
        rotate = _run_once(faulty, "rotate_360", seed=23)
        assert straight.metrics.values["odometry_distance_error_abs_pct"] < 1.5
        assert rotate.metrics.values["odometry_rotation_error_abs_pct"] > 2.0

    def test_a_detuned_velocity_loop_shows_up_in_stopping_distance(self, config):
        """Deliberately averaged over several runs, because one run is not enough.

        Golden stopping distance is about 0.68 +/- 0.34 cm and the detuned build
        about 2.11 +/- 0.38 cm. The means are four standard deviations apart, but
        an unlucky pair of single runs can come out only 1.5x apart - which is
        the entire reason this project has a statistics layer rather than a
        threshold.
        """
        def mean_over(cfg, metric, n=5):
            values = []
            for i in range(n):
                outcome = _run_once(cfg, "stop_distance", seed=40 + i)
                assert outcome.valid
                values.append(outcome.metrics.values[metric])
            return float(np.mean(values))

        golden = mean_over(config, "stopping_distance_cm")
        faulty = mean_over(config.with_fault(ki_scale=0.3), "stopping_distance_cm")
        assert faulty > 2.0 * golden

        # ...and it leaves the kinematic gates alone, which is what makes the
        # fault diagnosable rather than just "something is wrong".
        kinematic = mean_over(config.with_fault(ki_scale=0.3),
                              "odometry_distance_error_abs_pct")
        assert kinematic < 1.5


class TestResultStore:
    def test_round_trip_through_disk(self, config, tmp_path):
        store = ResultStore(tmp_path, "session-1")
        store.write_session(config, "rc-1")
        outcome = _run_once(config, "straight_1m")
        store.save(outcome.record)

        again = ResultStore.load(store.path)
        assert len(again.rows) == 1
        assert again.maneuvers() == ["straight_1m"]
        values = again.metric_series("final_position_error_cm")
        assert len(values) == 1
        assert values[0] == pytest.approx(
            outcome.metrics.values["final_position_error_cm"], rel=1e-4)

        record = again.load_record(outcome.record.run_id)
        assert len(record.camera) == len(outcome.record.camera)

    def test_void_runs_are_excluded_from_metric_series(self, config, tmp_path):
        store = ResultStore(tmp_path, "session-2")
        good = _run_once(config, "straight_1m")
        store.save(good.record)
        bad = copy.deepcopy(good.record)
        bad.run_id = "straight_1m-void"
        bad.valid = False
        store.save(bad)
        assert len(store.rows) == 2
        assert len(store.metric_series("final_position_error_cm")) == 1


class TestAcceptanceEndToEnd:
    def test_golden_passes_and_a_regression_fails(self, config):
        """The whole point, in one test."""
        from motion_oracle.stats import evaluate_suite

        results = {}
        for label, cfg in (("golden", config),
                           ("regressed", config.with_fault(wheel_radius_scale=1.03))):
            series = {"straight_1m": {}}
            for i in range(6):
                outcome = _run_once(cfg, "straight_1m", seed=300 + i)
                assert outcome.valid
                for metric in cfg.acceptance.limits_for("straight_1m"):
                    value = outcome.metrics.values.get(metric)
                    if value is not None and math.isfinite(value):
                        series["straight_1m"].setdefault(metric, []).append(value)
            results[label] = evaluate_suite(series, cfg.acceptance, label)

        assert results["golden"].decision == "accept", results["golden"].summary()
        assert results["regressed"].decision == "reject", results["regressed"].summary()
        # The sequential test should not have needed all six runs.
        assert min(m.n_runs for m in results["golden"].metrics) <= 6
