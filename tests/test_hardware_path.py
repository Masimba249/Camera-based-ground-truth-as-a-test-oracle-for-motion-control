"""The hardware code path, exercised with a fake backend.

The simulated backend hands the runner every frame it generated in one batch.
Real hardware cannot: a frame source offers only the most recent frame, and the
runner has to walk long windows in frame-period slices to see the rest. That
difference is invisible to every other test in this suite, and getting it wrong
is expensive - a single grab across the coast window would reduce the
stopping-distance measurement to one sample.

So this module drives the runner through a fake backend that behaves the way a
ROS 2 or serial backend does, without needing either installed.
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import numpy as np

from motion_oracle.maneuvers.library import get_maneuver
from motion_oracle.robot.interface import RobotBackend, RobotSnapshot
from motion_oracle.runner import TestRunner
from motion_oracle.sim.diffdrive import DifferentialDriveRobot
from motion_oracle.sim.synthetic_camera import SyntheticOverheadCamera
from motion_oracle.vision.ground_plane import GroundPlane
from motion_oracle.vision.oracle import OverheadOracle


class FakeHardwareBackend(RobotBackend):
    """A backend that behaves like hardware: no batch drain, latest frame only.

    It runs the same differential-drive plant underneath so the motion is real,
    but it exposes only the interface a hardware backend can: ``spin`` advances
    time, ``grab_frame`` returns whatever the camera last produced, and there is
    no ``drain_frames``. It also cannot place the robot, so the runner has to
    cope with the robot being wherever it is.
    """

    name = "fake-hardware"
    provides_truth = False

    def __init__(self, config, start_pose=(0.0, 0.0, 0.0), seed=0):
        self.cfg = config
        self.rng = np.random.default_rng(seed)
        self.robot = DifferentialDriveRobot(config, self.rng, start_pose=start_pose)
        self.camera = SyntheticOverheadCamera(config.camera, config.marker,
                                              rng=self.rng)
        self._latest: Tuple[Optional[float], Optional[np.ndarray]] = (None, None)
        self._next_cam = 0.0
        self._odom: List = []
        self._next_odom = 0.0
        self.grab_calls = 0

    def connect(self) -> None:
        pass

    def close(self) -> None:
        pass

    def now(self) -> float:
        return float(self.robot.state.t)

    def spin(self, duration_s: float) -> None:
        end = self.robot.state.t + float(duration_s)
        while self.robot.state.t < end - 1e-12:
            self.robot.step(min(self.robot.dt, end - self.robot.state.t))
            t = self.robot.state.t
            if t >= self._next_cam - 1e-12:
                s = self.robot.state
                stamp, frame = self.camera.render((s.x, s.y, s.theta), t,
                                                  allow_dropout=False)
                if frame is not None:
                    # Only the most recent frame survives - anything the
                    # consumer did not collect in time is simply gone.
                    self._latest = (stamp, frame)
                self._next_cam = t + 1.0 / self.cfg.camera.rate_hz
            if t >= self._next_odom - 1e-12:
                from motion_oracle.types import TimedPose
                self._odom.append(TimedPose(t, self.robot.state.odom_pose()))
                self._next_odom = t + 1.0 / self.cfg.odometry.rate_hz

    def send_twist(self, v_cm_s: float, w_rad_s: float) -> None:
        self.robot.command(v_cm_s, w_rad_s)

    def snapshot(self) -> RobotSnapshot:
        s = self.robot.state
        return RobotSnapshot(t=s.t, odom=s.odom_pose(),
                             odom_distance_cm=self.robot.odom_distance_cm,
                             odom_rotation_rad=self.robot.odom_rotation_rad)

    def reset_odometry(self) -> None:
        self.robot.reset_odometry_counters()

    def owns_camera(self) -> bool:
        return True

    def grab_frame(self):
        self.grab_calls += 1
        out = self._latest
        self._latest = (None, None)
        return out

    def drain_odometry(self):
        out = self._odom
        self._odom = []
        return out


def _runner(config, backend):
    plane = GroundPlane.from_config(config.camera)
    oracle = OverheadOracle(plane, config.marker, config.oracle, config.camera)
    return TestRunner(config, backend, oracle)


class TestHardwareFramePath:
    def test_a_long_window_yields_many_frames(self, config):
        """Regression: one grab per _collect lost whole seconds of a run.

        ``settle_time_s`` and the coast window are each multiple seconds long.
        Collecting a single frame across them would leave the stopping-distance
        measurement with nothing to work from.
        """
        maneuver = get_maneuver("stop_distance")
        backend = FakeHardwareBackend(config, start_pose=maneuver.start_pose)
        backend.connect()
        outcome = _runner(config, backend).run(maneuver, "hw-0001")
        backend.close()

        assert outcome.valid, outcome.void_reason
        camera = outcome.record.camera
        # At 30 Hz over a run of this length, expect well over a hundred frames.
        expected = 0.5 * config.camera.rate_hz * maneuver.nominal_duration()
        assert len(camera) > expected, (
            f"only {len(camera)} camera samples over {camera.duration:.1f} s")

    def test_the_coast_window_is_sampled(self, config):
        """The stopping distance lives entirely after the stop command."""
        maneuver = get_maneuver("stop_distance")
        backend = FakeHardwareBackend(config, start_pose=maneuver.start_pose)
        backend.connect()
        outcome = _runner(config, backend).run(maneuver, "hw-0002")
        backend.close()

        assert outcome.valid
        stop_t = outcome.record.config["stop_command_t"]
        after = outcome.record.camera.clip(stop_t, None)
        assert len(after) > 20, f"only {len(after)} samples after the stop command"
        assert math.isfinite(outcome.metrics.values["stopping_distance_cm"])

    def test_duplicate_frames_are_not_counted_twice(self, config):
        """A frame source polled faster than the camera must not invent samples.

        Duplicates would understate the measured gaps and flatter the oracle's
        yield, which is exactly the kind of self-congratulatory bug a test rig
        must not have.
        """
        maneuver = get_maneuver("straight_1m")
        backend = FakeHardwareBackend(config, start_pose=maneuver.start_pose)
        backend.connect()
        outcome = _runner(config, backend).run(maneuver, "hw-0003")
        backend.close()

        assert outcome.valid
        times = outcome.record.camera.t
        assert len(np.unique(times)) == len(times), "duplicate timestamps recorded"
        # More grab attempts than frames returned, which is the situation that
        # produces duplicates if the runner does not guard against them.
        assert backend.grab_calls > len(times)

    def test_a_backend_that_cannot_place_still_runs(self, config):
        """Hardware cannot teleport; the runner must work from where it is."""
        maneuver = get_maneuver("straight_1m")
        backend = FakeHardwareBackend(config, start_pose=maneuver.start_pose)
        backend.connect()
        outcome = _runner(config, backend).run(maneuver, "hw-0004")
        backend.close()

        assert outcome.record.config["placed_by_backend"] is False
        assert outcome.valid, outcome.void_reason

    def test_being_off_the_mark_is_noted_but_not_fatal(self, config):
        """The metrics rebuild the reference from the measured start pose.

        A robot placed 20 cm off its mark is still measurable - what would void
        the run is the maneuver no longer fitting in frame from there.
        """
        maneuver = get_maneuver("straight_1m")
        offset = (maneuver.start_pose[0] + 20.0, maneuver.start_pose[1] + 8.0, 0.0)
        backend = FakeHardwareBackend(config, start_pose=offset)
        backend.connect()
        outcome = _runner(config, backend).run(maneuver, "hw-0005")
        backend.close()

        assert outcome.valid, outcome.void_reason
        assert outcome.record.config["placement_offset_cm"] > 15.0
        assert any("off its mark" in note for note in outcome.record.notes)
        # Still accurate, because the reference was built from where it started.
        assert outcome.metrics.values["final_position_error_cm"] < 3.0

    def test_no_truth_track_without_a_truthful_backend(self, config):
        """Hardware has no ground truth beyond the oracle. Do not invent one."""
        maneuver = get_maneuver("straight_1m")
        backend = FakeHardwareBackend(config, start_pose=maneuver.start_pose)
        backend.connect()
        outcome = _runner(config, backend).run(maneuver, "hw-0006")
        backend.close()

        assert outcome.record.truth is None
        assert not math.isfinite(outcome.metrics.values["oracle_error_rmse_cm"])
