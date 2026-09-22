"""Camera geometry, marker detection and the oracle itself.

These are the tests that decide whether a measurement can be trusted, so they
assert on numbers with units rather than on "it ran".
"""

from __future__ import annotations

import copy
import math

import numpy as np
import pytest

from motion_oracle.sim.synthetic_camera import SyntheticOverheadCamera
from motion_oracle.vision.calibration import CameraIntrinsics, aruco_dictionary
from motion_oracle.vision.ground_plane import GroundPlane
from motion_oracle.vision.markers import MarkerDetector, generate_marker
from motion_oracle.vision.oracle import OverheadOracle


class TestIntrinsics:
    def test_matrix_round_trip(self, config):
        intr = CameraIntrinsics.from_config(config.camera)
        assert intr.K[0, 0] == pytest.approx(config.camera.fx)
        assert intr.K[1, 2] == pytest.approx(config.camera.cy)

    def test_projection_inverts_back_projection(self, config):
        intr = CameraIntrinsics.from_config(config.camera)
        pts = np.array([[10.0, -5.0, 200.0], [0.0, 0.0, 150.0]])
        uv = intr.project(pts)
        rays = intr.pixel_rays(uv)
        for ray, pt in zip(rays, pts):
            scaled = ray * (pt[2] / ray[2])
            assert scaled == pytest.approx(pt, abs=1e-6)

    def test_unknown_dictionary_is_rejected(self):
        with pytest.raises(ValueError, match="unknown ArUco dictionary"):
            aruco_dictionary("DICT_NOT_REAL")


class TestGroundPlane:
    def test_mount_geometry(self, config):
        plane = GroundPlane.from_mount(CameraIntrinsics.from_config(config.camera),
                                       height_cm=245.0)
        assert plane.height_cm == pytest.approx(245.0)
        assert plane.optical_axis_tilt_deg() == pytest.approx(0.0, abs=1e-9)
        assert plane.camera_position_cm == pytest.approx([0, 0, 245.0])

    def test_pixel_to_plane_inverts_projection(self, ground_plane):
        pts = np.array([[0, 0, 0], [100, 60, 0], [-120, -70, 0], [80, 40, 12.0]],
                       dtype=float)
        uv = ground_plane.plane_to_pixel(pts)
        for i, expected in enumerate(pts):
            back = ground_plane.pixel_to_plane(uv[i:i + 1], z_cm=expected[2])[0]
            assert back == pytest.approx(expected, abs=1e-6)

    def test_height_parallax_is_real_and_large(self, ground_plane, config):
        """Why the oracle must know the marker height.

        Treating a marker on top of the robot as if it lay on the floor
        displaces it radially. At this mounting height the error is several
        centimetres - larger than the tolerances being policed, and systematic,
        so averaging over runs will not remove it.
        """
        true_point = np.array([[100.0, 60.0, config.marker.height_cm]])
        uv = ground_plane.plane_to_pixel(true_point)
        naive = ground_plane.pixel_to_plane(uv, z_cm=0.0)[0]
        error = math.hypot(naive[0] - 100.0, naive[1] - 60.0)
        assert error > 3.0

    def test_homography_matches_full_projection(self, config):
        """The fast path and the exact path must agree, with distortion off."""
        intr = CameraIntrinsics(fx=config.camera.fx, fy=config.camera.fy,
                                cx=config.camera.cx, cy=config.camera.cy,
                                dist=(0, 0, 0, 0, 0))
        plane = GroundPlane.from_mount(intr, 245.0, tilt_x_deg=1.2, tilt_y_deg=-0.8)
        H = plane.homography_for_height(12.0)
        p = np.array([100.0, 60.0, 1.0])
        q = H @ p
        assert (q[:2] / q[2]) == pytest.approx(
            plane.plane_to_pixel([[100.0, 60.0, 12.0]])[0], abs=1e-6)

    def test_fit_from_correspondences(self, ground_plane):
        floor = np.array([[0, 0], [100, 0], [100, 60], [0, 60], [-80, -40], [50, -50]],
                         dtype=float)
        pixels = ground_plane.plane_to_pixel(floor)
        fitted = GroundPlane.from_correspondences(pixels, floor, ground_plane.intrinsics)
        assert fitted.height_cm == pytest.approx(ground_plane.height_cm, abs=0.2)
        assert fitted.fit is not None and fitted.fit.rms_px < 0.5

    def test_rejects_a_non_orthonormal_rotation(self, ground_plane):
        with pytest.raises(ValueError, match="orthonormal"):
            GroundPlane(np.ones((3, 3)), np.zeros(3), ground_plane.intrinsics)

    def test_round_trip_through_a_file(self, ground_plane, tmp_path):
        path = ground_plane.save(tmp_path / "plane.yaml")
        again = GroundPlane.load(path)
        assert again.height_cm == pytest.approx(ground_plane.height_cm, abs=1e-6)
        assert again.R == pytest.approx(ground_plane.R, abs=1e-9)


class TestMarkerDetection:
    def test_generated_marker_is_detected(self, config):
        img = generate_marker(config.marker.marker_id, 300,
                              config.marker.dictionary, border_px=60)
        det = MarkerDetector(CameraIntrinsics.from_config(config.camera),
                             config.marker.dictionary, config.marker.size_cm)
        found = det.detect(img, with_pose=False)
        assert [d.marker_id for d in found] == [config.marker.marker_id]

    def test_other_ids_are_filtered_out(self, config):
        img = generate_marker(11, 300, config.marker.dictionary, border_px=60)
        det = MarkerDetector(CameraIntrinsics.from_config(config.camera),
                             config.marker.dictionary, config.marker.size_cm,
                             accept_ids=[config.marker.marker_id])
        assert det.detect(img, with_pose=False) == []

    def test_roi_search_agrees_with_full_frame(self, quiet_config):
        """The tracking window is an optimisation; it must change nothing."""
        cam = SyntheticOverheadCamera(quiet_config.camera, quiet_config.marker,
                                      rng=np.random.default_rng(0))
        _, frame = cam.render((30.0, 20.0, 0.4), 0.0, allow_dropout=False)
        det = MarkerDetector(CameraIntrinsics.from_config(quiet_config.camera),
                             quiet_config.marker.dictionary,
                             quiet_config.marker.size_cm)
        full = det.detect_one(frame, marker_id=quiet_config.marker.marker_id)
        hint = full.centre_px
        windowed = det.detect_tracked(frame, hint_px=hint, window_px=240,
                                      marker_id=quiet_config.marker.marker_id)
        assert windowed is not None
        # Cropping routes the corners through a float32 offset, so they agree to
        # a thousandth of a pixel rather than exactly - about 2e-4 cm on the floor.
        assert windowed.corners == pytest.approx(full.corners, abs=1e-3)

    def test_roi_miss_falls_back_to_the_full_frame(self, quiet_config):
        cam = SyntheticOverheadCamera(quiet_config.camera, quiet_config.marker,
                                      rng=np.random.default_rng(0))
        _, frame = cam.render((30.0, 20.0, 0.4), 0.0, allow_dropout=False)
        det = MarkerDetector(CameraIntrinsics.from_config(quiet_config.camera),
                             quiet_config.marker.dictionary,
                             quiet_config.marker.size_cm)
        # A hint pointing at entirely the wrong place must still find the marker.
        found = det.detect_tracked(frame, hint_px=(50, 50), window_px=120,
                                   marker_id=quiet_config.marker.marker_id)
        assert found is not None
        assert found.marker_id == quiet_config.marker.marker_id


class TestOracle:
    """End-to-end: render a marker at a known pose, measure it back."""

    POSES = [(0.0, 0.0, 0.0), (80.0, 45.0, 0.7), (-100.0, -55.0, -2.3),
             (120.0, 20.0, 3.0), (-60.0, 60.0, 1.57)]

    @pytest.mark.parametrize("pose", POSES)
    def test_position_accuracy(self, quiet_config, ground_plane, pose):
        cam = SyntheticOverheadCamera(quiet_config.camera, quiet_config.marker,
                                      rng=np.random.default_rng(1))
        oracle = OverheadOracle(ground_plane, quiet_config.marker,
                                quiet_config.oracle, quiet_config.camera)
        stamp, frame = cam.render(pose, 0.0, allow_dropout=False)
        sample = oracle.measure(frame, stamp)
        assert sample.valid, sample.reason
        assert math.hypot(sample.pose.x - pose[0], sample.pose.y - pose[1]) < 0.3
        assert abs(math.degrees(
            (sample.pose.theta - pose[2] + math.pi) % (2 * math.pi) - math.pi)) < 1.5

    def test_latency_compensation_shifts_the_timestamp(self, config, ground_plane):
        cam = SyntheticOverheadCamera(config.camera, config.marker,
                                      rng=np.random.default_rng(2))
        stamp, frame = cam.render((0, 0, 0), 5.0, allow_dropout=False)
        oracle = OverheadOracle(ground_plane, config.marker, config.oracle,
                                config.camera)
        sample = oracle.measure(frame, stamp)
        # The frame was exposed at t = 5.0 and received one latency later.
        assert sample.t == pytest.approx(5.0, abs=config.camera.timestamp_jitter_s * 4)

    def test_missing_marker_is_reported_not_invented(self, config, ground_plane):
        oracle = OverheadOracle(ground_plane, config.marker, config.oracle,
                                config.camera)
        blank = np.full((config.camera.height, config.camera.width), 170, np.uint8)
        sample = oracle.measure(blank, 0.0)
        assert not sample.valid
        assert sample.pose is None
        assert sample.reason == "no_marker"
        assert oracle.stats.rejected["no_marker"] == 1

    def test_rejected_frames_leave_a_gap_rather_than_a_fake_sample(self, config,
                                                                   ground_plane):
        cam = SyntheticOverheadCamera(config.camera, config.marker,
                                      rng=np.random.default_rng(3))
        oracle = OverheadOracle(ground_plane, config.marker, config.oracle,
                                config.camera)
        samples = []
        blank = np.full((config.camera.height, config.camera.width), 170, np.uint8)
        for i in range(10):
            if i in (4, 5):
                samples.append(oracle.measure(blank, i * 0.1))
            else:
                _, frame = cam.render((i * 2.0, 0.0, 0.0), i * 0.1, allow_dropout=False)
                samples.append(oracle.measure(frame, i * 0.1))
        traj = oracle.to_trajectory(samples)
        assert len(traj) == 8
        assert oracle.largest_gap_s(samples) == pytest.approx(0.3, abs=0.02)

    def test_both_modes_agree_to_within_a_centimetre(self, quiet_config, ground_plane):
        """They share the calibration but nothing else, so agreement is evidence."""
        cam = SyntheticOverheadCamera(quiet_config.camera, quiet_config.marker,
                                      rng=np.random.default_rng(4))
        _, frame = cam.render((70.0, 40.0, 1.1), 0.0, allow_dropout=False)
        results = {}
        for mode in ("homography", "pnp"):
            cfg = copy.deepcopy(quiet_config.oracle)
            cfg.mode = mode
            oracle = OverheadOracle(ground_plane, quiet_config.marker, cfg,
                                    quiet_config.camera)
            s = oracle.measure(frame, 0.0)
            assert s.valid, f"{mode}: {s.reason}"
            results[mode] = s.pose
        gap = math.hypot(results["homography"].x - results["pnp"].x,
                         results["homography"].y - results["pnp"].y)
        assert gap < 1.5

    def test_marker_mount_offset_is_removed(self, quiet_config, ground_plane):
        """A marker mounted off-centre must not shift the reported robot pose."""
        cfg = copy.deepcopy(quiet_config)
        cfg.marker.offset_x_cm = 6.0
        cfg.marker.yaw_offset_deg = 25.0
        cam = SyntheticOverheadCamera(cfg.camera, cfg.marker,
                                      rng=np.random.default_rng(5))
        oracle = OverheadOracle(ground_plane, cfg.marker, cfg.oracle, cfg.camera)
        pose = (40.0, -20.0, 0.6)
        stamp, frame = cam.render(pose, 0.0, allow_dropout=False)
        sample = oracle.measure(frame, stamp)
        assert sample.valid
        assert math.hypot(sample.pose.x - pose[0], sample.pose.y - pose[1]) < 0.4
        assert abs(math.degrees(sample.pose.theta - pose[2])) < 1.5

    def test_calibration_error_shows_up_as_position_error(self, quiet_config):
        """A mis-calibrated oracle must be wrong, not quietly self-consistent."""
        truth = GroundPlane.from_config(quiet_config.camera)
        wrong_cam = copy.deepcopy(quiet_config.camera)
        wrong_cam.tilt_x_deg += 1.0
        believed = GroundPlane.from_config(wrong_cam)

        cam = SyntheticOverheadCamera(quiet_config.camera, quiet_config.marker,
                                      ground_plane=truth, rng=np.random.default_rng(6))
        oracle = OverheadOracle(believed, quiet_config.marker, quiet_config.oracle,
                                quiet_config.camera)
        stamp, frame = cam.render((0.0, 0.0, 0.0), 0.0, allow_dropout=False)
        sample = oracle.measure(frame, stamp)
        assert sample.valid
        # 1 deg of tilt error at 245 cm is about 4 cm on the floor.
        assert 2.0 < math.hypot(sample.pose.x, sample.pose.y) < 7.0
