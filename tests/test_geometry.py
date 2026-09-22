"""Planar geometry and the noise-corrected path length."""

from __future__ import annotations

import math

import numpy as np
import pytest

from motion_oracle.geometry import (angle_diff, cross_track_error,
                                    estimate_position_noise, measured_path_length,
                                    path_length, se2_compose, se2_inverse,
                                    se2_relative, transform_points, umeyama_se2,
                                    unwrap_angle, wrap_angle)


class TestAngles:
    @pytest.mark.parametrize("value,expected", [
        (0.0, 0.0), (math.pi, math.pi), (-math.pi, math.pi),
        (3 * math.pi, math.pi), (2 * math.pi, 0.0), (-3 * math.pi / 2, math.pi / 2),
    ])
    def test_wrap_to_half_open_interval(self, value, expected):
        assert wrap_angle(value) == pytest.approx(expected, abs=1e-12)

    def test_wrap_is_vectorised(self):
        out = wrap_angle(np.array([0.0, 3 * math.pi, -3 * math.pi]))
        assert out.shape == (3,)
        assert np.allclose(np.abs(out), [0.0, math.pi, math.pi])

    def test_unwrap_accumulates_past_pi(self):
        """A 720 deg turn must read as 720 deg, not as zero."""
        wrapped = wrap_angle(np.linspace(0, 4 * math.pi, 200))
        assert unwrap_angle(wrapped)[-1] == pytest.approx(4 * math.pi, abs=1e-6)

    def test_angle_diff_takes_the_short_way(self):
        assert angle_diff(math.radians(179), math.radians(-179)) == pytest.approx(
            math.radians(-2), abs=1e-9)


class TestSE2:
    def test_inverse_cancels(self):
        pose = (1.3, -4.2, 0.77)
        assert se2_compose(pose, se2_inverse(*pose)) == pytest.approx((0, 0, 0), abs=1e-12)

    def test_relative_pose(self):
        a = (10.0, 5.0, 0.5)
        b = (13.0, 9.0, 1.1)
        assert se2_compose(a, se2_relative(a, b)) == pytest.approx(b, abs=1e-12)

    def test_umeyama_recovers_a_known_transform(self):
        src = np.array([[0, 0], [10, 0], [10, 7], [0, 7], [4, 3]], dtype=float)
        pose = (31.0, -17.5, 0.91)
        est, scale = umeyama_se2(src, transform_points(pose, src))
        assert est == pytest.approx(pose, abs=1e-9)
        assert scale == pytest.approx(1.0)

    def test_umeyama_without_scale_does_not_absorb_a_scale_error(self):
        """The property the acceptance pipeline depends on.

        A 3 % wheel-radius error shows up as a 3 % scale difference between the
        trajectories. A rigid fit must leave that as residual error rather than
        fitting it away, or the whole test would be blind to the fault.
        """
        src = np.array([[0, 0], [50, 0], [50, 50], [0, 50]], dtype=float)
        dst = src * 1.03
        (pose, scale) = umeyama_se2(src, dst, with_scale=False)
        assert scale == 1.0
        residual = np.linalg.norm(transform_points(pose, src) - dst, axis=1)
        assert residual.max() > 0.5

    def test_umeyama_with_scale_finds_it(self):
        src = np.array([[0, 0], [50, 0], [50, 50], [0, 50]], dtype=float)
        _, scale = umeyama_se2(src, src * 1.03, with_scale=True)
        assert scale == pytest.approx(1.03, rel=1e-9)

    def test_umeyama_rejects_mismatched_input(self):
        with pytest.raises(ValueError):
            umeyama_se2(np.zeros((3, 2)), np.zeros((4, 2)))


class TestCrossTrack:
    def test_sign_is_left_positive(self):
        err = cross_track_error([1.0], [2.0], (0, 0), (10, 0))
        assert err[0] == pytest.approx(2.0)
        err = cross_track_error([1.0], [-2.0], (0, 0), (10, 0))
        assert err[0] == pytest.approx(-2.0)

    def test_degenerate_line_falls_back_to_distance(self):
        err = cross_track_error([3.0], [4.0], (0, 0), (0, 0))
        assert err[0] == pytest.approx(5.0)


class TestPathLength:
    """The distance metrics rest on these, so they get the most attention."""

    def test_exact_on_clean_data(self):
        assert path_length([0, 3, 3], [0, 0, 4]) == pytest.approx(7.0)

    def test_naive_length_is_badly_biased_by_noise(self):
        """Documents the problem measured_path_length exists to solve."""
        rng = np.random.default_rng(0)
        x = np.concatenate([np.arange(100) * 1.0, np.full(60, 99.0)])
        y = np.zeros_like(x)
        naive = path_length(x + rng.normal(0, 0.05, len(x)),
                            y + rng.normal(0, 0.05, len(y)))
        assert naive > 103.0          # true length is 99 cm

    def test_corrected_length_is_nearly_unbiased(self):
        rng = np.random.default_rng(1)
        x = np.concatenate([np.arange(100) * 1.0, np.full(60, 99.0)])
        y = np.zeros_like(x)
        errors = []
        for _ in range(12):
            est = measured_path_length(x + rng.normal(0, 0.05, len(x)),
                                       y + rng.normal(0, 0.05, len(y)))
            errors.append(est / 99.0 - 1.0)
        assert abs(float(np.mean(errors))) < 0.01      # under 1 % bias

    def test_a_stationary_robot_travels_nowhere(self):
        """The failure that mattered most: 2 s of standing still read as 14 cm."""
        rng = np.random.default_rng(2)
        x = np.full(160, 5.0) + rng.normal(0, 0.05, 160)
        y = rng.normal(0, 0.05, 160)
        assert path_length(x, y) > 10.0                 # the naive answer
        assert measured_path_length(x, y) < 0.5         # the corrected one

    def test_corrected_length_survives_curvature(self):
        radius, n = 30.0, 190
        th = np.linspace(0, 2 * math.pi, n)
        rng = np.random.default_rng(3)
        est = measured_path_length(radius * np.cos(th) + rng.normal(0, 0.05, n),
                                   radius * np.sin(th) + rng.normal(0, 0.05, n))
        assert est == pytest.approx(2 * math.pi * radius, rel=0.01)

    def test_noise_is_estimated_from_the_data(self):
        rng = np.random.default_rng(4)
        x = np.arange(300) * 0.5 + rng.normal(0, 0.08, 300)
        y = rng.normal(0, 0.08, 300)
        assert estimate_position_noise(x, y) == pytest.approx(0.08, rel=0.3)

    def test_short_input_is_handled(self):
        assert measured_path_length([1.0], [1.0]) == 0.0
        assert path_length([], []) == 0.0
