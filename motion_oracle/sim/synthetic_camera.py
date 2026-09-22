"""A synthetic overhead camera that renders real ArUco markers.

This is what lets the whole project be run, tested and demonstrated with no
hardware, without turning the vision code into a mock. The renderer produces an
actual 8-bit image: textured floor, a printed marker warped by the true
projective geometry, lens distortion, sensor noise, motion blur and dropped
frames. :class:`~motion_oracle.vision.oracle.OverheadOracle` then runs on those
pixels exactly as it would on a frame from the Pi camera.

The renderer and the oracle are kept honest by construction: they are given
*separate* :class:`GroundPlane` objects. In the default case both describe the
same camera, but a study can hand the oracle a deliberately mis-calibrated
plane and measure what calibration error costs - see
``experiments/oracle_accuracy.py``.

Rendering shortcut, and why it is safe
--------------------------------------
The marker's four corners are projected with the full distortion model, then a
local homography maps the printed marker image onto those four pixels. Across a
~60 px marker the residual difference between that local homography and the
true distorted mapping is well under a hundredth of a pixel for any realistic
lens, while a full-frame distortion remap would cost ~50x more per frame. The
corners - the only thing the detector localises - are exact.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from ..geometry import se2_compose, transform_points
from ..vision.ground_plane import GroundPlane
from ..vision.markers import generate_marker

#: One sub-exposure: its weight in the average, and the pose it was taken at.
WeightedPose = Tuple[float, Tuple[float, float, float]]

_MARKER_SRC_PX = 480
_MARKER_BORDER_PX = 72          # quiet zone, 1.5 modules for a 4x4 marker


@dataclass
class RenderStats:
    """Accounting for what the renderer did, mirroring the oracle's own stats."""

    frames: int = 0
    dropped: int = 0
    off_screen: int = 0

    def to_dict(self) -> Dict:
        return {"frames": self.frames, "dropped": self.dropped,
                "off_screen": self.off_screen}


class SyntheticOverheadCamera:
    """Renders overhead frames of a robot carrying an ArUco marker."""

    def __init__(self, camera_cfg, marker_cfg, ground_plane: Optional[GroundPlane] = None,
                 rng: Optional[np.random.Generator] = None,
                 exposure_s: float = 0.006, subframes: int = 5,
                 full_frame_noise: bool = False):
        self.cam = camera_cfg
        self.marker = marker_cfg
        self.rng = rng if rng is not None else np.random.default_rng()
        self.plane = ground_plane or GroundPlane.from_config(camera_cfg)
        self.exposure_s = float(exposure_s)
        self.subframes = max(1, int(subframes))
        # Per-frame shot noise over 1.3 Mpx costs ~16 ms and only affects the
        # measurement where the marker is; by default it is drawn over the
        # marker neighbourhood only. The static background already carries
        # baked-in speckle so the detector still sees a textured scene.
        # Set ``full_frame_noise=True`` for a fully faithful (slower) frame.
        self.full_frame_noise = bool(full_frame_noise)
        self.stats = RenderStats()
        self._noise_roi: Optional[Tuple[int, int, int, int]] = None

        src = generate_marker(marker_cfg.marker_id, side_px=_MARKER_SRC_PX,
                              dictionary=marker_cfg.dictionary,
                              border_px=_MARKER_BORDER_PX)
        self._marker_src = src
        total_px = src.shape[0]
        # Physical half-width of the *printed sheet*, marker plus quiet zone.
        self._half_cm = 0.5 * marker_cfg.size_cm * (total_px / float(_MARKER_SRC_PX))
        h = self._half_cm
        # Source-image corners in (col, row), matching marker-frame corners
        # (-h,+h), (+h,+h), (+h,-h), (-h,-h): image rows increase downward while
        # marker y increases upward, hence the flip.
        self._src_quad = np.array([[0.0, 0.0],
                                   [total_px - 1.0, 0.0],
                                   [total_px - 1.0, total_px - 1.0],
                                   [0.0, total_px - 1.0]], dtype=np.float32)
        self._marker_quad_cm = np.array([[-h, h], [h, h], [h, -h], [-h, -h]], dtype=float)
        self._mount = (float(marker_cfg.offset_x_cm), float(marker_cfg.offset_y_cm),
                       math.radians(float(marker_cfg.yaw_offset_deg)))
        self._background = self._make_background()

    # ---------------------------------------------------------- background

    def _make_background(self) -> np.ndarray:
        """A plausible lab floor: low-frequency mottling, speckle and vignetting.

        Texture is not decoration. A perfectly flat grey field makes ArUco's
        adaptive threshold behave unrealistically well, and it would make the
        synthetic detection rate a meaningless number.
        """
        h, w = int(self.cam.height), int(self.cam.width)
        rng = np.random.default_rng(20260921)   # fixed: the floor does not change
        coarse = rng.normal(0.0, 1.0, (max(2, h // 32), max(2, w // 32))).astype(np.float32)
        coarse = cv2.resize(coarse, (w, h), interpolation=cv2.INTER_CUBIC)
        coarse = cv2.GaussianBlur(coarse, (0, 0), 9.0)
        coarse *= 14.0 / max(1e-6, float(coarse.std()))

        speckle = rng.normal(0.0, 4.0, (h, w)).astype(np.float32)
        base = 168.0 + coarse + speckle

        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        r = np.hypot((xx - w / 2.0) / (w / 2.0), (yy - h / 2.0) / (h / 2.0))
        vignette = 1.0 - 0.22 * np.clip(r, 0.0, 1.6) ** 2
        return np.clip(base * vignette, 0, 255).astype(np.uint8)

    # -------------------------------------------------------------- render

    def marker_corners_cm(self, robot_pose: Tuple[float, float, float]) -> np.ndarray:
        """Floor-frame ``(4, 3)`` corners of the printed sheet for a robot pose."""
        marker_pose = se2_compose(tuple(robot_pose), self._mount)
        xy = transform_points(marker_pose, self._marker_quad_cm)
        z = np.full((4, 1), float(self.marker.height_cm))
        return np.hstack([xy, z])

    def project_marker(self, robot_pose: Tuple[float, float, float]) -> np.ndarray:
        """Distorted pixel positions of the four printed-sheet corners."""
        return self.plane.plane_to_pixel(self.marker_corners_cm(robot_pose))

    def render(self, robot_pose: Tuple[float, float, float], t: float,
               body_twist: Tuple[float, float] = (0.0, 0.0),
               allow_dropout: bool = True) -> Tuple[Optional[float], Optional[np.ndarray]]:
        """Render one frame.

        Returns ``(timestamp, image)``. A dropped frame returns ``(None, None)``
        so the caller sees a real gap rather than a duplicated sample - the
        oracle's coverage check depends on that distinction being preserved.
        """
        self.stats.frames += 1
        if allow_dropout and self.cam.dropout_rate > 0 and \
                self.rng.random() < self.cam.dropout_rate:
            self.stats.dropped += 1
            return None, None

        frame = self._background.copy()
        self._noise_roi = None
        drawn = self._draw_exposure(frame, self._exposure_poses(robot_pose, body_twist))
        if not drawn:
            self.stats.off_screen += 1

        self._add_sensor_noise(frame)

        stamp = float(t)
        if self.cam.timestamp_jitter_s > 0:
            stamp += float(self.rng.normal(0.0, self.cam.timestamp_jitter_s))
        # The frame is *received* one pipeline latency after it was exposed.
        return stamp + float(self.cam.latency_s), frame

    def _add_sensor_noise(self, frame: np.ndarray) -> None:
        """Additive read noise, over the whole frame or just the marker region."""
        sigma = float(self.cam.pixel_noise_std) * 8.0   # config is in "noise units"
        if sigma <= 0:
            return
        if self.full_frame_noise or self._noise_roi is None:
            region = frame
        else:
            x0, y0, x1, y1 = self._noise_roi
            region = frame[y0:y1, x0:x1]
        noise = self.rng.normal(0.0, sigma, region.shape)
        region[...] = np.clip(region.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    def _exposure_poses(self, pose: Tuple[float, float, float],
                        twist: Tuple[float, float]) -> List[WeightedPose]:
        """Sub-poses spanning the exposure window, for motion blur."""
        v, w = twist
        stationary = abs(v) < 1e-6 and abs(w) < 1e-6
        if not self.cam.motion_blur or self.exposure_s <= 0 or stationary:
            return [(1.0, tuple(pose))]
        n = self.subframes
        weight = 1.0 / n
        out = []
        for i in range(n):
            dt = (i / (n - 1.0) - 0.5) * self.exposure_s if n > 1 else 0.0
            x, y, th = pose
            # Straight-line approximation over one exposure: at 6 ms even a fast
            # spin covers under half a degree, so the arc term is irrelevant.
            out.append((weight, (x + v * dt * math.cos(th),
                                 y + v * dt * math.sin(th),
                                 th + w * dt)))
        return out

    def _draw_exposure(self, frame: np.ndarray,
                       poses: List[WeightedPose]) -> bool:
        """Composite all sub-exposures of one frame in a single pass.

        Motion blur is the *average* of the sub-exposures, so the marker and its
        coverage are accumulated in float and blended against the background
        exactly once. Alpha-blending each sub-exposure in turn - the obvious
        implementation - is wrong:  with five sub-frames at weight 0.2 a fully
        covered pixel ends up at ``1 - 0.8**5 = 0.67`` of the marker value, so
        black modules render around 55 instead of 0. That third of the contrast
        is enough to cost real detections at the edge of the arena, which is a
        rendering artefact masquerading as a perception result.
        """
        quads = []
        for weight, pose in poses:
            quad = self.project_marker(pose)
            if np.all(np.isfinite(quad)):
                quads.append((float(weight), quad))
        if not quads:
            return False

        h, w = frame.shape[:2]
        pad = 3
        all_pts = np.vstack([q for _, q in quads])
        x0 = max(0, int(math.floor(float(all_pts[:, 0].min()))) - pad)
        y0 = max(0, int(math.floor(float(all_pts[:, 1].min()))) - pad)
        x1 = min(w, int(math.ceil(float(all_pts[:, 0].max()))) + pad)
        y1 = min(h, int(math.ceil(float(all_pts[:, 1].max()))) + pad)
        if x1 - x0 < 4 or y1 - y0 < 4:
            return False

        size = (x1 - x0, y1 - y0)
        ones = np.full_like(self._marker_src, 255)
        colour = np.zeros((size[1], size[0]), dtype=np.float32)
        alpha = np.zeros((size[1], size[0]), dtype=np.float32)
        total = sum(weight for weight, _ in quads) or 1.0

        for weight, quad in quads:
            dst = (quad - np.array([x0, y0], dtype=float)).astype(np.float32)
            H = cv2.getPerspectiveTransform(self._src_quad, dst)
            warped = cv2.warpPerspective(self._marker_src, H, size, flags=cv2.INTER_LINEAR,
                                         borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            mask = cv2.warpPerspective(ones, H, size, flags=cv2.INTER_LINEAR,
                                       borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            m = mask.astype(np.float32) / 255.0 * (weight / total)
            colour += warped.astype(np.float32) * m
            alpha += m

        alpha = np.clip(alpha, 0.0, 1.0)
        roi = frame[y0:y1, x0:x1].astype(np.float32)
        frame[y0:y1, x0:x1] = np.clip(roi * (1.0 - alpha) + colour, 0, 255).astype(np.uint8)

        # Noise must cover the marker and a ring of background around it: the
        # detector's adaptive threshold samples both.
        margin = 24
        self._noise_roi = (max(0, x0 - margin), max(0, y0 - margin),
                           min(w, x1 + margin), min(h, y1 + margin))
        return True

    # ------------------------------------------------------------ sampling

    def frame_times(self, t_start: float, t_end: float) -> np.ndarray:
        """Exposure times of the frames the camera would capture over a window."""
        period = 1.0 / float(self.cam.rate_hz)
        n = max(0, int(math.floor((t_end - t_start) / period)) + 1)
        return t_start + period * np.arange(n)
