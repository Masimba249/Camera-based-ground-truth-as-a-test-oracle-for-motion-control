"""A synthetic forward-looking stereo pair, for exercising the on-robot VO.

The scene is a textured floor inside a textured room. ORB finds hundreds of
corners on both, the stereo disparity is genuine perspective geometry rather
than a constant, and a robot driving across it produces exactly the feature flow
the matcher has to cope with.

The walls are not decoration. A floor-only scene is *coplanar*, and coplanar
points are a degenerate configuration for ``solvePnP``: the pose is only
determined up to a homography ambiguity, and the recovered translation drifts in
scale. Measured on this renderer, a floor-only version of the scene under-reads
a 100 cm drive by about 7 %, while the same pipeline with walls in view gets
within a few per cent. That degeneracy is a property of the geometry, not of the
simulator, so a real rig pointed at a featureless floor would suffer it too -
which is worth knowing before mounting the camera.

Rendering is a plane-to-image homography per eye and per surface. For a flat
floor and flat walls that is not an approximation, it is the exact projective
mapping, so the disparity between the two rendered images carries the true
baseline and the VO recovers metric scale from it rather than from anything the
simulator hands it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

from ..vision.stereo_vo import StereoFrame

_TEXTURE_PX = 1600
_TEXTURE_SPAN_CM = 500.0          # the texture tile covers 5 m x 5 m of floor


def _floor_texture(seed: int = 20260921) -> np.ndarray:
    """A richly textured floor: speckle, blobs and edges for ORB to latch onto."""
    rng = np.random.default_rng(seed)
    n = _TEXTURE_PX
    coarse = rng.normal(0.0, 1.0, (n // 16, n // 16)).astype(np.float32)
    coarse = cv2.resize(coarse, (n, n), interpolation=cv2.INTER_CUBIC)
    coarse = cv2.GaussianBlur(coarse, (0, 0), 6.0)
    coarse *= 26.0 / max(1e-6, float(coarse.std()))

    fine = rng.normal(0.0, 16.0, (n, n)).astype(np.float32)
    fine = cv2.GaussianBlur(fine, (0, 0), 1.1)

    img = 150.0 + coarse + fine
    # Scatter high-contrast blobs: a floor of pure noise gives ORB corners that
    # are all equally weak, which is not how a real floor behaves.
    for _ in range(900):
        cx, cy = rng.integers(0, n, 2)
        r = int(rng.integers(3, 11))
        shade = float(rng.uniform(40, 230))
        cv2.circle(img, (int(cx), int(cy)), r, shade, -1, lineType=cv2.LINE_AA)
    return np.clip(img, 0, 255).astype(np.uint8)


@dataclass
class StereoMount:
    """Where the stereo rig sits on the robot."""

    height_cm: float = 14.0        # above the floor
    pitch_deg: float = 12.0        # nose-down; shallow enough to keep walls in view
    forward_cm: float = 6.0        # ahead of the wheel-axle centre


class SyntheticStereoCamera:
    """Renders a rectified stereo pair of the floor from a robot pose."""

    def __init__(self, stereo_cfg, mount: Optional[StereoMount] = None,
                 rng: Optional[np.random.Generator] = None, seed: int = 20260921,
                 room_half_cm: float = 260.0):
        self.cfg = stereo_cfg
        self.mount = mount or StereoMount()
        #: Half-width of the textured room. Walls give the scene the
        #: non-coplanar structure that PnP needs to be well conditioned.
        self.room_half_cm = float(room_half_cm)
        self.rng = rng if rng is not None else np.random.default_rng()
        self.texture = _floor_texture(seed)
        self.K = np.array([[stereo_cfg.fx, 0.0, stereo_cfg.cx],
                           [0.0, stereo_cfg.fy, stereo_cfg.cy],
                           [0.0, 0.0, 1.0]], dtype=np.float64)
        self.size = (int(stereo_cfg.width), int(stereo_cfg.height))
        # World (cm) -> texture pixel. The tile is centred on the floor origin.
        scale = _TEXTURE_PX / _TEXTURE_SPAN_CM
        self._world_to_texture = np.array(
            [[scale, 0.0, _TEXTURE_PX / 2.0],
             [0.0, -scale, _TEXTURE_PX / 2.0],
             [0.0, 0.0, 1.0]], dtype=np.float64)

    # ----------------------------------------------------------- geometry

    def _camera_pose(self, robot_pose: Tuple[float, float, float], eye: str):
        """World-to-camera rotation and translation for one eye."""
        x, y, theta = robot_pose
        pitch = math.radians(self.mount.pitch_deg)
        # Camera axes expressed in world coordinates.
        forward = np.array([math.cos(theta) * math.cos(pitch),
                            math.sin(theta) * math.cos(pitch),
                            -math.sin(pitch)], dtype=float)
        right = np.array([math.sin(theta), -math.cos(theta), 0.0], dtype=float)
        down = np.cross(forward, right)
        down /= np.linalg.norm(down)

        half = 0.5 * self.cfg.baseline_cm
        offset = (-half if eye == "left" else half)
        centre = np.array([x + self.mount.forward_cm * math.cos(theta) + offset * right[0],
                           y + self.mount.forward_cm * math.sin(theta) + offset * right[1],
                           self.mount.height_cm], dtype=float)

        R_wc = np.column_stack([right, down, forward])   # camera axes in world
        R_cw = R_wc.T                                    # world -> camera
        t = -R_cw @ centre
        return R_cw, t

    def _floor_homography(self, R: np.ndarray, t: np.ndarray) -> np.ndarray:
        """Texture pixels -> image pixels, via the floor plane z = 0."""
        world_to_image = self.K @ np.column_stack([R[:, 0], R[:, 1], t])
        return world_to_image @ np.linalg.inv(self._world_to_texture)

    def _wall_homography(self, R: np.ndarray, t: np.ndarray,
                         origin: np.ndarray, e1: np.ndarray,
                         e2: np.ndarray) -> np.ndarray:
        """Texture pixels -> image pixels, via a plane through ``origin``."""
        plane_to_image = self.K @ np.column_stack([R @ e1, R @ e2, R @ origin + t])
        scale = _TEXTURE_PX / _TEXTURE_SPAN_CM
        # Plane coordinates (cm) -> texture pixels, with an offset so different
        # walls sample different parts of the tile and do not look identical.
        plane_to_texture = np.array([[scale, 0.0, _TEXTURE_PX * 0.5],
                                     [0.0, -scale, _TEXTURE_PX * 0.75],
                                     [0.0, 0.0, 1.0]], dtype=np.float64)
        return plane_to_image @ np.linalg.inv(plane_to_texture)

    def _visible_wall(self, R: np.ndarray, t: np.ndarray, centre: np.ndarray):
        """Pick the room wall the camera is facing, as ``(origin, e1, e2)``.

        Only one wall is rendered. Depth-sorting several would mean writing a
        renderer, and one wall is all the non-coplanar structure the VO needs.
        """
        forward = R[2, :]                      # camera z axis, in world
        best = None
        best_score = 0.2
        w = self.room_half_cm
        walls = [
            (np.array([w, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])),
            (np.array([-w, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])),
            (np.array([0.0, w, 0.0]), np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])),
            (np.array([0.0, -w, 0.0]), np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])),
        ]
        for origin, e1, e2 in walls:
            to_wall = origin - centre
            distance = float(np.dot(to_wall, forward))
            if distance <= 10.0:
                continue
            score = distance / (np.linalg.norm(to_wall) + 1e-9)
            if score > best_score:
                best_score = score
                best = (origin, e1, e2)
        return best

    def _front_mask(self, H: np.ndarray) -> np.ndarray:
        """Pixels whose ray meets the plane *in front of* the camera.

        Without this the floor warp also paints the region above the horizon,
        with a mirrored copy of the floor behind the camera - a nonsense image
        that ORB would happily find features in.
        """
        try:
            H_inv = np.linalg.inv(H)
        except np.linalg.LinAlgError:
            return np.zeros((self.size[1], self.size[0]), dtype=bool)
        w, h = self.size
        xs, ys = np.meshgrid(np.arange(w, dtype=np.float64),
                             np.arange(h, dtype=np.float64))
        depth = H_inv[2, 0] * xs + H_inv[2, 1] * ys + H_inv[2, 2]
        return depth > 0

    # ------------------------------------------------------------- render

    def render(self, robot_pose: Tuple[float, float, float], t: float) -> StereoFrame:
        """Render one stereo pair at ``robot_pose``."""
        images = []
        for eye in ("left", "right"):
            R, tvec = self._camera_pose(robot_pose, eye)
            centre = -R.T @ tvec

            img = np.full((self.size[1], self.size[0]), 40, dtype=np.uint8)
            wall = self._visible_wall(R, tvec, centre)
            if wall is not None:
                H_wall = self._wall_homography(R, tvec, *wall)
                img = cv2.warpPerspective(self.texture, H_wall, self.size,
                                          flags=cv2.INTER_LINEAR,
                                          borderMode=cv2.BORDER_CONSTANT,
                                          borderValue=40)
                # Walls are further away and dimmer than the lit floor.
                img = (img.astype(np.float32) * 0.72 + 18).astype(np.uint8)

            H_floor = self._floor_homography(R, tvec)
            floor = cv2.warpPerspective(self.texture, H_floor, self.size,
                                        flags=cv2.INTER_LINEAR,
                                        borderMode=cv2.BORDER_CONSTANT, borderValue=40)
            mask = self._front_mask(H_floor)
            img = np.where(mask, floor, img)

            if self.cfg.feature_noise_px > 0:
                noise = self.rng.normal(0.0, 3.0, img.shape)
                img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
            images.append(np.ascontiguousarray(img))
        return StereoFrame(t=float(t), left=images[0], right=images[1])

    def frame_times(self, t_start: float, t_end: float) -> np.ndarray:
        period = 1.0 / float(self.cfg.rate_hz)
        n = max(0, int(math.floor((t_end - t_start) / period)) + 1)
        return t_start + period * np.arange(n)
