"""Camera-to-floor geometry: the metric backbone of the oracle.

Frames
------
**Floor frame (F)** - the measurement frame the whole project reports in.
Origin somewhere convenient on the floor, ``x`` and ``y`` in the floor plane in
centimetres, ``z`` up. This is the frame a tape measure lives in.

**Camera frame (C)** - OpenCV convention: ``x`` right, ``y`` down, ``z`` along
the optical axis. A point maps as ``p_C = R @ p_F + t``.

Why this module exists
----------------------
A naive overhead tracker maps pixels to the floor with a single homography
fitted on floor-level reference points, then reports the marker centre as if
the marker were lying on the floor. It is not - it is on top of the robot. With
the camera 245 cm up and a marker 12 cm high, a robot 100 cm off the optical
axis is reported ~5 cm away from where it is, and the error grows linearly with
off-axis distance. That is larger than the tolerances this project is trying to
police, and it is a *systematic* error, so averaging over runs will not remove
it.

:meth:`GroundPlane.pixel_to_plane` therefore intersects the back-projected ray
with the plane at the marker's actual height and then drops it vertically onto
the floor. :meth:`GroundPlane.homography_for_height` gives the equivalent
closed-form homography, which is what the fast path uses.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import cv2
import numpy as np

from .calibration import CameraIntrinsics, detect_charuco


@dataclass
class PlaneFitReport:
    """Evidence that a ground-plane calibration is good enough to measure with."""

    n_points: int
    rms_px: float
    max_px: float
    rms_cm: float
    max_cm: float
    method: str = "solvepnp"

    def summary(self) -> str:
        return (f"ground plane [{self.method}]: {self.n_points} points, "
                f"reprojection RMS {self.rms_px:.3f} px (max {self.max_px:.3f}), "
                f"floor residual RMS {self.rms_cm:.3f} cm (max {self.max_cm:.3f})")

    def to_dict(self) -> Dict:
        return {"n_points": self.n_points, "rms_px": self.rms_px, "max_px": self.max_px,
                "rms_cm": self.rms_cm, "max_cm": self.max_cm, "method": self.method}


def _rot_x(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=float)


def _rot_y(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=float)


def _rot_z(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=float)


# A camera looking straight down with its image x-axis along floor +x. The
# image y-axis then runs along floor -y (moving up the image moves you towards
# +y on the floor) and the optical axis along floor -z.
_LOOKING_DOWN = np.array([[1.0, 0.0, 0.0],
                          [0.0, -1.0, 0.0],
                          [0.0, 0.0, -1.0]], dtype=float)


@dataclass
class GroundPlane:
    """Extrinsic pose of the camera relative to the floor frame."""

    R: np.ndarray
    t: np.ndarray
    intrinsics: CameraIntrinsics
    fit: Optional[PlaneFitReport] = None
    meta: Dict = field(default_factory=dict)

    def __post_init__(self):
        self.R = np.asarray(self.R, dtype=float).reshape(3, 3)
        self.t = np.asarray(self.t, dtype=float).reshape(3)
        # Guard against a silently non-orthonormal rotation sneaking in from a
        # hand-edited calibration file.
        err = float(np.max(np.abs(self.R @ self.R.T - np.eye(3))))
        if err > 1e-6:
            raise ValueError(f"R is not orthonormal (deviation {err:.2e})")

    # -------------------------------------------------------- constructors

    @classmethod
    def from_rt(cls, rvec, tvec, intrinsics: CameraIntrinsics,
                fit: Optional[PlaneFitReport] = None, **meta) -> "GroundPlane":
        R, _ = cv2.Rodrigues(np.asarray(rvec, dtype=float).reshape(3, 1))
        return cls(R=R, t=np.asarray(tvec, dtype=float).reshape(3),
                   intrinsics=intrinsics, fit=fit, meta=dict(meta))

    @classmethod
    def from_mount(cls, intrinsics: CameraIntrinsics, height_cm: float,
                   tilt_x_deg: float = 0.0, tilt_y_deg: float = 0.0,
                   yaw_deg: float = 0.0, origin_x_cm: float = 0.0,
                   origin_y_cm: float = 0.0) -> "GroundPlane":
        """Build extrinsics from a nominal mounting description.

        Used by the synthetic rig and as the initial guess for a real
        calibration. On real hardware the tilts are never known in advance -
        they come out of :meth:`from_board_image`.
        """
        R = (_rot_z(math.radians(yaw_deg))
             @ _rot_y(math.radians(tilt_y_deg))
             @ _rot_x(math.radians(tilt_x_deg))
             @ _LOOKING_DOWN)
        camera_in_floor = np.array([origin_x_cm, origin_y_cm, height_cm], dtype=float)
        t = -R @ camera_in_floor
        return cls(R=R, t=t, intrinsics=intrinsics,
                   meta={"method": "mount", "height_cm": height_cm})

    @classmethod
    def from_config(cls, camera_cfg,
                    intrinsics: Optional[CameraIntrinsics] = None) -> "GroundPlane":
        intr = intrinsics or CameraIntrinsics.from_config(camera_cfg)
        return cls.from_mount(intr, camera_cfg.height_cm, camera_cfg.tilt_x_deg,
                              camera_cfg.tilt_y_deg, camera_cfg.yaw_deg,
                              camera_cfg.origin_x_cm, camera_cfg.origin_y_cm)

    @classmethod
    def from_correspondences(cls, pixels, floor_points_cm,
                             intrinsics: CameraIntrinsics) -> "GroundPlane":
        """Fit extrinsics from measured floor points and their pixel locations.

        ``floor_points_cm`` may be ``(N, 2)`` (assumed on the floor, z = 0) or
        ``(N, 3)``. This is the tape-measure route: stick four or more markers
        on the floor, measure their coordinates, click them in one image.
        """
        pix = np.asarray(pixels, dtype=np.float64).reshape(-1, 2)
        pts = np.asarray(floor_points_cm, dtype=np.float64).reshape(len(pix), -1)
        if pts.shape[1] == 2:
            pts = np.column_stack([pts, np.zeros(len(pts))])
        if len(pts) < 4:
            raise ValueError("need at least 4 point correspondences")

        planar = bool(np.allclose(pts[:, 2], pts[0, 2]))
        flags = cv2.SOLVEPNP_IPPE if planar and len(pts) >= 4 else cv2.SOLVEPNP_ITERATIVE
        ok, rvec, tvec = cv2.solvePnP(pts.reshape(-1, 1, 3), pix.reshape(-1, 1, 2),
                                      intrinsics.K, intrinsics.D, flags=flags)
        if not ok:
            raise RuntimeError("solvePnP failed on the ground-plane correspondences")
        rvec, tvec = cv2.solvePnPRefineLM(pts.reshape(-1, 1, 3), pix.reshape(-1, 1, 2),
                                          intrinsics.K, intrinsics.D, rvec, tvec)
        plane = cls.from_rt(rvec, tvec, intrinsics, method="correspondences")
        plane.fit = plane.residual_report(pix, pts, method="correspondences")
        return plane

    @classmethod
    def from_board_image(cls, image: np.ndarray, board, intrinsics: CameraIntrinsics,
                         board_origin_cm: Sequence[float] = (0.0, 0.0)) -> "GroundPlane":
        """Fit extrinsics from one image of a ChArUco board lying on the floor.

        The board defines the floor frame: its first corner is the origin unless
        ``board_origin_cm`` shifts it. This is the recommended procedure - one
        photograph replaces a session with a tape measure and a marker pen.
        """
        corners, ids = detect_charuco(image, board)
        if corners is None:
            raise RuntimeError("no ChArUco board detected in the ground-plane image")
        op, ip = board.matchImagePoints(corners.reshape(-1, 1, 2), ids.reshape(-1, 1))
        obj = np.asarray(op, dtype=np.float64).reshape(-1, 3)
        img = np.asarray(ip, dtype=np.float64).reshape(-1, 2)
        obj[:, 0] += float(board_origin_cm[0])
        obj[:, 1] += float(board_origin_cm[1])
        plane = cls.from_correspondences(img, obj, intrinsics)
        plane.meta["method"] = "charuco_board"
        plane.meta["n_corners"] = int(len(obj))
        if plane.fit is not None:
            plane.fit.method = "charuco_board"
        return plane

    # ------------------------------------------------------------ geometry

    @property
    def rvec(self) -> np.ndarray:
        rvec, _ = cv2.Rodrigues(self.R)
        return rvec.reshape(3, 1)

    @property
    def tvec(self) -> np.ndarray:
        return self.t.reshape(3, 1)

    @property
    def camera_position_cm(self) -> np.ndarray:
        """Camera optical centre expressed in the floor frame."""
        return -self.R.T @ self.t

    @property
    def height_cm(self) -> float:
        return float(self.camera_position_cm[2])

    def optical_axis_tilt_deg(self) -> float:
        """Angle between the optical axis and straight down, in degrees.

        A useful one-number sanity check on a ceiling mount: anything past a
        few degrees and the coverage envelope is not what the operator thinks.
        """
        axis_floor = self.R.T @ np.array([0.0, 0.0, 1.0])
        cos = float(np.clip(-axis_floor[2] / np.linalg.norm(axis_floor), -1.0, 1.0))
        return math.degrees(math.acos(cos))

    def pixel_to_plane(self, pixels, z_cm: float = 0.0) -> np.ndarray:
        """Back-project pixels onto the horizontal plane ``z = z_cm``.

        Returns an ``(N, 3)`` array of floor-frame points. The ``x`` and ``y``
        columns are already the vertical projection onto the floor, so a marker
        at ``z_cm = marker height`` yields the robot's true floor position with
        the height parallax removed.
        """
        pix = np.asarray(pixels, dtype=float).reshape(-1, 2)
        rays_cam = self.intrinsics.pixel_rays(pix)          # (N, 3), z = 1
        rays_floor = rays_cam @ self.R                       # == (R.T @ d) per row
        origin = self.camera_position_cm
        dz = rays_floor[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            s = (z_cm - origin[2]) / dz
        # A ray that is parallel to (or pointing away from) the plane has no
        # usable intersection: emit NaN rather than a huge bogus coordinate.
        s = np.where(np.abs(dz) < 1e-9, np.nan, s)
        s = np.where(s <= 0, np.nan, s)
        return origin[None, :] + s[:, None] * rays_floor

    def plane_to_pixel(self, points_cm) -> np.ndarray:
        """Project floor-frame points (``(N, 2)`` or ``(N, 3)``) to distorted pixels."""
        pts = np.asarray(points_cm, dtype=np.float64)
        if pts.ndim == 1:
            pts = pts.reshape(1, -1)
        if pts.shape[1] == 2:
            pts = np.column_stack([pts, np.zeros(len(pts))])
        uv, _ = cv2.projectPoints(pts.reshape(-1, 1, 3), self.rvec, self.tvec,
                                  self.intrinsics.K, self.intrinsics.D)
        return np.asarray(uv, dtype=float).reshape(-1, 2)

    def homography_for_height(self, z_cm: float = 0.0) -> np.ndarray:
        """Homography mapping ``(x, y, 1)`` at height ``z_cm`` to *undistorted* pixels.

        ``H = K [r1 r2 (z*r3 + t)]``. Exact for the pinhole part; distortion has
        to be removed from the pixels first (or from the whole image). Useful
        when a pure 2-D warp is wanted, e.g. for a rectified top-down preview.
        """
        r1, r2, r3 = self.R[:, 0], self.R[:, 1], self.R[:, 2]
        M = np.column_stack([r1, r2, z_cm * r3 + self.t])
        return self.intrinsics.K @ M

    def scale_cm_per_pixel(self, z_cm: float = 0.0) -> float:
        """Approximate metric scale at the image centre, for sanity reporting."""
        cx, cy = self.intrinsics.cx, self.intrinsics.cy
        p = self.pixel_to_plane([[cx, cy], [cx + 1.0, cy]], z_cm=z_cm)
        if np.any(~np.isfinite(p)):
            return float("nan")
        return float(np.hypot(p[1, 0] - p[0, 0], p[1, 1] - p[0, 1]))

    def marker_pose_to_floor(self, rvec, tvec) -> Tuple[np.ndarray, np.ndarray]:
        """Convert a marker pose in the camera frame to the floor frame.

        Returns ``(R_floor_marker, t_floor_marker)``.
        """
        R_cm, _ = cv2.Rodrigues(np.asarray(rvec, dtype=float).reshape(3, 1))
        t_cm = np.asarray(tvec, dtype=float).reshape(3)
        R_fm = self.R.T @ R_cm
        t_fm = self.R.T @ (t_cm - self.t)
        return R_fm, t_fm

    def residual_report(self, pixels, floor_points_cm,
                        method: str = "solvepnp") -> PlaneFitReport:
        """Reprojection and back-projection residuals for a set of known points."""
        pix = np.asarray(pixels, dtype=float).reshape(-1, 2)
        pts = np.asarray(floor_points_cm, dtype=float).reshape(len(pix), -1)
        if pts.shape[1] == 2:
            pts = np.column_stack([pts, np.zeros(len(pts))])
        proj = self.plane_to_pixel(pts)
        err_px = np.linalg.norm(proj - pix, axis=1)
        # Back-project each observed pixel onto its own true height plane and
        # compare in centimetres: this is the number the operator cares about.
        back = np.empty((len(pix), 3))
        for i, z in enumerate(pts[:, 2]):
            back[i] = self.pixel_to_plane(pix[i:i + 1], z_cm=float(z))[0]
        err_cm = np.linalg.norm(back[:, :2] - pts[:, :2], axis=1)
        finite = np.isfinite(err_cm)
        return PlaneFitReport(
            n_points=int(len(pix)),
            rms_px=float(np.sqrt(np.mean(err_px ** 2))),
            max_px=float(np.max(err_px)),
            rms_cm=(float(np.sqrt(np.mean(err_cm[finite] ** 2)))
                    if finite.any() else float("nan")),
            max_cm=float(np.max(err_cm[finite])) if finite.any() else float("nan"),
            method=method,
        )

    # ------------------------------------------------------------------ io

    def to_dict(self) -> Dict:
        return {
            "rvec": [float(v) for v in self.rvec.ravel()],
            "tvec": [float(v) for v in self.t.ravel()],
            "camera_position_cm": [float(v) for v in self.camera_position_cm],
            "optical_axis_tilt_deg": self.optical_axis_tilt_deg(),
            "cm_per_pixel_at_centre": self.scale_cm_per_pixel(),
            "intrinsics": self.intrinsics.to_dict(),
            "fit": self.fit.to_dict() if self.fit else None,
            "meta": self.meta,
        }

    def save(self, path) -> Path:
        from ..config import dump_mapping
        return dump_mapping(self.to_dict(), path)

    @classmethod
    def load(cls, path) -> "GroundPlane":
        from ..config import load_mapping
        data = load_mapping(path)
        intr = CameraIntrinsics(**{k: (tuple(v) if k == "dist" else v)
                                   for k, v in data["intrinsics"].items()})
        plane = cls.from_rt(data["rvec"], data["tvec"], intr)
        fit = data.get("fit")
        if fit:
            plane.fit = PlaneFitReport(**fit)
        plane.meta = data.get("meta", {}) or {}
        return plane
