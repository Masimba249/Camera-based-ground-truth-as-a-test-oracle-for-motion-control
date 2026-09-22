"""Intrinsic camera calibration.

The oracle is only as trustworthy as its calibration, so this module reports
the evidence, not just the numbers: per-image reprojection error, the number of
views actually used, and the board geometry the result depends on. A
calibration file that cannot say how well it fitted is not usable as a
measurement reference.

Boards
------
ChArUco is the default. A plain chessboard needs the whole board visible in
every view, which is awkward when the camera is already bolted to the ceiling;
ChArUco tolerates partial views and occlusion, so calibration images can be
taken by walking the board around under the mounted camera.
"""

from __future__ import annotations

import glob
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np


def aruco_dictionary(name: str):
    """Resolve a dictionary name such as ``DICT_4X4_50`` to an OpenCV object."""
    key = str(name).upper()
    if not key.startswith("DICT_"):
        key = "DICT_" + key
    if not hasattr(cv2.aruco, key):
        available = sorted(n for n in dir(cv2.aruco) if n.startswith("DICT_"))
        raise ValueError(f"unknown ArUco dictionary {name!r}; available: {available}")
    return cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, key))


@dataclass
class CameraIntrinsics:
    """Pinhole intrinsics plus a distortion vector, in pixels."""

    fx: float
    fy: float
    cx: float
    cy: float
    dist: Tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0)
    width: int = 0
    height: int = 0
    rms_reprojection_px: float = float("nan")
    source: str = "declared"

    @property
    def K(self) -> np.ndarray:
        return np.array([[self.fx, 0.0, self.cx],
                         [0.0, self.fy, self.cy],
                         [0.0, 0.0, 1.0]], dtype=float)

    @property
    def D(self) -> np.ndarray:
        return np.array(self.dist, dtype=float).reshape(-1, 1)

    @classmethod
    def from_matrix(cls, K, dist, size=(0, 0), rms=float("nan"),
                    source="calibrated") -> "CameraIntrinsics":
        K = np.asarray(K, dtype=float).reshape(3, 3)
        return cls(fx=float(K[0, 0]), fy=float(K[1, 1]),
                   cx=float(K[0, 2]), cy=float(K[1, 2]),
                   dist=tuple(np.asarray(dist, dtype=float).ravel().tolist()),
                   width=int(size[0]), height=int(size[1]),
                   rms_reprojection_px=float(rms), source=source)

    @classmethod
    def from_config(cls, cam) -> "CameraIntrinsics":
        """Build from a :class:`motion_oracle.config.CameraConfig`."""
        return cls(fx=cam.fx, fy=cam.fy, cx=cam.cx, cy=cam.cy,
                   dist=tuple(float(d) for d in cam.dist),
                   width=cam.width, height=cam.height, source="config")

    # ------------------------------------------------------------------ io

    def to_dict(self) -> Dict:
        return {
            "fx": self.fx, "fy": self.fy, "cx": self.cx, "cy": self.cy,
            "dist": list(self.dist), "width": self.width, "height": self.height,
            "rms_reprojection_px": self.rms_reprojection_px, "source": self.source,
        }

    def save(self, path) -> Path:
        from ..config import dump_mapping
        return dump_mapping(self.to_dict(), path)

    @classmethod
    def load(cls, path) -> "CameraIntrinsics":
        from ..config import load_mapping
        data = load_mapping(path)
        return cls(fx=float(data["fx"]), fy=float(data["fy"]),
                   cx=float(data["cx"]), cy=float(data["cy"]),
                   dist=tuple(float(d) for d in data.get("dist", (0,) * 5)),
                   width=int(data.get("width", 0)), height=int(data.get("height", 0)),
                   rms_reprojection_px=float(data.get("rms_reprojection_px", float("nan"))),
                   source=str(data.get("source", "file")))

    # ------------------------------------------------------------ geometry

    def undistort_points(self, pts: np.ndarray) -> np.ndarray:
        """Undistorted *normalised* camera coordinates for pixel points.

        Returns an ``(N, 2)`` array of ``(x/z, y/z)``. Keeping the result
        normalised rather than re-projecting to pixels avoids a second rounding
        through the intrinsics when the caller only wants a ray.
        """
        pts = np.asarray(pts, dtype=np.float64).reshape(-1, 1, 2)
        out = cv2.undistortPoints(pts, self.K, self.D)
        return np.asarray(out, dtype=float).reshape(-1, 2)

    def pixel_rays(self, pts: np.ndarray) -> np.ndarray:
        """Unit-z direction vectors in the camera frame for pixel points."""
        norm = self.undistort_points(pts)
        return np.column_stack([norm[:, 0], norm[:, 1], np.ones(len(norm))])

    def project(self, points_cam: np.ndarray) -> np.ndarray:
        """Project 3-D camera-frame points to distorted pixels."""
        pts = np.asarray(points_cam, dtype=np.float64).reshape(-1, 1, 3)
        zero = np.zeros(3, dtype=np.float64)
        uv, _ = cv2.projectPoints(pts, zero, zero, self.K, self.D)
        return np.asarray(uv, dtype=float).reshape(-1, 2)


@dataclass
class CalibrationResult:
    """Outcome of an intrinsic calibration, with the evidence attached."""

    intrinsics: CameraIntrinsics
    rms: float
    per_view_error_px: List[float] = field(default_factory=list)
    used_images: List[str] = field(default_factory=list)
    skipped_images: List[str] = field(default_factory=list)
    board: Dict = field(default_factory=dict)

    @property
    def n_views(self) -> int:
        return len(self.used_images)

    def summary(self) -> str:
        errs = np.asarray(self.per_view_error_px, dtype=float)
        worst = f"{errs.max():.3f}" if errs.size else "n/a"
        return (f"intrinsic calibration: {self.n_views} views, "
                f"RMS {self.rms:.3f} px, worst view {worst} px, "
                f"{len(self.skipped_images)} skipped")

    def save(self, path) -> Path:
        from ..config import dump_mapping
        data = {
            "intrinsics": self.intrinsics.to_dict(),
            "rms": self.rms,
            "per_view_error_px": [float(e) for e in self.per_view_error_px],
            "used_images": self.used_images,
            "skipped_images": self.skipped_images,
            "board": self.board,
        }
        return dump_mapping(data, path)


def make_charuco_board(squares_x: int = 7, squares_y: int = 5,
                       square_cm: float = 4.0, marker_cm: float = 3.0,
                       dictionary: str = "DICT_5X5_100"):
    """Create a ChArUco board object in centimetre units."""
    if marker_cm >= square_cm:
        raise ValueError("marker_cm must be smaller than square_cm")
    return cv2.aruco.CharucoBoard((int(squares_x), int(squares_y)),
                                  float(square_cm), float(marker_cm),
                                  aruco_dictionary(dictionary))


def detect_charuco(image: np.ndarray,
                   board) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Detect ChArUco inner corners. Returns ``(corners Nx2, ids N)`` or ``(None, None)``."""
    gray = _as_gray(image)
    detector = cv2.aruco.CharucoDetector(board)
    corners, ids, _, _ = detector.detectBoard(gray)
    if corners is None or ids is None or len(corners) < 4:
        return None, None
    return (np.asarray(corners, dtype=np.float32).reshape(-1, 2),
            np.asarray(ids, dtype=np.int32).reshape(-1))


def _as_gray(image: np.ndarray) -> np.ndarray:
    image = np.asarray(image)
    if image.ndim == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return image


def _iter_images(paths: Iterable[str]) -> List[str]:
    """Expand globs and directories into a sorted list of image files."""
    exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    out: List[str] = []
    for item in paths:
        p = Path(item)
        if p.is_dir():
            out.extend(sorted(str(f) for f in p.iterdir() if f.suffix.lower() in exts))
        elif any(ch in str(item) for ch in "*?["):
            out.extend(sorted(glob.glob(str(item))))
        elif p.exists():
            out.append(str(p))
    # Preserve order but drop duplicates.
    seen = set()
    unique = []
    for f in out:
        if f not in seen:
            seen.add(f)
            unique.append(f)
    return unique


def calibrate_intrinsics(image_paths: Sequence[str],
                         board=None,
                         chessboard: Optional[Tuple[int, int]] = None,
                         square_cm: float = 4.0,
                         min_views: int = 6,
                         fix_tangential: bool = False) -> CalibrationResult:
    """Calibrate intrinsics from ChArUco (default) or plain chessboard images.

    Raises if fewer than ``min_views`` usable views are found: a calibration
    fitted to three images will happily produce numbers, and they will be wrong
    in a way that silently biases every measurement downstream.
    """
    files = _iter_images(image_paths)
    if not files:
        raise FileNotFoundError(f"no calibration images matched {list(image_paths)}")

    if board is None and chessboard is None:
        board = make_charuco_board(square_cm=square_cm, marker_cm=square_cm * 0.75)

    obj_points: List[np.ndarray] = []
    img_points: List[np.ndarray] = []
    used: List[str] = []
    skipped: List[str] = []
    image_size: Optional[Tuple[int, int]] = None

    for path in files:
        image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if image is None:
            skipped.append(path)
            continue
        if image_size is None:
            image_size = (image.shape[1], image.shape[0])
        elif (image.shape[1], image.shape[0]) != image_size:
            skipped.append(path)
            continue

        if chessboard is not None:
            op, ip = _chessboard_points(image, chessboard, square_cm)
        else:
            op, ip = _charuco_points(image, board)
        if op is None or len(op) < 6:
            skipped.append(path)
            continue
        obj_points.append(op)
        img_points.append(ip)
        used.append(path)

    if len(used) < min_views:
        raise RuntimeError(
            f"only {len(used)} usable calibration views (need >= {min_views}); "
            f"skipped {len(skipped)}. Take more images, vary the board pose, "
            "and keep the board sharp and well lit."
        )

    flags = cv2.CALIB_FIX_TANGENT_DIST if fix_tangential else 0
    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(
        obj_points, img_points, image_size, None, None, flags=flags)

    per_view = []
    for op, ip, rvec, tvec in zip(obj_points, img_points, rvecs, tvecs):
        proj, _ = cv2.projectPoints(op, rvec, tvec, K, dist)
        err = np.linalg.norm(proj.reshape(-1, 2) - ip.reshape(-1, 2), axis=1)
        per_view.append(float(np.sqrt(np.mean(err ** 2))))

    source = "charuco" if chessboard is None else "chessboard"
    intr = CameraIntrinsics.from_matrix(K, dist, image_size, rms, source=source)
    board_meta: Dict = {"square_cm": square_cm}
    if chessboard is not None:
        board_meta["type"] = "chessboard"
        board_meta["inner_corners"] = list(chessboard)
    else:
        board_meta["type"] = "charuco"
        board_meta["squares"] = list(board.getChessboardSize())
    return CalibrationResult(intrinsics=intr, rms=float(rms), per_view_error_px=per_view,
                             used_images=used, skipped_images=skipped, board=board_meta)


def _charuco_points(image: np.ndarray, board):
    corners, ids = detect_charuco(image, board)
    if corners is None:
        return None, None
    op, ip = board.matchImagePoints(corners.reshape(-1, 1, 2), ids.reshape(-1, 1))
    if op is None or len(op) < 6:
        return None, None
    return (np.asarray(op, dtype=np.float32).reshape(-1, 1, 3),
            np.asarray(ip, dtype=np.float32).reshape(-1, 1, 2))


def _chessboard_points(image: np.ndarray, pattern: Tuple[int, int], square_cm: float):
    found, corners = cv2.findChessboardCorners(
        image, tuple(pattern),
        cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
    if not found:
        return None, None
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.001)
    corners = cv2.cornerSubPix(image, corners, (7, 7), (-1, -1), criteria)
    nx, ny = pattern
    grid = np.zeros((nx * ny, 3), dtype=np.float32)
    grid[:, :2] = np.mgrid[0:nx, 0:ny].T.reshape(-1, 2) * float(square_cm)
    return grid.reshape(-1, 1, 3), np.asarray(corners, dtype=np.float32).reshape(-1, 1, 2)
