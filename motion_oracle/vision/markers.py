"""ArUco marker detection and single-marker pose estimation.

OpenCV 5 removed ``cv2.aruco.estimatePoseSingleMarkers``; the supported route is
``cv2.solvePnP`` with ``SOLVEPNP_IPPE_SQUARE``, which is both faster and better
conditioned for a planar square target. This module wraps that so the rest of
the package never touches the raw API.

A detection carries its own quality evidence - reprojection error and apparent
marker size - because the oracle must be able to *reject* a measurement. A
silently bad pose is worse than a missing one: a missing sample leaves a visible
gap in the record, a bad one becomes a fake data point in an acceptance test.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .calibration import CameraIntrinsics, aruco_dictionary


def generate_marker(marker_id: int, side_px: int = 600, dictionary: str = "DICT_4X4_50",
                    border_px: int = 60) -> np.ndarray:
    """Render a printable marker image with a quiet zone.

    The white border is not decoration: without a quiet zone of at least one
    module the detector's adaptive threshold fails as soon as the marker sits
    on a dark robot chassis.
    """
    d = aruco_dictionary(dictionary)
    img = cv2.aruco.generateImageMarker(d, int(marker_id), int(side_px))
    if border_px <= 0:
        return img
    return cv2.copyMakeBorder(img, border_px, border_px, border_px, border_px,
                              cv2.BORDER_CONSTANT, value=255)


@dataclass
class MarkerDetection:
    """One detected marker in one frame."""

    marker_id: int
    corners: np.ndarray                 # (4, 2) pixels, ArUco order
    rvec: Optional[np.ndarray] = None   # marker -> camera rotation
    tvec: Optional[np.ndarray] = None   # marker origin in the camera frame, cm
    reprojection_px: float = float("nan")
    side_px: float = float("nan")
    sharpness: float = float("nan")

    @property
    def centre_px(self) -> np.ndarray:
        return self.corners.mean(axis=0)

    @property
    def has_pose(self) -> bool:
        return self.rvec is not None and self.tvec is not None

    def to_dict(self) -> Dict:
        return {
            "marker_id": self.marker_id,
            "centre_px": [float(v) for v in self.centre_px],
            "reprojection_px": float(self.reprojection_px),
            "side_px": float(self.side_px),
            "sharpness": float(self.sharpness),
        }


def _object_points(size_cm: float) -> np.ndarray:
    """Marker corners in the marker frame, matching the ArUco corner order.

    ArUco returns corners starting at the top-left and running clockwise in
    image space. The marker frame has ``x`` right, ``y`` up, ``z`` out of the
    marker face, so the corresponding object points are ordered as below. Get
    this wrong and the pose is rotated by a multiple of 90 deg - which is
    exactly the kind of bug that produces a plausible-looking but wrong heading.
    """
    h = float(size_cm) / 2.0
    return np.array([[-h, h, 0.0],
                     [h, h, 0.0],
                     [h, -h, 0.0],
                     [-h, -h, 0.0]], dtype=np.float64)


class MarkerDetector:
    """Detects ArUco markers and solves their pose against known intrinsics."""

    def __init__(self, intrinsics: CameraIntrinsics, dictionary: str = "DICT_4X4_50",
                 marker_size_cm: float = 10.0, corner_refine: bool = True,
                 accept_ids: Optional[Sequence[int]] = None):
        self.intrinsics = intrinsics
        self.marker_size_cm = float(marker_size_cm)
        self.accept_ids = set(int(i) for i in accept_ids) if accept_ids else None
        self._dict = aruco_dictionary(dictionary)
        params = cv2.aruco.DetectorParameters()
        if corner_refine:
            # Sub-pixel corner refinement is what takes the oracle from
            # ~1 cm to ~2 mm at a 245 cm mounting height. It costs a few ms.
            params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
            params.cornerRefinementWinSize = 5
            params.cornerRefinementMaxIterations = 40
            params.cornerRefinementMinAccuracy = 0.01
        # A moving robot blurs the marker edges; relax the perimeter and border
        # checks slightly rather than dropping frames mid-maneuver.
        params.adaptiveThreshWinSizeMin = 5
        params.adaptiveThreshWinSizeMax = 35
        params.adaptiveThreshWinSizeStep = 6
        params.minMarkerPerimeterRate = 0.02
        params.maxErroneousBitsInBorderRate = 0.4
        params.polygonalApproxAccuracyRate = 0.05
        self.params = params
        self._detector = cv2.aruco.ArucoDetector(self._dict, params)
        self._object_pts = _object_points(self.marker_size_cm)

    # ------------------------------------------------------------- detect

    def detect(self, image: np.ndarray, with_pose: bool = True,
               origin: Tuple[float, float] = (0.0, 0.0)) -> List[MarkerDetection]:
        """Detect every accepted marker in ``image``.

        ``origin`` is added to every corner before the pose is solved, so a
        caller may pass a cropped sub-image together with its top-left corner
        and still get poses in full-frame pixel coordinates.
        """
        gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = self._detector.detectMarkers(gray)
        out: List[MarkerDetection] = []
        if ids is None or len(ids) == 0:
            return out
        shift = np.asarray(origin, dtype=np.float64).reshape(1, 2)
        for corner, mid in zip(corners, np.asarray(ids).ravel()):
            mid = int(mid)
            if self.accept_ids is not None and mid not in self.accept_ids:
                continue
            local = np.asarray(corner, dtype=np.float64).reshape(4, 2)
            det = MarkerDetection(marker_id=mid, corners=local + shift,
                                  side_px=_mean_side(local),
                                  sharpness=_edge_sharpness(gray, local))
            if with_pose:
                self._solve_pose(det)
            out.append(det)
        return out

    def detect_one(self, image: np.ndarray, marker_id: Optional[int] = None,
                   with_pose: bool = True,
                   origin: Tuple[float, float] = (0.0, 0.0)) -> Optional[MarkerDetection]:
        """Return the single best detection, or ``None``.

        "Best" is the largest marker of the requested id - on an overhead rig
        the robot's marker is the biggest thing in frame, and a spurious
        detection off a reflection is invariably small.
        """
        dets = self.detect(image, with_pose=with_pose, origin=origin)
        if marker_id is not None:
            dets = [d for d in dets if d.marker_id == int(marker_id)]
        if not dets:
            return None
        return max(dets, key=lambda d: d.side_px)

    def detect_tracked(self, image: np.ndarray, hint_px: Optional[Sequence[float]] = None,
                       window_px: float = 0.0, marker_id: Optional[int] = None,
                       with_pose: bool = True) -> Optional[MarkerDetection]:
        """Detect with a search window around ``hint_px``, falling back to the full frame.

        Scanning a 1536x864 frame costs around 20 ms; scanning a 200 px window
        around the last known position costs well under one. On the Pi this is
        the difference between keeping up with the camera and not, and it is
        what a real overhead tracker does. Correctness is unaffected because a
        miss inside the window always retries the whole frame.
        """
        if hint_px is not None and window_px > 0:
            h, w = image.shape[:2]
            cx, cy = float(hint_px[0]), float(hint_px[1])
            half = float(window_px) / 2.0
            x0 = int(max(0, math.floor(cx - half)))
            y0 = int(max(0, math.floor(cy - half)))
            x1 = int(min(w, math.ceil(cx + half)))
            y1 = int(min(h, math.ceil(cy + half)))
            if x1 - x0 > 16 and y1 - y0 > 16:
                crop = image[y0:y1, x0:x1]
                det = self.detect_one(crop, marker_id=marker_id, with_pose=with_pose,
                                      origin=(x0, y0))
                if det is not None:
                    return det
        return self.detect_one(image, marker_id=marker_id, with_pose=with_pose)

    def _solve_pose(self, det: MarkerDetection) -> None:
        ok, rvec, tvec = cv2.solvePnP(
            self._object_pts.reshape(-1, 1, 3),
            det.corners.reshape(-1, 1, 2),
            self.intrinsics.K, self.intrinsics.D,
            flags=cv2.SOLVEPNP_IPPE_SQUARE)
        if not ok:
            return
        det.rvec = np.asarray(rvec, dtype=float).reshape(3)
        det.tvec = np.asarray(tvec, dtype=float).reshape(3)
        proj, _ = cv2.projectPoints(self._object_pts.reshape(-1, 1, 3), rvec, tvec,
                                    self.intrinsics.K, self.intrinsics.D)
        err = np.linalg.norm(np.asarray(proj).reshape(4, 2) - det.corners, axis=1)
        det.reprojection_px = float(np.sqrt(np.mean(err ** 2)))


def _mean_side(corners: np.ndarray) -> float:
    d = np.linalg.norm(corners - np.roll(corners, -1, axis=0), axis=1)
    return float(np.mean(d))


def _edge_sharpness(gray: np.ndarray, corners: np.ndarray) -> float:
    """Variance-of-Laplacian over the marker patch, as a blur indicator.

    Motion blur during a fast rotation is the main cause of quietly inaccurate
    corners. Exposing a scalar lets the oracle drop those frames on a threshold
    instead of letting them bias the heading estimate.
    """
    x0 = int(max(0, np.floor(corners[:, 0].min())))
    x1 = int(min(gray.shape[1], np.ceil(corners[:, 0].max()) + 1))
    y0 = int(max(0, np.floor(corners[:, 1].min())))
    y1 = int(min(gray.shape[0], np.ceil(corners[:, 1].max()) + 1))
    if x1 - x0 < 4 or y1 - y0 < 4:
        return float("nan")
    patch = gray[y0:y1, x0:x1]
    return float(cv2.Laplacian(patch, cv2.CV_64F).var())


def draw_detections(image: np.ndarray, detections: Sequence[MarkerDetection],
                    intrinsics: Optional[CameraIntrinsics] = None,
                    axis_cm: float = 5.0) -> np.ndarray:
    """Overlay detections (and pose axes) on a copy of ``image`` for debugging."""
    canvas = image if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    canvas = canvas.copy()
    for det in detections:
        pts = det.corners.astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(canvas, [pts], True, (0, 220, 0), 2)
        c = det.centre_px.astype(int)
        cv2.putText(canvas, str(det.marker_id), (int(c[0]) + 8, int(c[1]) - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 0), 2)
        if det.has_pose and intrinsics is not None:
            cv2.drawFrameAxes(canvas, intrinsics.K, intrinsics.D,
                              det.rvec.reshape(3, 1), det.tvec.reshape(3, 1), axis_cm, 2)
    return canvas
