"""Turn a ``sensor_msgs/Image`` into an 8-bit grayscale array.

The common camera encodings are decoded here with NumPy and OpenCV, and
``cv_bridge`` is consulted only for anything else. That order matters: ROS 2
Humble's ``cv_bridge`` is compiled against NumPy 1.x, and with NumPy 2 installed
it still imports but segfaults on its first colour conversion - a crash no
``try`` can catch. Keeping it off the hot path makes the nodes work either way,
and the native path is also a copy cheaper.
"""

from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np

_CHANNELS = {"mono8": 1, "bgr8": 3, "rgb8": 3, "bgra8": 4, "rgba8": 4}
_TO_GRAY = {
    "bgr8": cv2.COLOR_BGR2GRAY,
    "rgb8": cv2.COLOR_RGB2GRAY,
    "bgra8": cv2.COLOR_BGRA2GRAY,
    "rgba8": cv2.COLOR_RGBA2GRAY,
}


def to_gray(msg, bridge=None) -> Tuple[Optional[np.ndarray], Optional[str]]:
    """Return ``(frame, None)`` on success or ``(None, reason)`` on failure."""
    channels = _CHANNELS.get(msg.encoding)
    if channels is not None:
        row_bytes = msg.width * channels
        step = msg.step or row_bytes
        buf = np.frombuffer(msg.data, dtype=np.uint8)
        if step < row_bytes or buf.size < step * msg.height:
            return None, (f"{msg.encoding} image {msg.width}x{msg.height} with "
                          f"step {msg.step} carries only {buf.size} bytes")
        # Rows may be padded to `step` bytes; drop the padding.
        rows = buf[:step * msg.height].reshape(msg.height, step)[:, :row_bytes]
        if channels == 1:
            return np.ascontiguousarray(rows), None
        image = rows.reshape(msg.height, msg.width, channels)
        return cv2.cvtColor(image, _TO_GRAY[msg.encoding]), None

    if bridge is None:
        return None, f"install cv_bridge to handle {msg.encoding!r} images"
    try:
        return bridge.imgmsg_to_cv2(msg, desired_encoding="mono8"), None
    except Exception as exc:
        return None, f"cv_bridge failed: {exc}"
