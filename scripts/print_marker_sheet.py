#!/usr/bin/env python3
"""Lay out a printable A4 sheet: the robot's marker plus a measurement ruler.

The ruler is the point. A printed marker is only useful if it came out at the
size the config claims, and printer scaling breaks that more often than anything
else in the setup - silently, because everything downstream stays
self-consistent and is simply wrong by a constant factor. Printing a known scale
alongside the marker turns "did this print at 100 %?" into a five-second check.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from motion_oracle.config import Config                      # noqa: E402
from motion_oracle.vision.markers import generate_marker     # noqa: E402

A4_MM = (210.0, 297.0)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--id", type=int, default=None,
                        help="marker id (default: from the config)")
    parser.add_argument("--size-cm", type=float, default=None,
                        help="side of the black square, in cm")
    parser.add_argument("--dictionary", default=None)
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("-o", "--output", default="print/marker_sheet.png")
    args = parser.parse_args()

    cfg = Config.load()
    marker_id = args.id if args.id is not None else cfg.marker.marker_id
    size_cm = args.size_cm or cfg.marker.size_cm
    dictionary = args.dictionary or cfg.marker.dictionary

    px_per_mm = args.dpi / 25.4
    width = int(round(A4_MM[0] * px_per_mm))
    height = int(round(A4_MM[1] * px_per_mm))
    sheet = np.full((height, width), 255, np.uint8)

    side_px = int(round(size_cm * 10.0 * px_per_mm))
    border = max(8, side_px // 6)
    marker = generate_marker(marker_id, side_px=side_px, dictionary=dictionary,
                             border_px=border)
    mh, mw = marker.shape
    if mw > width or mh > height // 2:
        print(f"a {size_cm:g} cm marker does not fit on A4 at {args.dpi} dpi",
              file=sys.stderr)
        return 2
    x0 = (width - mw) // 2
    y0 = int(round(35 * px_per_mm))
    sheet[y0:y0 + mh, x0:x0 + mw] = marker

    # A 10 cm ruler with 1 cm ticks, for verifying the print scale.
    ruler_y = y0 + mh + int(round(22 * px_per_mm))
    ruler_len = int(round(100 * px_per_mm))
    rx = (width - ruler_len) // 2
    cv2.line(sheet, (rx, ruler_y), (rx + ruler_len, ruler_y), 0, 3)
    for cm in range(11):
        x = rx + int(round(cm * 10 * px_per_mm))
        tick = int(round((10 if cm % 5 == 0 else 6) * px_per_mm))
        cv2.line(sheet, (x, ruler_y), (x, ruler_y + tick), 0, 3)
        if cm % 5 == 0:
            cv2.putText(sheet, str(cm), (x - 10, ruler_y + tick + 36),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, 0, 2)

    lines = [
        (f"ArUco {dictionary}  id {marker_id}", 1.05, 2),
        (f"The black square must measure {size_cm:g} cm.", 0.85, 2),
        ("Print at 100 % - no 'fit to page', no 'shrink to fit'.", 0.8, 2),
        ("CHECK the ruler above against a real one before using this.", 0.8, 2),
        ("", 0.8, 1),
        (f"Then set   marker.size_cm: {size_cm:g}", 0.8, 2),
        ("and measure floor-to-marker-FACE for marker.height_cm.", 0.8, 2),
        ("Mount it flat and level: a 2 mm bow is a heading error.", 0.8, 2),
    ]
    y = ruler_y + int(round(30 * px_per_mm))
    for text, scale, weight in lines:
        if text:
            cv2.putText(sheet, text, (int(18 * px_per_mm), y),
                        cv2.FONT_HERSHEY_SIMPLEX, scale, 0, weight)
        y += int(round(9 * px_per_mm))

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), sheet)
    print(f"wrote {out}  ({width}x{height} px, A4 at {args.dpi} dpi)")
    print(f"the black square will measure {size_cm:g} cm - verify with the "
          "printed ruler")
    return 0


if __name__ == "__main__":
    sys.exit(main())
