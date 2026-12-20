"""Find the block's yellow top in a webcam frame (OpenCV color threshold).

Fast enough to run every frame. Returns the centroid (x, y) in pixels of the
largest yellow blob in the table area, or None.
"""
from __future__ import annotations

import cv2
import numpy as np

# HSV range for the yellow tile on top of the block.
YELLOW_LO = np.array([18, 110, 120])
YELLOW_HI = np.array([35, 255, 255])
MIN_AREA = 150


def find_block(frame: np.ndarray) -> tuple[float, float] | None:
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, YELLOW_LO, YELLOW_HI)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    # The top tile is two yellow halves split by a grey stripe; merge them.
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    best = max(contours, key=cv2.contourArea)
    if cv2.contourArea(best) < MIN_AREA:
        return None
    m = cv2.moments(best)
    return (m["m10"] / m["m00"], m["m01"] / m["m00"])


if __name__ == "__main__":
    import sys

    for path in sys.argv[1:]:
        print(path, find_block(cv2.imread(path)))
