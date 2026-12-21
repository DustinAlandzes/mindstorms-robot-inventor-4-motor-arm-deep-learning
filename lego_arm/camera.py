"""Webcam reader and block detection."""
from __future__ import annotations

import threading
import time
from pathlib import Path

import cv2
import numpy as np

# HSV range of the yellow tile on top of the block.
YELLOW_LO = np.array([18, 110, 120])
YELLOW_HI = np.array([35, 255, 255])
MIN_AREA = 150


def find_block(frame: np.ndarray | None) -> tuple[float, float] | None:
    """Image position (x, y) of the block's yellow top, or None."""
    if frame is None:
        return None
    mask = cv2.inRange(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV), YELLOW_LO, YELLOW_HI)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    # The tile is two yellow halves split by a grey stripe; merge them.
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    best = max(contours, key=cv2.contourArea)
    if cv2.contourArea(best) < MIN_AREA:
        return None
    m = cv2.moments(best)
    return m["m10"] / m["m00"], m["m01"] / m["m00"]


class Camera:
    """Reads the webcam continuously so `frame` is always current.

    `video`: also write every frame to this .mp4.
    `snap_dir`: where `snap(name)` saves debugging frames.
    """

    def __init__(self, index: int = 0, video: str | Path | None = None, snap_dir: str | Path | None = None):
        self.cap = cv2.VideoCapture(index)
        self.frame: np.ndarray | None = None
        self.video = Path(video) if video else None
        self.snap_dir = Path(snap_dir) if snap_dir else None
        if self.snap_dir:
            self.snap_dir.mkdir(parents=True, exist_ok=True)
        self.writer = None
        if self.video:
            self.video.parent.mkdir(parents=True, exist_ok=True)
            size = (int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
            self.writer = cv2.VideoWriter(str(self.video), cv2.VideoWriter_fourcc(*"avc1"), 30.0, size)
        self.running = True
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self) -> None:
        while self.running:
            ok, frame = self.cap.read()
            if ok:
                self.frame = frame
                if self.writer is not None:
                    self.writer.write(frame)

    def latest(self, settle_s: float = 0.15) -> np.ndarray | None:
        """A copy of the newest frame, after letting motion blur settle."""
        time.sleep(settle_s)
        return None if self.frame is None else self.frame.copy()

    def snap(self, name: str) -> None:
        if self.snap_dir and self.frame is not None:
            cv2.imwrite(str(self.snap_dir / f"{name}.jpg"), self.frame)

    def close(self) -> None:
        self.running = False
        time.sleep(0.1)
        self.cap.release()
        if self.writer is not None:
            self.writer.release()
