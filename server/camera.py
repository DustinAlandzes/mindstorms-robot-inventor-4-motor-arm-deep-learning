"""Webcam reader and block detection."""
from __future__ import annotations

import contextlib
import multiprocessing
import os
import queue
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


WINDOW_FPS = 15
WINDOW_SIZE = (960, 540)


def _show_window(frames: multiprocessing.Queue, title: str) -> None:
    """Runs in its own process: macOS only draws OpenCV windows from a main thread, and the
    chat app's main thread belongs to Textual."""
    devnull = os.open(os.devnull, os.O_WRONLY)
    os.dup2(devnull, 2)  # OpenCV's warnings would otherwise land in the chat app's terminal
    while (jpeg := frames.get()) is not None:
        cv2.imshow(title, cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR))
        cv2.waitKey(1)
    cv2.destroyAllWindows()


class Camera:
    """Reads the webcam continuously so `frame` is always current.

    `video`: also write every frame to this .mp4. `show`: also show it live in a window.
    """

    def __init__(self, index: int = 0, video: str | Path | None = None, show: bool = False):
        self.cap = cv2.VideoCapture(index)
        if not self.cap.isOpened():
            raise RuntimeError(f"can't open webcam {index} (on macOS, allow camera access for the terminal)")
        self.frame: np.ndarray | None = None
        self.video = Path(video) if video else None
        self.writer = None
        if self.video:
            self.video.parent.mkdir(parents=True, exist_ok=True)
            size = (int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
            self.writer = cv2.VideoWriter(str(self.video), cv2.VideoWriter_fourcc(*"avc1"), 30.0, size)
        self.window: multiprocessing.Queue | None = None
        if show:
            ctx = multiprocessing.get_context("spawn")
            self.window = ctx.Queue(maxsize=2)
            self._window_process = ctx.Process(target=_show_window, args=(self.window, "lego-arm webcam"), daemon=True)
            self._window_process.start()
        self._last_shown = 0.0
        self.running = True
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self) -> None:
        while self.running:
            ok, frame = self.cap.read()
            if ok:
                self.frame = frame
                if self.writer is not None:
                    self.writer.write(frame)
                if self.window is not None and time.monotonic() - self._last_shown >= 1 / WINDOW_FPS:
                    self._last_shown = time.monotonic()
                    self._show(frame)
            else:
                time.sleep(0.01)

    def latest(self, settle_s: float = 0.15) -> np.ndarray | None:
        """A copy of the newest frame, after letting motion blur settle."""
        time.sleep(settle_s)
        return None if self.frame is None else self.frame.copy()

    def _show(self, frame: np.ndarray) -> None:
        ok, jpeg = cv2.imencode(".jpg", cv2.resize(frame, WINDOW_SIZE))
        if ok:
            with contextlib.suppress(queue.Full):  # the window is behind: drop this frame
                self.window.put_nowait(jpeg.tobytes())

    def close(self) -> None:
        self.running = False
        time.sleep(0.1)
        self.cap.release()
        if self.writer is not None:
            self.writer.release()
        if self.window is not None:
            with contextlib.suppress(queue.Full):
                self.window.put(None, timeout=1.0)
            self._window_process.join(timeout=2.0)
            if self._window_process.is_alive():
                self._window_process.terminate()
