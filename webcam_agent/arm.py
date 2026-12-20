"""Arm backends. The real one talks to ``scripts/arm_daemon.py`` over its FIFO."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from .commands import ArmCommand


@dataclass(frozen=True)
class ArmResult:
    command: str
    pose: dict[str, float]
    reached: bool | None = None
    error: str | None = None


class ArmBackend(Protocol):
    def execute(self, command: ArmCommand) -> ArmResult: ...

    def snap(self, path: Path) -> bool: ...


class ArmTimeout(RuntimeError):
    """The daemon did not acknowledge a command in time."""


class FifoArmBackend:
    """Sends command lines to the daemon's FIFO and waits for its ``seq`` to advance."""

    def __init__(
        self,
        fifo_path: Path = Path("/tmp/arm_cmd"),
        state_path: Path = Path("/tmp/arm_state.json"),
        timeout_s: float = 20.0,
        poll_s: float = 0.1,
    ) -> None:
        self.fifo_path = fifo_path
        self.state_path = state_path
        self.timeout_s = timeout_s
        self.poll_s = poll_s

    def _read_state(self) -> dict[str, Any] | None:
        try:
            state = json.loads(self.state_path.read_text())
        except (OSError, json.JSONDecodeError):
            return None
        return state if isinstance(state, dict) else None

    def _send(self, line: str) -> dict[str, Any]:
        before = (self._read_state() or {}).get("seq", -1)
        with open(self.fifo_path, "w") as fifo:  # blocks until the daemon is reading
            fifo.write(line + "\n")
        deadline = time.monotonic() + self.timeout_s
        while time.monotonic() < deadline:
            state = self._read_state()
            if state is not None and state.get("seq") != before:
                return state
            time.sleep(self.poll_s)
        raise ArmTimeout(f"no reply to {line!r} within {self.timeout_s:g}s")

    def execute(self, command: ArmCommand) -> ArmResult:
        state = self._send(command.to_line())
        return ArmResult(
            command=command.to_line(),
            pose={k: float(v) for k, v in state.get("pose", {}).items()},
            reached=state.get("reached"),
            error=state.get("error"),
        )

    def snap(self, path: Path) -> bool:
        state = self._send(f"snap {path}")
        return bool(state.get("saved")) and state.get("error") is None


@dataclass
class DryRunArm:
    """Never touches hardware. Tracks the pose the commands would produce.

    ``snap`` grabs a frame from a local webcam when OpenCV is available,
    otherwise writes nothing and returns False.
    """

    camera_index: int | None = None
    pose: dict[str, float] = field(
        default_factory=lambda: {"base": 0.0, "shoulder": 0.0, "wrist": 0.0, "gripper": -50.0}
    )
    log: list[str] = field(default_factory=list)

    def execute(self, command: ArmCommand) -> ArmResult:
        self.log.append(command.to_line())
        if command.verb == "home":
            self.pose = {"base": 0.0, "shoulder": 0.0, "wrist": 0.0, "gripper": -50.0}
        else:
            for name, value in command.joints:
                self.pose[name] = value if command.verb == "move" else self.pose[name] + value
        return ArmResult(command.to_line(), dict(self.pose), reached=True)

    def snap(self, path: Path) -> bool:
        if self.camera_index is None:
            return False
        import cv2

        cap = cv2.VideoCapture(self.camera_index)
        try:
            for _ in range(5):  # discard warm-up frames
                cap.read()
            ok, frame = cap.read()
            return bool(ok) and bool(cv2.imwrite(str(path), frame))
        finally:
            cap.release()
