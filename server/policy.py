"""Run a trained policy (SmolVLA or ACT) on the arm.

`Session` keeps the hub connection, the loaded policy and the camera open between
commands. `move_to(stand)`, or `move_to(task="any instruction")`, adds the two steps the
policy doesn't do reliably itself: it starts above the stand the camera sees the block on (every training episode
started there), and when the policy starts to release, it centers the block with the
camera first (the policy stops a few degrees short).
"""
from __future__ import annotations

import os
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager, redirect_stderr, redirect_stdout
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from lerobot_robot_lego_4_motor_arm.hub import KEYS

from .arm import CLOSE, HOLDING_MAX, STANDS, connect_arm, stand_name

DEFAULT_POLICY = str(Path(__file__).resolve().parents[1] / "outputs/smolvla_hf/checkpoints/v2_006000")
IMG_W, IMG_H = 640, 360  # dataset image size
FPS = 20
# Policy actions are clamped to slightly wider than anything in the dataset; shoulder
# max -40 keeps the jaws above the stand tops.
SAFE = {
    "base_pan.pos": (-135.0, 105.0),
    "shoulder_tilt.pos": (-100.0, -40.0),
    "wrist_roll.pos": (-5.0, 5.0),
    "gripper.pos": (-160.0, 21.0),
}


def instruction(stand: str) -> str:
    """Task text used in the dataset."""
    return f"Put the block on the {stand} stand."


def dataset_image(frame: np.ndarray) -> np.ndarray:
    """Webcam BGR frame -> the 640x360 RGB image stored in the dataset."""
    return cv2.cvtColor(cv2.resize(frame, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)


@contextmanager
def quiet() -> Iterator[None]:
    """Hide everything written to the terminal inside the block, including what C libraries
    write directly (macOS's duplicate-class warnings when lerobot loads PyAV next to OpenCV).
    If the block fails, the hidden output is printed so the error keeps its context."""
    sys.stdout.flush()
    sys.stderr.flush()
    saved = os.dup(1), os.dup(2)
    with tempfile.TemporaryFile() as captured, open(os.dup(captured.fileno()), "w") as text:
        os.dup2(captured.fileno(), 1)
        os.dup2(captured.fileno(), 2)
        try:
            with redirect_stdout(text), redirect_stderr(text):
                yield
        except BaseException:
            text.flush()
            _restore(saved)
            captured.seek(0)
            sys.stderr.write(captured.read().decode(errors="replace"))
            raise
        else:
            _restore(saved)


def _restore(saved: tuple[int, int]) -> None:
    os.dup2(saved[0], 1)
    os.dup2(saved[1], 2)
    os.close(saved[0])
    os.close(saved[1])


def load_policy(path: str):
    """Load a LeRobot policy checkpoint; returns (policy, preprocess, postprocess)."""
    import torch
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    cfg = PreTrainedConfig.from_pretrained(path)
    policy = get_policy_class(cfg.type).from_pretrained(path).to(device).eval()
    policy.config.device = device
    overrides = {"device_processor": {"device": device}}
    if cfg.type == "smolvla":  # trained with --rename_map front -> camera1
        overrides["rename_observations_processor"] = {"rename_map": {"observation.images.front": "observation.images.camera1"}}
    pre, post = make_pre_post_processors(policy.config, pretrained_path=path, preprocessor_overrides=overrides)
    return policy, pre, post


@dataclass
class ArmState:
    """What the chat app draws."""

    joints: dict[str, float] = field(default_factory=lambda: dict.fromkeys(KEYS, 0.0))
    phase: str = "offline"  # offline, warming up, idle, reaching, holding, placing, homing
    block: str | None = None  # stand the block is on, "held", or None if unseen
    holding: bool = False


class Session:
    def __init__(self, policy_path: str = DEFAULT_POLICY, video: str | None = None, show_camera: bool = False,
                 on_state: Callable[[ArmState], None] | None = None, on_log: Callable[[str], None] | None = None):
        self.policy_path = policy_path
        self.video = video  # also record the webcam to this .mp4
        self.show_camera = show_camera  # also show the webcam in a window
        self.on_state = on_state or (lambda s: None)
        self.on_log = on_log or (lambda m: None)
        self.state = ArmState()
        self.lock = threading.Lock()  # one robot command at a time
        self.stop_requested = False
        self.arm = None
        self._resources = ExitStack()

    def log(self, message: str) -> None:
        self.on_log(message)  # on_log may be replaced after connect (the chat app does)

    def publish(self, **changes) -> None:
        for key, value in changes.items():
            setattr(self.state, key, value)
        self.on_state(self.state)

    def read_joints(self) -> dict[str, float]:
        joints = self.arm.pose()
        self.publish(joints=joints)
        return joints

    # -- lifecycle ----------------------------------------------------------------
    def connect(self) -> None:
        self.publish(phase="warming up")
        self.log("loading the policy (first load takes a few seconds)")
        with quiet():
            self.policy, self.pre, self.post = load_policy(self.policy_path)
        self.log("connecting to the hub over Bluetooth")
        self.arm = self._resources.enter_context(connect_arm(self.video, log=self.log, show_camera=self.show_camera))
        self.arm.raise_clear()
        self.read_joints()
        self.publish(phase="idle", block=self.where())
        self.log(f"ready ({self.policy.config.type} on {self.policy.config.device})")

    def close(self) -> None:
        self._resources.close()
        self.publish(phase="offline")

    # -- commands -------------------------------------------------------------------
    def where(self) -> str | None:
        return self.arm.where() if self.arm else None

    def home(self) -> None:
        with self.lock:
            self.publish(phase="homing")
            self.arm.home()
            self.read_joints()
            self.publish(phase="idle", block=self.where())

    def move_to(self, goal: str | None = None, seconds: float = 30.0, task: str | None = None) -> dict:
        """Move the block with the policy, told `task` (default: the dataset sentence for `goal`).
        Without a `goal`, the block is released over the stand the base points at, and the move
        counts as done if the block ends up on a different stand. Returns {"ok", "seconds", "block"}."""
        task = task or instruction(goal)
        with self.lock:
            self.stop_requested = False
            source = self.where()
            if source is None:
                self.log("I can't see the block on any stand")
                return {"ok": False, "reason": "block not visible"}
            if goal and source == goal:
                self.log(f"the block is already on {stand_name(goal)}")
                return {"ok": True, "already": True}
            if goal:
                self.log(f"block is on {stand_name(source)}, moving it to {stand_name(goal)}")
            else:
                self.log(f'block is on {stand_name(source)}, telling the model: "{task}"')
            self.publish(phase="reaching", block=source)
            self.arm.raise_clear()
            self.arm.move(base=STANDS[source], timeout_s=4.0)
            t0 = time.monotonic()
            placed = self._run_policy(task, goal, seconds)
            now = self.where()
            self.publish(holding=False, block=now, phase="idle")
            ok = placed and (now == goal if goal else now not in (None, source))
            elapsed = time.monotonic() - t0
            if ok:
                self.log(f"done: the block is on {stand_name(now)} ({elapsed:.0f}s)")
            elif self.stop_requested:
                self.log("stopped")
            else:
                self.log(f"that didn't work: the block is {'on ' + stand_name(now) if now else 'not on a stand'}")
            return {"ok": ok, "seconds": round(elapsed, 1), "block": now}

    # -- internals ------------------------------------------------------------------
    def _observation(self, joints: dict[str, float], task: str) -> dict:
        import torch

        image = dataset_image(self.arm.camera.frame)
        return {
            "observation.images.front": torch.from_numpy(image).permute(2, 0, 1).float() / 255.0,
            "observation.state": torch.tensor([joints[k] for k in KEYS], dtype=torch.float32),
            "task": task,
        }

    def _next_action(self, obs: dict) -> np.ndarray:
        import torch

        with torch.no_grad():
            return self.post(self.policy.select_action(self.pre(obs))).squeeze().cpu().numpy()

    def _run_policy(self, task: str, goal: str | None, seconds: float) -> bool:
        """Policy control loop at FPS. Returns True once the block has been placed."""
        self.policy.reset()
        t0 = next_t = time.monotonic()
        held_since = None
        try:
            while time.monotonic() - t0 < seconds and not self.stop_requested:
                joints = self.read_joints()
                action = self._next_action(self._observation(joints, task))
                target = {k: float(np.clip(v, *SAFE[k])) for k, v in zip(KEYS, action, strict=True)}
                # Holding = claw stalled on the block (+4..+13) for 0.5 s.
                stalled = 4.0 <= joints["gripper.pos"] <= HOLDING_MAX
                held_since = (held_since or time.monotonic()) if stalled else None
                holding = held_since is not None and time.monotonic() - held_since > 0.5
                if holding != self.state.holding:
                    self.publish(holding=holding, block="held" if holding else self.state.block,
                                 phase="holding" if holding else self.state.phase)
                    if holding:
                        self.log("got it")
                if holding and target["gripper.pos"] < 0 and joints["shoulder_tilt.pos"] > -60:
                    # The policy is about to let go: center the block with the camera first.
                    self.publish(phase="placing")
                    stand = goal or min(STANDS, key=lambda s: abs(STANDS[s] - joints["base_pan.pos"]))
                    self.log(f"lining it up over {stand_name(stand)}")
                    self.arm.target = {**target, "gripper.pos": CLOSE}
                    self.arm.release_over(stand)
                    return True
                self.arm.send(target)
                next_t += 1.0 / FPS
                time.sleep(max(0.0, next_t - time.monotonic()))
            return False
        finally:
            self.read_joints()
