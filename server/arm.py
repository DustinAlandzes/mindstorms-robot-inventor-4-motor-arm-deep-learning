"""Arm motions, stand calibration, and the scripted pick and place.

All angles are motor degrees as reported by the hub. The values below were measured on
hardware with the webcam looking down at the robot from the front; moving the camera or
the robot means re-measuring STANDS, STAND_X and STAND_Y.
"""
from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager

from .camera import Camera, find_block
from .bluetooth import KEYS, Hub

# -- calibration --------------------------------------------------------------
# Commanded base angle over each stand. The base stops 3-6 deg short, so these sit past
# the stand; grasps are tuned to where it actually stops.
STANDS = {"right": 90.0, "front": -14.0, "left": -118.0}
# Image position of the block's yellow top when it sits centered on each stand.
STAND_X = {"right": 981.0, "front": 718.0, "left": 412.0}
STAND_Y = {"right": 374.0, "front": 455.0, "left": 405.0}
LABEL = {"left": "left", "front": "middle", "right": "right"}  # names used in messages
ALIASES = {"middle": "front", "center": "front", "centre": "front"}
PX_PER_DEG = 3.0  # image x moves ~3 px per degree of base near the stands

# -- motion constants (degrees) -------------------------------------------------
LIMITS = {  # same as client/receiver.py
    "base_pan.pos": (-270.0, 270.0),
    "shoulder_tilt.pos": (-150.0, 60.0),
    "wrist_roll.pos": (-180.0, 180.0),
    "gripper.pos": (-170.0, 21.0),
}
SAFE_SHOULDER = -95.0  # high enough to rotate without sweeping a stand
CARRY_SHOULDER = -90.0
APPROACH_SHOULDER = -64.0  # fast down to here, then ease the rest
HOVER_SHOULDER = -55.0  # held block just above a stand top, for camera alignment
GRASP_SHOULDER = -50.0  # jaws at block height; the lower jaw may rest on the frame
PLACE_SHOULDER = -47.0
OPEN, RELEASE, CLOSE = -150.0, -120.0, 20.0  # claw: positive closes
HOLDING_MAX = 13.0  # a held block stalls the claw near +10; empty closes to ~+15
SLOW_DEG_S = 60.0
CARRY_DEG_S = 150.0  # base speed while holding; full speed can fling the block
ALIGN_TOL_PX = 12.0
JOINT = {"base": "base_pan.pos", "shoulder": "shoulder_tilt.pos", "wrist": "wrist_roll.pos", "gripper": "gripper.pos"}


def parse_stand(text: str) -> str | None:
    """The stand named in free text ("middle please" -> "front"), or None."""
    for word in text.lower().replace(".", " ").replace(",", " ").split():
        stand = ALIASES.get(word, word)
        if stand in STANDS:
            return stand
    return None


def stand_name(stand: str) -> str:
    """How a stand is called in messages: "the middle stand"."""
    return f"the {LABEL[stand]} stand"


def stand_of(found: tuple[float, float] | None) -> str | None:
    """The stand a detected block is sitting on, or None."""
    if found is None:
        return None
    name = min(STAND_X, key=lambda n: abs(STAND_X[n] - found[0]))
    ok = abs(found[0] - STAND_X[name]) <= 60 and abs(found[1] - STAND_Y[name]) <= 40
    return name if ok else None


def clamp(joints: dict[str, float], limits: dict = LIMITS) -> dict[str, float]:
    out = {}
    for key in KEYS:
        value = float(joints[key])
        if value != value:  # NaN
            raise ValueError(f"{key} is NaN")
        lo, hi = limits[key]
        out[key] = min(hi, max(lo, value))
    return out


class Arm:
    def __init__(self, hub: Hub, camera: Camera | None = None, log: Callable[[str], None] = print):
        self.hub, self.camera, self.log = hub, camera, log
        self.target = hub.joints()

    def pose(self) -> dict[str, float]:
        return self.hub.joints()

    def send(self, targets: dict[str, float]) -> None:
        self.target = clamp(targets)
        self.hub.send(self.target)

    def move(self, timeout_s: float = 3.0, tolerance: float = 4.0, **joints: float) -> dict[str, float]:
        """Move the named joints (base=, shoulder=, wrist=, gripper=) and wait until they
        arrive, stall against something (block, frame) for 0.25 s, or time out."""
        moving = [JOINT[k] for k in joints]
        self.target = clamp({**self.target, **{JOINT[k]: v for k, v in joints.items()}})
        deadline = time.monotonic() + timeout_s
        last, still_since = None, None
        while True:
            self.hub.send(self.target)  # resend: a dropped BLE write must not strand the arm
            time.sleep(0.04)
            pose = self.pose()
            if all(abs(pose[k] - self.target[k]) <= tolerance for k in moving) or time.monotonic() > deadline:
                return pose
            if last is not None and all(abs(pose[k] - last[k]) < 0.5 for k in moving):
                still_since = still_since or time.monotonic()
                if time.monotonic() - still_since > 0.25:
                    return pose
            else:
                still_since = None
            last = pose

    def ease(self, joint: str, value: float, deg_s: float = SLOW_DEG_S) -> dict[str, float]:
        """Move one joint at a limited speed, then settle."""
        key = JOINT[joint]
        start = self.target[key]
        steps = max(1, int(abs(value - start) / deg_s / 0.05))
        for i in range(1, steps + 1):
            self.send({**self.target, key: start + (value - start) * i / steps})
            time.sleep(0.05)
        return self.move(**{joint: value})

    def raise_clear(self) -> None:
        self.move(shoulder=SAFE_SHOULDER, gripper=RELEASE, wrist=0.0)

    def home(self) -> None:
        self.raise_clear()
        self.move(base=0.0, timeout_s=4.0)

    def holding(self) -> bool:
        return self.pose()["gripper.pos"] <= HOLDING_MAX

    def find(self, settle_s: float = 0.15) -> tuple[float, float] | None:
        """Image position of the block's yellow top, or None (also without a camera)."""
        return find_block(self.camera.latest(settle_s)) if self.camera else None

    def where(self, settle_s: float = 0.2) -> str | None:
        """The stand the camera sees the block on."""
        return stand_of(self.find(settle_s))

    # -- scripted pick and place ------------------------------------------------
    def pick(self, stand: str, attempts: int = 3) -> int:
        """Grasp the block on `stand` and lift it. Returns the attempt that worked, 0 if none."""
        for attempt in range(1, attempts + 1):
            self.move(shoulder=SAFE_SHOULDER, gripper=OPEN)
            if abs(self.pose()["base_pan.pos"] - STANDS[stand]) > 15:
                # From far away, go above the stand first, then make the small camera
                # correction, as in every successful recorded pick.
                self.move(base=STANDS[stand], timeout_s=4.0)
            self.move(base=self._pick_base(stand))
            self.move(shoulder=APPROACH_SHOULDER)
            self.ease("shoulder", GRASP_SHOULDER)
            pose = self.move(gripper=CLOSE, timeout_s=2.0)
            held = pose["gripper.pos"] <= HOLDING_MAX
            self.log(f"  pick {stand} attempt {attempt}: gripper {pose['gripper.pos']:.0f} -> {'holding' if held else 'MISSED'}")
            if held:
                self.move(shoulder=CARRY_SHOULDER)
                if self.holding():
                    return attempt
                self.log("  dropped while lifting")
            self.ease("shoulder", APPROACH_SHOULDER)  # back off gently so open jaws don't drag it
            self.move(gripper=OPEN)
        return 0

    def place(self, stand: str) -> bool:
        """Carry the held block over `stand`, center it with the camera, and release."""
        self.move(shoulder=CARRY_SHOULDER)
        self.ease("base", STANDS[stand], deg_s=CARRY_DEG_S)
        if not self.holding():
            self.log(f"  lost the block while carrying to {stand}")
            return False
        self.move(shoulder=APPROACH_SHOULDER)
        self.release_over(stand)
        return True

    def release_over(self, stand: str) -> None:
        """Hover, center the held block over `stand` with the camera, lower, release, raise."""
        self.ease("shoulder", HOVER_SHOULDER)
        self.align_over(stand)
        self.ease("shoulder", PLACE_SHOULDER)
        self.move(gripper=RELEASE)
        self.move(shoulder=SAFE_SHOULDER)

    def transfer(self, src: str, dst: str) -> int:
        """Scripted move from `src` to `dst`. Returns the grasp attempt used, 0 on failure."""
        start = time.monotonic()
        attempt = self.pick(src)
        if not attempt:
            self.log(f"FAILED to pick from {src}")
            return 0
        if not self.place(dst):
            return 0
        self.log(f"moved {src} -> {dst} in {time.monotonic() - start:.1f}s")
        return attempt

    def align_over(self, stand: str, max_steps: int = 5) -> None:
        """Rotate the base until the held block's yellow top is over the stand in the image."""
        dx = None
        for _ in range(max_steps):
            found = self.find()
            if found is None:
                self.log("  align: block not visible")
                return
            dx = STAND_X[stand] - found[0]
            if abs(dx) <= ALIGN_TOL_PX:
                break
            step = max(-12.0, min(12.0, dx / PX_PER_DEG))
            self.move(base=self.target["base_pan.pos"] + step, tolerance=1.5, timeout_s=1.5)
        self.log(f"  align {stand}: base {self.target['base_pan.pos']:.0f}, dx {dx:.0f}px")

    def _pick_base(self, stand: str) -> float:
        """Base angle for the grasp, shifted by how far the block sits from the stand center."""
        found = self.find(0.05)
        if found is None:
            return STANDS[stand]
        return STANDS[stand] + max(-10.0, min(10.0, (found[0] - STAND_X[stand]) / PX_PER_DEG))


@contextmanager
def connect_arm(video: str | None = None, log: Callable[[str], None] = print,
                show_camera: bool = False) -> Iterator[Arm]:
    """Connect to the hub and open the webcam (optionally recording to `video` and showing it
    in a window); close both after."""
    camera, hub = Camera(video=video, show=show_camera), Hub()
    try:
        hub.connect()
        yield Arm(hub, camera, log=log)
    finally:
        hub.close()
        camera.close()
