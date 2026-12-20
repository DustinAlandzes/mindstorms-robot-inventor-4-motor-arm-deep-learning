"""Pick the block from one stand and place it on another.

Waypoints were found on hardware with the camera looking down at the robot
from the front (see "Arm Control Notes" in AGENTS.md). Uses gyro/hub_receiver.py
in packet_write mode; nothing else may hold the hub connection.

    .venv/bin/python scripts/pick_place.py front left
    .venv/bin/python scripts/pick_place.py --cycle left front right --rounds 3
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from arm_control import KEYS, clamp_pose  # noqa: E402

# Base targets after visual alignment converged (the base undershoots, so these sit past the stand).
STANDS = {"right": 90.0, "front": -14.0, "left": -118.0}
# Image x of the block's yellow top when it sits centered on each stand
# (camera looking down at the robot from the front; see block_vision.py).
STAND_X = {"right": 981.0, "front": 718.0, "left": 412.0}
STAND_Y = {"right": 374.0, "front": 455.0, "left": 405.0}
LABEL = {"left": "left", "front": "middle", "right": "right"}  # what to call each stand in messages
ALIASES = {"middle": "front", "center": "front", "centre": "front"}


def parse_stand(text: str) -> str | None:
    """The stand named in free text ("middle please" -> "front"), or None."""
    for word in text.lower().replace(".", " ").replace(",", " ").split():
        stand = ALIASES.get(word, word)
        if stand in STANDS:
            return stand
    return None
HOVER_SHOULDER = -55.0  # block just above the stand top, used for visual alignment
PX_PER_DEG = 3.0  # image x moves about +3 px per +1 deg of base near the stands
ALIGN_TOL_PX = 12.0
SAFE_SHOULDER = -95.0  # high enough to rotate the base without sweeping a stand
GRASP_SHOULDER = -50.0  # jaws at block height; the lower jaw may rest on the frame here
PLACE_SHOULDER = -47.0
CARRY_SHOULDER = -90.0
OPEN = -150.0
RELEASE = -120.0
CLOSE = 20.0
HOLDING_MAX = 13.0  # a held block stalls the claw near +10; empty closes to about +15
APPROACH_SHOULDER = -64.0  # fast down to here, then ease the last part so the jaws do not knock the block
SLOW_DEG_S = 60.0
CARRY_DEG_S = 150.0  # base speed while holding the block; full speed can fling it out

SNAP = None  # Camera, created in main()


class Camera:
    """Continuous reader so snapshots are current, not buffered frames."""

    def __init__(self, out_dir: str | None, video_path: str | None = None):
        import threading

        import cv2

        self.cv2 = cv2
        self.out = Path(out_dir) if out_dir else None
        if self.out:
            self.out.mkdir(parents=True, exist_ok=True)
        self.cap = cv2.VideoCapture(0)
        self.frame = None
        self.writer = None
        self.video_path = video_path
        self.frame_times: list[float] = []  # wall-clock time of each written frame, for syncing videos
        if video_path:
            w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            self.writer = cv2.VideoWriter(video_path, cv2.VideoWriter_fourcc(*"avc1"), 30.0, (w, h))
        self.running = True
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self) -> None:
        while self.running:
            ok, frame = self.cap.read()
            if ok:
                self.frame = frame
                if self.writer is not None:
                    self.writer.write(frame)
                    self.frame_times.append(time.time())

    def snap(self, name: str) -> None:
        if self.out and self.frame is not None:
            self.cv2.imwrite(str(self.out / f"{name}.jpg"), self.frame)

    def latest(self, settle_s: float = 0.15):
        time.sleep(settle_s)  # let motion blur settle and a fresh frame arrive
        return None if self.frame is None else self.frame.copy()

    def close(self) -> None:
        self.running = False
        time.sleep(0.1)
        self.cap.release()
        if self.writer is not None:
            self.writer.release()
            import json

            Path(self.video_path + ".times.json").write_text(json.dumps(self.frame_times))


def snap(name: str) -> None:
    if SNAP is not None:
        SNAP.snap(name)


class Arm:
    def __init__(self, robot):
        self.robot = robot
        self.target = {k: float(v) for k, v in robot.get_observation().items() if k in KEYS}

    def pose(self) -> dict[str, float]:
        obs = self.robot.get_observation()
        return {k: float(obs[k]) for k in KEYS}

    def move(self, timeout_s: float = 3.0, tolerance: float = 4.0, **joints: float) -> dict[str, float]:
        """Send targets and wait until reached or until the moving joints stop (stall)."""
        names = {"base": "base_pan.pos", "shoulder": "shoulder_tilt.pos", "wrist": "wrist_roll.pos", "gripper": "gripper.pos"}
        self.target = clamp_pose({**self.target, **{names[k]: v for k, v in joints.items()}})
        moving = [names[k] for k in joints]
        deadline = time.monotonic() + timeout_s
        last = None
        still_since = None
        while True:
            self.robot.send_action(self.target)
            time.sleep(0.04)
            pose = self.pose()
            if all(abs(pose[k] - self.target[k]) <= tolerance for k in moving):
                return pose
            if last is not None and all(abs(pose[k] - last[k]) < 0.5 for k in moving):
                still_since = still_since or time.monotonic()
                if time.monotonic() - still_since > 0.25:
                    return pose  # stalled against something (block, frame): accept
            else:
                still_since = None
            last = pose
            if time.monotonic() > deadline:
                return pose

    def ease(self, joint: str, value: float, deg_s: float = SLOW_DEG_S) -> dict[str, float]:
        """Move one joint at a limited speed by stepping the target, then settle."""
        names = {"shoulder": "shoulder_tilt.pos", "base": "base_pan.pos"}
        key = names[joint]
        start = self.target[key]
        steps = max(1, int(abs(value - start) / deg_s / 0.05))
        for i in range(1, steps + 1):
            self.target = clamp_pose({**self.target, key: start + (value - start) * i / steps})
            self.robot.send_action(self.target)
            time.sleep(0.05)
        return self.move(**{joint: value})


def pick_base(stand: str) -> float:
    """Base angle for the grasp, shifted by how far the block sits from the stand center."""
    from block_vision import find_block

    frame = SNAP.latest(0.05) if SNAP else None
    found = find_block(frame) if frame is not None else None
    if found is None:
        return STANDS[stand]
    offset = max(-10.0, min(10.0, (found[0] - STAND_X[stand]) / PX_PER_DEG))
    return STANDS[stand] + offset


LAST_PICK_ATTEMPTS = 0


def pick(arm: Arm, stand: str, attempts: int = 3) -> bool:
    global LAST_PICK_ATTEMPTS
    for attempt in range(1, attempts + 1):
        LAST_PICK_ATTEMPTS = attempt
        arm.move(shoulder=SAFE_SHOULDER, gripper=OPEN)
        if abs(arm.pose()["base_pan.pos"] - STANDS[stand]) > 15:
            # Coming from elsewhere: go above the stand first, then make the small
            # camera-based correction, as in every successful recorded pick.
            arm.move(base=STANDS[stand], timeout_s=4.0)
        arm.move(base=pick_base(stand))
        arm.move(shoulder=APPROACH_SHOULDER)
        arm.ease("shoulder", GRASP_SHOULDER)
        snap(f"{stand}_pregrasp_{attempt}")
        pose = arm.move(gripper=CLOSE, timeout_s=2.0)
        held = pose["gripper.pos"] <= HOLDING_MAX
        print(f"  pick {stand} attempt {attempt}: gripper {pose['gripper.pos']:.0f} -> {'holding' if held else 'MISSED'}")
        if held:
            arm.move(shoulder=CARRY_SHOULDER)
            snap(f"{stand}_lifted_{attempt}")
            pose = arm.pose()
            if pose["gripper.pos"] <= HOLDING_MAX:
                return True
            print("  dropped while lifting")
        arm.ease("shoulder", APPROACH_SHOULDER)  # back off gently so the open jaws do not drag the block
        arm.move(gripper=OPEN)
    return False


def align_over(arm: Arm, stand: str, max_steps: int = 5) -> float | None:
    """Rotate the base until the held block's yellow top is over the stand in the image."""
    from block_vision import find_block

    dx = None
    for _ in range(max_steps):
        frame = SNAP.latest() if SNAP else None
        found = find_block(frame) if frame is not None else None
        if found is None:
            print("  align: block not visible")
            return None
        dx = STAND_X[stand] - found[0]
        if abs(dx) <= ALIGN_TOL_PX:
            break
        step = max(-12.0, min(12.0, dx / PX_PER_DEG))
        arm.move(base=arm.target["base_pan.pos"] + step, tolerance=1.5, timeout_s=1.5)
    print(f"  align {stand}: base {arm.target['base_pan.pos']:.0f}, dx {dx:.0f}px")
    return dx


def place(arm: Arm, stand: str) -> bool:
    arm.move(shoulder=CARRY_SHOULDER)
    snap(f"{stand}_carry_start")
    arm.ease("base", STANDS[stand], deg_s=CARRY_DEG_S)
    snap(f"{stand}_carry_end")
    if arm.pose()["gripper.pos"] > HOLDING_MAX:
        print(f"  lost the block while carrying to {stand} (gripper {arm.pose()['gripper.pos']:.0f})")
        return False
    arm.move(shoulder=APPROACH_SHOULDER)
    arm.ease("shoulder", HOVER_SHOULDER)
    align_over(arm, stand)
    arm.ease("shoulder", PLACE_SHOULDER)
    snap(f"{stand}_prerelease")
    arm.move(gripper=RELEASE)
    arm.move(shoulder=SAFE_SHOULDER)
    snap(f"{stand}_placed")
    return True


def transfer(arm: Arm, src: str, dst: str) -> bool:
    start = time.monotonic()
    if not pick(arm, src):
        print(f"FAILED to pick from {src}")
        return False
    if not place(arm, dst):
        return False
    print(f"moved {src} -> {dst} in {time.monotonic() - start:.1f}s")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stands", nargs="*", help="source and destination stand")
    parser.add_argument("--cycle", nargs="+", choices=sorted(STANDS), help="visit stands in order, starting where the block is")
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--snap-dir", help="save camera frames at grasp, lift and place")
    parser.add_argument("--video", help="record the camera to this .mp4 while running")
    args = parser.parse_args()
    global SNAP
    SNAP = Camera(args.snap_dir, args.video)

    from lerobot_robot_4_motor_lego_arm.config_four_motor_lego_arm import FourMotorLegoArmConfig
    from lerobot_robot_4_motor_lego_arm.four_motor_lego_arm import FourMotorLegoArm

    if args.cycle:
        order = args.cycle * args.rounds + [args.cycle[0]]
        moves = list(zip(order, order[1:]))
    elif len(args.stands) == 2:
        moves = [tuple(args.stands)]
    else:
        parser.error("give SRC DST or --cycle")

    robot = FourMotorLegoArm(FourMotorLegoArmConfig(command_mode="packet_write", program_path="gyro/hub_receiver.py"))
    robot.connect()
    try:
        arm = Arm(robot)
        arm.move(shoulder=SAFE_SHOULDER, gripper=RELEASE, wrist=0.0)
        ok = 0
        t0 = time.monotonic()
        for src, dst in moves:
            if not transfer(arm, src, dst):
                break
            ok += 1
        print(f"{ok}/{len(moves)} transfers in {time.monotonic() - t0:.1f}s")
    finally:
        robot.disconnect()
        SNAP.close()


if __name__ == "__main__":
    main()
