"""Record LeRobot episodes of the scripted pick-and-place (scripts/pick_place.py).

One episode = one transfer. With --instructions, the destination is chosen at random
from the other two stands and the episode's task text names it
("Put the block on the left stand."), for language-conditioned policies such as SmolVLA.
Without it, the fixed rotation front -> left -> right -> front is used.

Each frame (sampled at a fixed --fps by a background thread):
  action             = joint targets the controller is commanding
  observation.state  = measured joint angles from the hub
  observation.images.front = current webcam frame, resized to 640x360 RGB

Failed transfers are discarded. Start with the block on any stand:

    .venv/bin/python scripts/record_scripted.py --start front --episodes 30
"""
from __future__ import annotations

import argparse
import os
import signal
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import pick_place as pp  # noqa: E402
from arm_control import KEYS  # noqa: E402

NEXT = {"front": "left", "left": "right", "right": "front"}
TASK = "Move the block to the next stand (front to left, left to right, right to front)."


def instruction(dst: str) -> str:
    return f"Put the block on the {dst} stand."
IMG_W, IMG_H = 640, 360


def features() -> dict:
    names = list(KEYS)
    return {
        "action": {"dtype": "float32", "shape": (4,), "names": names},
        "observation.state": {"dtype": "float32", "shape": (4,), "names": names},
        "observation.images.front": {"dtype": "video", "shape": (IMG_H, IMG_W, 3), "names": ["height", "width", "channels"]},
    }


class FrameSampler:
    """Samples (action, state, image) at a fixed rate while recording is on."""

    def __init__(self, arm: pp.Arm, camera: pp.Camera, fps: int):
        self.arm, self.camera, self.period = arm, camera, 1.0 / fps
        self.frames: list[dict] = []
        self.recording = False
        self.running = True
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self) -> None:
        next_t = time.monotonic()
        while self.running:
            next_t += self.period
            if self.recording and self.camera.frame is not None:
                image = cv2.cvtColor(cv2.resize(self.camera.frame, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
                state = self.arm.pose()
                self.frames.append({
                    "action": np.array([self.arm.target[k] for k in KEYS], dtype=np.float32),
                    "observation.state": np.array([state[k] for k in KEYS], dtype=np.float32),
                    "observation.images.front": image,
                })
            time.sleep(max(0.0, next_t - time.monotonic()))

    def start(self) -> None:
        self.frames = []
        self.recording = True

    def stop(self) -> list[dict]:
        self.recording = False
        return self.frames


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--start", choices=sorted(NEXT), required=True, help="stand the block is on now")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--root", default="outputs/lego_pick_place_scripted")
    parser.add_argument("--repo-id", default="local/lego_pick_place_scripted")
    parser.add_argument("--instructions", action="store_true", help="random destination, task text names it")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--snap-dir", help="save camera frames at each pick/place step (debugging)")
    parser.add_argument("--random-start", action="store_true",
                        help="before each episode (unrecorded), rotate to a random base angle so the start pose doesn't reveal the source stand")
    args = parser.parse_args()
    import random

    rng = random.Random(args.seed)

    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot_robot_4_motor_lego_arm.config_four_motor_lego_arm import FourMotorLegoArmConfig
    from lerobot_robot_4_motor_lego_arm.four_motor_lego_arm import FourMotorLegoArm

    root = Path(args.root)
    if root.exists():
        dataset = LeRobotDataset.resume(args.repo_id, root=root)
    else:
        dataset = LeRobotDataset.create(args.repo_id, fps=args.fps, features=features(), root=root,
                                        robot_type="4_motor_lego_arm", use_videos=True)

    pp.SNAP = pp.Camera(args.snap_dir)
    robot = FourMotorLegoArm(FourMotorLegoArmConfig(command_mode="packet_write", program_path="gyro/hub_receiver.py"))
    robot.connect()
    sampler = None
    saved = failed = 0
    stand = args.start
    try:
        arm = pp.Arm(robot)
        arm.move(shoulder=pp.SAFE_SHOULDER, gripper=pp.RELEASE, wrist=0.0)
        sampler = FrameSampler(arm, pp.SNAP, args.fps)
        while saved < args.episodes and not os.path.exists("/tmp/stop_recording"):
            if args.instructions:
                dst = rng.choice([s for s in NEXT if s != stand])
                task = instruction(dst)
            else:
                dst, task = NEXT[stand], TASK
            if args.random_start:
                arm.move(shoulder=pp.SAFE_SHOULDER)
                arm.move(base=rng.uniform(-130.0, 100.0), timeout_s=4.0)
            sampler.start()
            if args.snap_dir:
                print(f"episode attempt: {stand} -> {dst}", flush=True)
            ok = pp.transfer(arm, stand, dst)
            frames = sampler.stop()
            if ok and pp.LAST_PICK_ATTEMPTS > 1:
                print(f"  discarded: needed {pp.LAST_PICK_ATTEMPTS} grasp attempts (block may be held off-center)")
                stand = dst
                failed += 1
                if failed >= 3:
                    print("stopping: 3 failures, check the block")
                    break
                continue
            if not ok:
                failed += 1
                print(f"  discarded failed episode ({failed} failures)")
                if failed >= 3:
                    print("stopping: 3 failures, check the block")
                    break
                continue
            # Confirm with the camera that the block is on the destination stand.
            from block_vision import find_block

            found = find_block(pp.SNAP.latest())
            if found is None or abs(found[0] - pp.STAND_X[dst]) > 40 or abs(found[1] - pp.STAND_Y[dst]) > 30:
                print(f"  discarded: block not seen on {dst} stand ({found})")
                failed += 1
                break
            for frame in frames:
                dataset.add_frame({**frame, "task": task})
            dataset.save_episode()
            saved += 1
            print(f"saved episode {dataset.num_episodes - 1}: {stand}->{dst}, {len(frames)} frames ({saved}/{args.episodes})")
            stand = dst
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)  # never interrupt the dataset finalize
        if sampler is not None:
            sampler.running = False
        robot.disconnect()
        pp.SNAP.close()
        dataset.finalize()
        print(f"dataset {root}: {dataset.num_episodes} episodes; block is now on the {stand} stand")


if __name__ == "__main__":
    main()
