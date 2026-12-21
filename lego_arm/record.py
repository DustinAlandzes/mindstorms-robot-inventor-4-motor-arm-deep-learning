"""Record LeRobot episodes of the scripted pick and place (`lego-arm record`).

One episode = one transfer to a random other stand, labeled with the instruction
("Put the block on the left stand."). Each frame, sampled at --fps:
  action = commanded joint targets, observation.state = measured joint angles,
  observation.images.front = webcam frame resized to 640x360 RGB.
Episodes that fail, need more than one grasp attempt, or don't end with the block seen
on the destination stand are discarded. Stop between episodes: touch /tmp/stop_recording.
The dataset is finalized every `batch` episodes, so an interruption loses at most one batch
(killing the process while it saves corrupts the parquet files).
"""
import os
import random
import signal
import threading
import time
from pathlib import Path

import numpy as np

from .arm import SAFE_SHOULDER, STANDS, Arm, stand_of
from .camera import Camera, find_block
from .bluetooth import KEYS, Hub
from .policy import FPS, IMG_H, IMG_W, dataset_image, instruction

STOP_FILE = "/tmp/stop_recording"


def features() -> dict:
    names = list(KEYS)
    return {
        "action": {"dtype": "float32", "shape": (4,), "names": names},
        "observation.state": {"dtype": "float32", "shape": (4,), "names": names},
        "observation.images.front": {"dtype": "video", "shape": (IMG_H, IMG_W, 3), "names": ["height", "width", "channels"]},
    }


class FrameSampler:
    """Collects (action, state, image) at a fixed rate in a background thread while recording."""

    def __init__(self, arm: Arm, camera: Camera, fps: int):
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
                state = self.arm.pose()
                self.frames.append({
                    "action": np.array([self.arm.target[k] for k in KEYS], dtype=np.float32),
                    "observation.state": np.array([state[k] for k in KEYS], dtype=np.float32),
                    "observation.images.front": dataset_image(self.camera.frame),
                })
            time.sleep(max(0.0, next_t - time.monotonic()))

    def start(self) -> None:
        self.frames, self.recording = [], True

    def stop(self) -> list[dict]:
        self.recording = False
        return self.frames


def run(start: str, episodes: int, root: str, repo_id: str, batch: int = 20, seed: int = 0,
        random_start: bool = False, snap_dir: str | None = None) -> None:
    """Record `episodes` transfers starting with the block on `start`."""
    rng = random.Random(seed)
    camera, hub = Camera(snap_dir=snap_dir), Hub()
    stand, saved = start, 0
    try:
        hub.connect()
        arm = Arm(hub, camera)
        arm.raise_clear()
        sampler = FrameSampler(arm, camera, FPS)
        while saved < episodes and not os.path.exists(STOP_FILE):
            want = min(batch, episodes - saved)
            n, stand = _record_batch(arm, camera, sampler, rng, stand, want, Path(root), repo_id, random_start)
            saved += n
            if n < want:
                break  # failures or the stop file
        sampler.running = False
    finally:
        hub.close()
        camera.close()
        print(f"recorded {saved} episodes; the block is now on the {stand} stand")


def _record_batch(arm, camera, sampler, rng, stand, count, root, repo_id, random_start):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    if root.exists():
        dataset = LeRobotDataset.resume(repo_id, root=root)
    else:
        dataset = LeRobotDataset.create(repo_id, fps=FPS, features=features(), root=root,
                                        robot_type="4_motor_lego_arm", use_videos=True)
    saved = failed = 0
    try:
        while saved < count and failed < 3 and not os.path.exists(STOP_FILE):
            src, dst = stand, rng.choice([s for s in STANDS if s != stand])
            if random_start:
                arm.move(shoulder=SAFE_SHOULDER)
                arm.move(base=rng.uniform(-130.0, 100.0), timeout_s=4.0)
            sampler.start()
            attempt = arm.transfer(src, dst)
            frames = sampler.stop()
            if not attempt:
                failed += 1
                print(f"  discarded failed episode ({failed} failures)")
                continue
            stand = dst
            if attempt > 1:
                failed += 1
                print(f"  discarded: needed {attempt} grasp attempts")
                continue
            if stand_of(find_block(camera.latest())) != dst:
                print(f"  discarded: block not seen on the {dst} stand; stopping")
                failed = 3
                break
            for frame in frames:
                dataset.add_frame({**frame, "task": instruction(dst)})
            dataset.save_episode()
            saved += 1
            print(f"saved episode {dataset.num_episodes - 1}: {src}->{dst}, {len(frames)} frames")
        if failed >= 3:
            print("stopping: 3 failures, check the block")
    finally:
        previous = signal.signal(signal.SIGINT, signal.SIG_IGN)  # never interrupt the finalize
        dataset.finalize()
        signal.signal(signal.SIGINT, previous)
        print(f"dataset {root}: {dataset.num_episodes} episodes")
    return saved, stand
