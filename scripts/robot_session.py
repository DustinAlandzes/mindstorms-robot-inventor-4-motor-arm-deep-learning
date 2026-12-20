"""A long-lived robot session: one BLE connection, one loaded policy, one camera.

Same behavior as `run_policy.py --assist --start-over-block`, but kept open between
commands so each instruction starts in seconds. Used by `robot_tui.py`.

    session = RobotSession(policy_path, on_state=print, on_log=print)
    session.connect()
    session.move_to("left")
    session.close()
"""
from __future__ import annotations

import json
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from collections.abc import Callable

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import pick_place as pp  # noqa: E402
from arm_control import KEYS  # noqa: E402
from async_chunks import AsyncChunker  # noqa: E402
from block_vision import find_block  # noqa: E402
from record_scripted import IMG_H, IMG_W  # noqa: E402

DEFAULT_POLICY = "outputs/smolvla_hf/checkpoints/v2_006000"
# Policy actions are clamped to slightly wider than anything in the dataset; shoulder
# max -40 keeps the jaws above the stand tops.
SAFE = {
    "base_pan.pos": (-135.0, 105.0),
    "shoulder_tilt.pos": (-100.0, -40.0),
    "wrist_roll.pos": (-5.0, 5.0),
    "gripper.pos": (-160.0, 21.0),
}
from pick_place import LABEL, parse_stand  # noqa: E402,F401  (re-exported for run_policy)


def connect_with_retry(robot) -> None:
    # macOS CoreBluetooth sometimes drops the first connection during service discovery.
    try:
        robot.connect()
    except Exception as error:  # noqa: BLE001
        print(f"connect failed ({type(error).__name__}: {error}); retrying once")
        time.sleep(2)
        robot.connect()


@dataclass
class ArmState:
    joints: dict[str, float] = field(default_factory=lambda: {k: 0.0 for k in KEYS})
    phase: str = "offline"  # offline, warming up, idle, reaching, holding, placing, homing
    block: str | None = None  # stand the block is on, "held", or None if unseen
    holding: bool = False


def stand_of(found: tuple[float, float] | None) -> str | None:
    if found is None:
        return None
    name = min(pp.STAND_X, key=lambda n: abs(pp.STAND_X[n] - found[0]))
    ok = abs(found[0] - pp.STAND_X[name]) <= 60 and abs(found[1] - pp.STAND_Y[name]) <= 40
    return name if ok else None


class RobotSession:
    def __init__(self, policy_path: str = DEFAULT_POLICY, video_dir: str | None = None,
                 on_state: Callable[[ArmState], None] | None = None,
                 on_log: Callable[[str], None] | None = None, fps: int = 20, async_inference: bool | None = None):
        self.policy_path = policy_path
        self.video_dir = Path(video_dir) if video_dir else None
        self.on_state = on_state or (lambda s: None)
        self.on_log = on_log or (lambda m: None)
        self.period = 1.0 / fps
        self.fps = fps
        self.async_inference = async_inference
        self.state = ArmState()
        self.lock = threading.Lock()  # one robot command at a time
        self.robot = self.arm = self.policy = self.pre = self.post = None
        self.events = None
        self.inference_s: float | None = None  # measured once at connect
        self.stop_requested = False

    # -- helpers --------------------------------------------------------------
    def _log(self, message: str) -> None:
        if self.events and not self.events.closed:
            self.events.write(json.dumps({"t": time.time(), "log": message}) + "\n")
            self.events.flush()
        self.on_log(message)

    def _publish(self, **changes) -> None:
        for key, value in changes.items():
            setattr(self.state, key, value)
        self.on_state(self.state)

    def _read_joints(self) -> dict[str, float]:
        joints = self.arm.pose()
        self._publish(joints=joints)
        return joints

    # -- lifecycle ------------------------------------------------------------
    def connect(self) -> None:
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import get_policy_class, make_pre_post_processors
        from lerobot_robot_4_motor_lego_arm.config_four_motor_lego_arm import FourMotorLegoArmConfig
        from lerobot_robot_4_motor_lego_arm.four_motor_lego_arm import FourMotorLegoArm

        self._publish(phase="warming up")
        video = None
        if self.video_dir:
            self.video_dir.mkdir(parents=True, exist_ok=True)
            video = str(self.video_dir / "webcam.mp4")
            self.events = open(self.video_dir / "events.jsonl", "a")
        self._log("loading the policy (first load takes a few seconds)")
        device = "mps" if torch.backends.mps.is_available() else "cpu"
        cfg = PreTrainedConfig.from_pretrained(self.policy_path)
        self.policy = get_policy_class(cfg.type).from_pretrained(self.policy_path).to(device).eval()
        self.policy.config.device = device
        overrides = {"device_processor": {"device": device}}
        if cfg.type == "smolvla":
            overrides["rename_observations_processor"] = {"rename_map": {"observation.images.front": "observation.images.camera1"}}
        self.pre, self.post = make_pre_post_processors(self.policy.config, pretrained_path=self.policy_path,
                                                       preprocessor_overrides=overrides)
        pp.SNAP = pp.Camera(None, video)
        self._log("connecting to the hub over Bluetooth")
        self.robot = FourMotorLegoArm(FourMotorLegoArmConfig(command_mode="packet_write", program_path="gyro/hub_receiver.py"))
        try:
            connect_with_retry(self.robot)
        except TimeoutError as error:
            raise RuntimeError("the hub isn't advertising over Bluetooth. Turn it on with the center button "
                               "(if its light is green, a program is still running: press the Bluetooth button once)") from error
        self.arm = pp.Arm(self.robot)
        self.arm.move(shoulder=pp.SAFE_SHOULDER, gripper=pp.RELEASE, wrist=0.0)
        self._read_joints()
        self._publish(phase="idle", block=self.where())
        self.inference_s = self._time_inference()
        self._log(f"ready ({cfg.type} on {device}, {self.inference_s:.1f}s per action chunk)")

    def _time_inference(self) -> float:
        frame = pp.SNAP.latest(0.3)
        image = cv2.cvtColor(cv2.resize(frame, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        joints = self.arm.pose()
        obs = {"observation.images.front": torch.from_numpy(image).permute(2, 0, 1).float() / 255.0,
               "observation.state": torch.tensor([joints[k] for k in KEYS], dtype=torch.float32),
               "task": "Put the block on the front stand."}
        times = []
        for _ in range(2):
            t = time.monotonic()
            with torch.no_grad():
                self.policy.predict_action_chunk(self.pre(obs))
            times.append(time.monotonic() - t)
        self.policy.reset()
        return times[-1]

    def close(self) -> None:
        try:
            if self.robot is not None and self.robot.is_connected:
                self.robot.disconnect()
        finally:
            if pp.SNAP is not None:
                pp.SNAP.close()
            if self.events:
                self.events.close()
            self._publish(phase="offline")

    # -- commands -------------------------------------------------------------
    def where(self) -> str | None:
        found = find_block(pp.SNAP.latest(0.2)) if pp.SNAP else None
        return stand_of(found)

    def home(self) -> None:
        with self.lock:
            self._publish(phase="homing")
            self.arm.move(shoulder=pp.SAFE_SHOULDER, gripper=pp.RELEASE, wrist=0.0)
            self.arm.move(base=0.0, timeout_s=4.0)
            self._read_joints()
            self._publish(phase="idle", block=self.where())

    def move_to(self, goal: str, seconds: float = 30.0) -> dict:
        """Move the block to `goal` with the policy; camera-centered release; stop when placed."""
        with self.lock:
            self.stop_requested = False
            source = self.where()
            if source is None:
                self._log("I can't see the block on any stand")
                return {"ok": False, "reason": "block not visible"}
            if source == goal:
                self._log(f"the block is already on the {LABEL[goal]} stand")
                return {"ok": True, "already": True}
            self._log(f"block is on the {LABEL[source]} stand, moving it to the {LABEL[goal]} stand")
            self._publish(phase="reaching", block=source)
            # The policy learned that each move starts above the block.
            self.arm.move(shoulder=pp.SAFE_SHOULDER, gripper=pp.RELEASE, wrist=0.0)
            self.arm.move(base=pp.STANDS[source], timeout_s=4.0)
            task = f"Put the block on the {goal} stand."
            self.policy.reset()

            def predict(obs: dict) -> np.ndarray:
                with torch.no_grad():
                    chunk = self.policy.predict_action_chunk(self.pre(obs))
                return self.post(chunk[0]).cpu().numpy()

            # Overlapping only helps if one prediction takes under half a chunk (50 actions =
            # 2.5 s at 20 fps). SmolVLA on an M1 takes ~1.9 s, so default to synchronous there;
            # a faster machine or remote GPU can turn it on (async_inference=True).
            use_async = self.async_inference
            if use_async is None:
                use_async = self.inference_s is not None and self.inference_s < 0.5 * self.policy.config.n_action_steps / self.fps
            chunker = AsyncChunker(predict, fps=self.fps) if use_async else None
            t0 = time.monotonic()
            next_t = t0
            held_since = None
            placed = False
            while time.monotonic() - t0 < seconds and not self.stop_requested:
                joints = self._read_joints()

                def make_obs(joints: dict = joints) -> dict:
                    frame = pp.SNAP.frame
                    image = cv2.cvtColor(cv2.resize(frame, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
                    return {
                        "observation.images.front": torch.from_numpy(image).permute(2, 0, 1).float() / 255.0,
                        "observation.state": torch.tensor([joints[k] for k in KEYS], dtype=torch.float32),
                        "task": task,
                    }

                if chunker is not None:
                    action = chunker.step(make_obs)
                else:
                    with torch.no_grad():
                        action = self.post(self.policy.select_action(self.pre(make_obs()))).squeeze().cpu().numpy()
                target = {k: float(np.clip(v, *SAFE[k])) for k, v in zip(KEYS, action)}
                stalled = 4.0 <= joints["gripper.pos"] <= pp.HOLDING_MAX
                held_since = (held_since or time.monotonic()) if stalled else None
                holding = held_since is not None and time.monotonic() - held_since > 0.5
                if holding != self.state.holding:
                    self._publish(holding=holding, block="held" if holding else self.state.block,
                                  phase="holding" if holding else self.state.phase)
                    if holding:
                        self._log("got it")
                releasing = target["gripper.pos"] < 0 and joints["shoulder_tilt.pos"] > -60
                if holding and releasing:
                    self._publish(phase="placing")
                    self._log(f"lining it up over the {LABEL[goal]} stand")
                    self.arm.target = {**target, "gripper.pos": pp.CLOSE}
                    self.arm.ease("shoulder", pp.HOVER_SHOULDER)
                    pp.align_over(self.arm, goal)
                    self.arm.ease("shoulder", pp.PLACE_SHOULDER)
                    self.arm.move(gripper=pp.RELEASE)
                    self.arm.move(shoulder=pp.SAFE_SHOULDER)
                    placed = True
                    break
                self.robot.send_action(target)
                self.arm.target = target
                next_t += self.period
                time.sleep(max(0.0, next_t - time.monotonic()))
            if chunker is not None:
                chunker.close()
                st = chunker.stats
                self._log(f"(inference {np.mean(st['inference_s']):.1f}s per chunk, {st['chunks']} chunks, "
                          f"{st['held_steps']} steps waiting)")
            self._read_joints()
            now = self.where()
            self._publish(holding=False, block=now, phase="idle")
            ok = placed and now == goal
            elapsed = time.monotonic() - t0
            if ok:
                self._log(f"done: the block is on the {LABEL[goal]} stand ({elapsed:.0f}s)")
            elif self.stop_requested:
                self._log("stopped")
            else:
                self._log(f"that didn't work: the block is {'on the ' + LABEL[now] + ' stand' if now else 'not on a stand'}")
            return {"ok": ok, "seconds": round(elapsed, 1), "block": now}
