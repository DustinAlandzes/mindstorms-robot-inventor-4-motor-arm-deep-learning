"""Run a trained ACT policy on the arm, using the same camera path as record_scripted.py.

    .venv/bin/python scripts/run_policy.py outputs/act_pick_place_hf/checkpoints/010000 --seconds 12
    .venv/bin/python scripts/run_policy.py outputs/smolvla/008000 --task "Put the block on the left stand."

Safety: actions are clamped to the recorded range (the shoulder can't go below the
stand tops), the run stops after --seconds, and Ctrl+C or the hub Bluetooth button stops it.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import pick_place as pp  # noqa: E402
from arm_control import KEYS  # noqa: E402
from record_scripted import IMG_H, IMG_W, TASK  # noqa: E402

# Slightly wider than anything in the dataset; shoulder max -40 keeps the jaws above the stands.
SAFE = {
    "base_pan.pos": (-135.0, 105.0),
    "shoulder_tilt.pos": (-100.0, -40.0),
    "wrist_roll.pos": (-5.0, 5.0),
    "gripper.pos": (-160.0, 21.0),
}


ALIASES = {"middle": "front", "center": "front", "centre": "front"}


def normalize_task(task: str) -> tuple[str, str | None]:
    """Map the instruction to the training wording ("Put the block on the X stand.") and find X."""
    words = task.lower().replace(".", " ").split()
    for word in words:
        stand = ALIASES.get(word, word)
        if stand in pp.STANDS:
            return f"Put the block on the {stand} stand.", stand
    return task, None


def connect_with_retry(robot) -> None:
    # macOS CoreBluetooth sometimes drops the first connection during service discovery.
    try:
        robot.connect()
    except Exception as error:  # noqa: BLE001
        print(f"connect failed ({type(error).__name__}: {error}); retrying once")
        time.sleep(2)
        robot.connect()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("policy_path")
    parser.add_argument("--seconds", type=float, default=12.0)
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--video", default="outputs/videos/policy_run.mp4")
    parser.add_argument("--task", default=TASK, help="instruction text (SmolVLA); ACT ignores it")
    parser.add_argument("--assist", action="store_true",
                        help="when the policy is about to release, center the block over the named stand with the camera, place it, and stop")
    parser.add_argument("--start-over-block", action="store_true",
                        help="before starting, rotate above the stand the camera sees the block on (matches how episodes were recorded)")
    args = parser.parse_args()
    args.task, goal = normalize_task(args.task)
    if goal is None:
        print(f"warning: no stand named in {args.task!r}; --assist is disabled")

    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors
    from lerobot_robot_4_motor_lego_arm.config_four_motor_lego_arm import FourMotorLegoArmConfig
    from lerobot_robot_4_motor_lego_arm.four_motor_lego_arm import FourMotorLegoArm

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    cfg = PreTrainedConfig.from_pretrained(args.policy_path)
    policy = get_policy_class(cfg.type).from_pretrained(args.policy_path).to(device).eval()
    policy.config.device = device
    overrides = {"device_processor": {"device": device}}
    if cfg.type == "smolvla":
        # Trained with --rename_map front -> camera1.
        overrides["rename_observations_processor"] = {"rename_map": {"observation.images.front": "observation.images.camera1"}}
    pre, post = make_pre_post_processors(policy.config, pretrained_path=args.policy_path, preprocessor_overrides=overrides)
    print(f"policy {cfg.type} on {device}; task: {args.task!r}")

    Path(args.video).parent.mkdir(parents=True, exist_ok=True)
    pp.SNAP = pp.Camera(None, args.video)
    robot = FourMotorLegoArm(FourMotorLegoArmConfig(command_mode="packet_write", program_path="gyro/hub_receiver.py"))
    connect_with_retry(robot)
    log = []
    try:
        arm = pp.Arm(robot)
        arm.move(shoulder=pp.SAFE_SHOULDER, gripper=pp.RELEASE, wrist=0.0)
        if args.start_over_block:
            from block_vision import find_block

            found = find_block(pp.SNAP.latest(0.3))
            if found is not None:
                source = min(pp.STAND_X, key=lambda n: abs(pp.STAND_X[n] - found[0]))
                arm.move(base=pp.STANDS[source], timeout_s=4.0)
                print(f"start: block on {source} stand, base {pp.STANDS[source]:.0f}")
        policy.reset()
        held_since = None
        placed = False
        period = 1.0 / args.fps
        t0 = time.monotonic()
        next_t = t0
        while time.monotonic() - t0 < args.seconds:
            frame = pp.SNAP.frame
            image = cv2.cvtColor(cv2.resize(frame, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            state = arm.pose()
            obs = {
                "observation.images.front": torch.from_numpy(image).permute(2, 0, 1).float() / 255.0,
                "observation.state": torch.tensor([state[k] for k in KEYS], dtype=torch.float32),
                "task": args.task,
            }
            t_inf = time.monotonic()
            with torch.no_grad():
                action = post(policy.select_action(pre(obs))).squeeze().cpu().numpy()
            if time.monotonic() - t_inf > 0.2:
                print(f"  slow inference step: {time.monotonic() - t_inf:.2f}s at t={time.monotonic() - t0:.1f}")
            target = {k: float(np.clip(v, *SAFE[k])) for k, v in zip(KEYS, action)}
            # Holding = claw stalled on the block (about +5..+13) for 0.5 s. Open is strongly
            # negative and empty-closed is about +15; closing or opening passes this band quickly.
            stalled = 4.0 <= state["gripper.pos"] <= pp.HOLDING_MAX
            held_since = (held_since or time.monotonic()) if stalled else None
            holding = held_since is not None and time.monotonic() - held_since > 0.5
            releasing = target["gripper.pos"] < 0 and state["shoulder_tilt.pos"] > -60
            if args.assist and holding and releasing and goal is not None:
                print(f"  t={time.monotonic() - t0:.1f}: policy releasing at base {state['base_pan.pos']:.0f}; camera-assisted place on {goal}")
                arm.target = {**target, "gripper.pos": pp.CLOSE}
                arm.ease("shoulder", pp.HOVER_SHOULDER)
                pp.align_over(arm, goal)
                arm.ease("shoulder", pp.PLACE_SHOULDER)
                arm.move(gripper=pp.RELEASE)
                arm.move(shoulder=pp.SAFE_SHOULDER)
                placed = True
                break
            robot.send_action(target)
            arm.target = target
            log.append((round(time.monotonic() - t0, 2), [round(target[k]) for k in KEYS], [round(state[k]) for k in KEYS]))
            next_t += period
            time.sleep(max(0.0, next_t - time.monotonic()))
    except KeyboardInterrupt:
        print("stopped by user")
    finally:
        if args.assist:
            from block_vision import find_block

            found = find_block(pp.SNAP.latest(0.5))
            on_goal = (found is not None and goal is not None and abs(found[0] - pp.STAND_X[goal]) <= 60
                       and abs(found[1] - pp.STAND_Y[goal]) <= 40)
            print(f"result: placed={placed} block_at={found and tuple(round(v) for v in found)} on_{goal}={on_goal}")
        for row in log[::10]:
            print("t", row[0], "action", row[1], "state", row[2])
        robot.disconnect()
        pp.SNAP.close()


if __name__ == "__main__":
    main()
