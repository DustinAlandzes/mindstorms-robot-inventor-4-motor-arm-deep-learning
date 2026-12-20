"""Basic arm motions over BLE: reset to the default pose, jog joints, move to angles.

Uses gyro/hub_receiver.py on the hub (the same program rollout uses), so run it
with nothing else holding the hub connection.

    python scripts/arm_control.py home
    python scripts/arm_control.py move --base 90 --shoulder -40
    python scripts/arm_control.py up 30       # shoulder up by 30 deg
    python scripts/arm_control.py down 30
    python scripts/arm_control.py rotate -45  # base by -45 deg (relative)
    python scripts/arm_control.py open | close
    python scripts/arm_control.py status
"""
from __future__ import annotations

import argparse
import math
import time
from typing import Any, Mapping

KEYS = ("base_pan.pos", "shoulder_tilt.pos", "wrist_roll.pos", "gripper.pos")
DEFAULT_POSE = {"base_pan.pos": 0.0, "shoulder_tilt.pos": -95.0, "wrist_roll.pos": 0.0, "gripper.pos": -50.0}
# Same limits as gyro/hub_receiver.py (the hub clamps too).
LIMITS = {
    "base_pan.pos": (-270.0, 270.0),
    "shoulder_tilt.pos": (-150.0, 60.0),
    "wrist_roll.pos": (-180.0, 180.0),
    "gripper.pos": (-170.0, 21.0),
}
# Measured on the claw: positive closes (hard stop at +21), negative opens.
GRIPPER_OPEN = -150.0
GRIPPER_CLOSED = 20.0
TOLERANCE_DEG = 6.0


def clamp_pose(pose: Mapping[str, float]) -> dict[str, float]:
    out = {}
    for key in KEYS:
        value = float(pose[key])
        if math.isnan(value):
            raise ValueError(f"{key} is NaN")
        lo, hi = LIMITS[key]
        out[key] = max(lo, min(hi, value))
    return out


def current_pose(robot: Any) -> dict[str, float]:
    obs = robot.get_observation()
    return {key: float(obs[key]) for key in KEYS}


def move_to(robot: Any, target: Mapping[str, float], timeout_s: float = 8.0, poll_s: float = 0.05,
            tolerance: float = TOLERANCE_DEG) -> tuple[bool, dict[str, float]]:
    """Send a clamped target and wait until every joint is within tolerance. Returns (reached, last_pose)."""
    target = clamp_pose(target)
    deadline = time.monotonic() + timeout_s
    pose = current_pose(robot)
    while True:
        robot.send_action(target)  # resend so a dropped BLE write cannot strand the arm
        time.sleep(poll_s)
        pose = current_pose(robot)
        if all(abs(pose[k] - target[k]) <= tolerance for k in KEYS):
            return True, pose
        if time.monotonic() >= deadline:
            return False, pose


def go_home(robot: Any, **kwargs: Any) -> tuple[bool, dict[str, float]]:
    return move_to(robot, DEFAULT_POSE, **kwargs)


def move_relative(robot: Any, deltas: Mapping[str, float], **kwargs: Any) -> tuple[bool, dict[str, float]]:
    pose = current_pose(robot)
    return move_to(robot, {k: pose[k] + deltas.get(k, 0.0) for k in KEYS}, **kwargs)


def move_absolute(robot: Any, joints: Mapping[str, float], **kwargs: Any) -> tuple[bool, dict[str, float]]:
    """Move only the given joints (others hold their current angle)."""
    pose = current_pose(robot)
    pose.update(joints)
    return move_to(robot, pose, **kwargs)


def _make_robot(args: argparse.Namespace) -> Any:
    from lerobot_robot_4_motor_lego_arm import FourMotorLegoArm, FourMotorLegoArmConfig

    config = FourMotorLegoArmConfig(
        transport="pybricks_ble",
        hub_name=args.hub_name,
        program_path="gyro/hub_receiver.py",
        command_mode="packet_write",
        wait_for_first_packet_s=args.wait_for_first_packet_s,
    )
    robot = FourMotorLegoArm(config)
    robot.connect()
    return robot


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hub-name", default="Pybricks Hub")
    parser.add_argument("--wait-for-first-packet-s", type=float, default=30.0)
    parser.add_argument("--timeout-s", type=float, default=8.0)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("home")
    sub.add_parser("status")
    sub.add_parser("open")
    sub.add_parser("close")
    move = sub.add_parser("move")
    for name in ("base", "shoulder", "wrist", "gripper"):
        move.add_argument(f"--{name}", type=float)
    for name in ("up", "down", "rotate"):
        p = sub.add_parser(name)
        p.add_argument("degrees", type=float)
    args = parser.parse_args(argv)

    robot = _make_robot(args)
    try:
        kw = {"timeout_s": args.timeout_s}
        if args.command == "status":
            print(current_pose(robot))
            return 0
        if args.command == "home":
            reached, pose = go_home(robot, **kw)
        elif args.command == "open":
            reached, pose = move_absolute(robot, {"gripper.pos": GRIPPER_OPEN}, **kw)
        elif args.command == "close":
            reached, pose = move_absolute(robot, {"gripper.pos": GRIPPER_CLOSED}, **kw)
        elif args.command == "move":
            names = {"base": "base_pan.pos", "shoulder": "shoulder_tilt.pos",
                     "wrist": "wrist_roll.pos", "gripper": "gripper.pos"}
            joints = {names[n]: getattr(args, n) for n in names if getattr(args, n) is not None}
            if not joints:
                parser.error("move needs at least one of --base --shoulder --wrist --gripper")
            reached, pose = move_absolute(robot, joints, **kw)
        elif args.command == "up":
            reached, pose = move_relative(robot, {"shoulder_tilt.pos": args.degrees}, **kw)
        elif args.command == "down":
            reached, pose = move_relative(robot, {"shoulder_tilt.pos": -args.degrees}, **kw)
        else:  # rotate
            reached, pose = move_relative(robot, {"base_pan.pos": args.degrees}, **kw)
        print("reached" if reached else "timeout", pose)
        return 0 if reached else 1
    finally:
        robot.disconnect()


if __name__ == "__main__":
    raise SystemExit(main())
