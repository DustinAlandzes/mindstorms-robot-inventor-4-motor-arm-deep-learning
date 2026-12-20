"""Hold one hub connection and one camera stream; take commands from a FIFO.

Keeps the arm where it is between commands (no re-homing per command), so
waypoints can be explored step by step and checked against camera frames.

Start (from repo root):
    .venv/bin/python scripts/arm_daemon.py &
Send commands:
    echo "move base=30 shoulder=-20" > /tmp/arm_cmd     # absolute, unspecified joints unchanged
    echo "rel base=-10" > /tmp/arm_cmd                  # relative
    echo "home" > /tmp/arm_cmd
    echo "snap /tmp/x.jpg" > /tmp/arm_cmd
    echo "quit" > /tmp/arm_cmd
After each command the result is written to /tmp/arm_state.json (with a seq number).
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2  # noqa: E402

from arm_control import DEFAULT_POSE, KEYS, clamp_pose, current_pose, move_to  # noqa: E402

CMD_FIFO = "/tmp/arm_cmd"
STATE_FILE = "/tmp/arm_state.json"
SHORT = {"base": "base_pan.pos", "shoulder": "shoulder_tilt.pos", "wrist": "wrist_roll.pos", "gripper": "gripper.pos"}


class Camera:
    """Reads frames continuously so a snapshot is never a stale buffered frame."""

    def __init__(self, index: int = 0):
        self.cap = cv2.VideoCapture(index)
        self.frame = None
        self.lock = threading.Lock()
        self.running = True
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self) -> None:
        while self.running:
            ok, frame = self.cap.read()
            if ok:
                with self.lock:
                    self.frame = frame

    def snap(self, path: str) -> bool:
        time.sleep(0.3)  # let motion blur settle
        with self.lock:
            frame = None if self.frame is None else self.frame.copy()
        if frame is None:
            return False
        return cv2.imwrite(path, frame)

    def close(self) -> None:
        self.running = False
        time.sleep(0.1)
        self.cap.release()


def parse_joints(args: list[str]) -> dict[str, float]:
    out = {}
    for arg in args:
        name, value = arg.split("=")
        out[SHORT[name]] = float(value)
    return out


def main() -> None:
    from lerobot_robot_4_motor_lego_arm.config_four_motor_lego_arm import FourMotorLegoArmConfig
    from lerobot_robot_4_motor_lego_arm.four_motor_lego_arm import FourMotorLegoArm

    if os.path.exists(CMD_FIFO):
        os.remove(CMD_FIFO)
    os.mkfifo(CMD_FIFO)

    camera = Camera()
    robot = FourMotorLegoArm(FourMotorLegoArmConfig(command_mode="packet_write", program_path="gyro/hub_receiver.py"))
    robot.connect()
    target = dict(DEFAULT_POSE)
    seq = 0

    def report(**extra) -> None:
        state = {"seq": seq, "target": target, "pose": current_pose(robot), **extra}
        Path(STATE_FILE).write_text(json.dumps(state))
        print(json.dumps(state), flush=True)

    try:
        move_to(robot, target)
        report(cmd="startup")
        while True:
            with open(CMD_FIFO) as fifo:
                lines = [line.strip() for line in fifo if line.strip()]
            for line in lines:
                seq += 1
                parts = line.split()
                cmd, args = parts[0], parts[1:]
                try:
                    if cmd == "quit":
                        report(cmd=line)
                        return
                    if cmd == "home":
                        target = dict(DEFAULT_POSE)
                    elif cmd == "move":
                        target = clamp_pose({**target, **parse_joints(args)})
                    elif cmd == "rel":
                        deltas = parse_joints(args)
                        target = clamp_pose({k: target[k] + deltas.get(k, 0.0) for k in KEYS})
                    elif cmd == "snap":
                        report(cmd=line, saved=camera.snap(args[0]))
                        continue
                    else:
                        report(cmd=line, error="unknown command")
                        continue
                    reached, _ = move_to(robot, target, timeout_s=float(os.environ.get("ARM_TIMEOUT_S", "4")))
                    report(cmd=line, reached=reached)
                except Exception as error:  # keep the daemon alive on a bad command
                    report(cmd=line, error=f"{type(error).__name__}: {error}")
    finally:
        robot.disconnect()
        camera.close()
        if os.path.exists(CMD_FIFO):
            os.remove(CMD_FIFO)


if __name__ == "__main__":
    import argparse

    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    main()
