"""Manual control (`lego-arm daemon`): hold the hub connection and camera open and take
commands from a FIFO, so the arm stays where it is between commands.

    lego-arm daemon &
    echo "move base=30 shoulder=-20" > /tmp/arm_cmd     # absolute; other joints unchanged
    echo "rel base=-10" > /tmp/arm_cmd                  # relative
    echo "home" > /tmp/arm_cmd
    echo "snap /tmp/x.jpg" > /tmp/arm_cmd
    echo "quit" > /tmp/arm_cmd

After each command the result is written to /tmp/arm_state.json (with a sequence number).
ARM_TIMEOUT_S sets how long a move may take (default 4).
"""
import json
import os
from pathlib import Path

import cv2

from .arm import JOINT, Arm
from .camera import Camera
from .bluetooth import DEFAULT_POSE, Hub

CMD_FIFO = "/tmp/arm_cmd"
STATE_FILE = "/tmp/arm_state.json"
TOLERANCE = 6.0


def run() -> None:
    if os.path.exists(CMD_FIFO):
        os.remove(CMD_FIFO)
    os.mkfifo(CMD_FIFO)
    camera, hub = Camera(), Hub()
    seq = 0
    try:
        hub.connect()
        arm = Arm(hub, camera)

        def report(**extra) -> None:
            state = {"seq": seq, "target": arm.target, "pose": arm.pose(), **extra}
            Path(STATE_FILE).write_text(json.dumps(state))
            print(json.dumps(state), flush=True)

        def go(targets: dict[str, float]) -> bool:
            names = {v: k for k, v in JOINT.items()}
            pose = arm.move(timeout_s=float(os.environ.get("ARM_TIMEOUT_S", "4")), **{names[k]: v for k, v in targets.items()})
            return all(abs(pose[k] - arm.target[k]) <= TOLERANCE for k in targets)

        go(DEFAULT_POSE)
        report(cmd="startup")
        while True:
            with open(CMD_FIFO) as fifo:
                lines = [line.strip() for line in fifo if line.strip()]
            for line in lines:
                seq += 1
                cmd, *args = line.split()
                try:
                    if cmd == "quit":
                        report(cmd=line)
                        return
                    if cmd == "snap":
                        report(cmd=line, saved=bool(cv2.imwrite(args[0], camera.latest(0.3))))
                        continue
                    values = {JOINT[name]: float(v) for name, v in (a.split("=") for a in args)}
                    if cmd == "home":
                        targets = dict(DEFAULT_POSE)
                    elif cmd == "move":
                        targets = values
                    elif cmd == "rel":
                        targets = {k: arm.target[k] + v for k, v in values.items()}
                    else:
                        report(cmd=line, error="unknown command")
                        continue
                    report(cmd=line, reached=go(targets))
                except Exception as error:  # keep the daemon alive on a bad command
                    report(cmd=line, error=f"{type(error).__name__}: {error}")
    finally:
        hub.close()
        camera.close()
        os.remove(CMD_FIFO)
