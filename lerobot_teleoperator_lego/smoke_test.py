from __future__ import annotations

import argparse
import time
from dataclasses import dataclass

from .protocol import JointPacket
from .shared_transport import acquire_lego_hub_transport


@dataclass
class SmokeTestConfig:
    hub_name: str
    program_path: str | None
    autostart_program: bool
    discover_timeout_s: float
    wait_for_first_packet_s: float


def _watch(args: argparse.Namespace) -> None:
    config = SmokeTestConfig(
        hub_name=args.hub_name,
        program_path=args.program_path,
        autostart_program=True,
        discover_timeout_s=args.discover_timeout_s,
        wait_for_first_packet_s=args.wait_for_first_packet_s,
    )
    transport = acquire_lego_hub_transport(config)
    try:
        print("Watching hub stream. Press Ctrl+C to stop.")
        last_pair = None
        while True:
            pair = {
                "action": transport.read_latest_action(),
                "observation": transport.read_latest_observation(),
            }
            if pair != last_pair:
                print(pair)
                last_pair = pair
            time.sleep(0.05)
    except KeyboardInterrupt:
        pass
    finally:
        transport.release()


def _send(args: argparse.Namespace) -> None:
    config = SmokeTestConfig(
        hub_name=args.hub_name,
        program_path=args.program_path,
        autostart_program=True,
        discover_timeout_s=args.discover_timeout_s,
        wait_for_first_packet_s=0.0,
    )
    transport = acquire_lego_hub_transport(config)
    action = JointPacket(
        base_pan=args.base_pan,
        shoulder_tilt=args.shoulder_tilt,
        wrist_roll=args.wrist_roll,
        gripper=args.gripper,
    ).to_action_dict()
    try:
        for index in range(args.repeat):
            response = transport.write_action(action)
            print(f"sent[{index}] {response}")
            time.sleep(args.interval_s)
            if args.expect_echo:
                print(f"echo[{index}] {transport.read_latest_observation()}")
    finally:
        transport.release()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Watch or poke the LEGO hub Pybricks packet stream.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    watch = subparsers.add_parser("watch", help="Run a Pybricks program and print decoded packets.")
    watch.add_argument("--hub-name", default="Pybricks Hub")
    watch.add_argument("--program-path", default="gyro/gyro.py")
    watch.add_argument("--discover-timeout-s", type=float, default=10.0)
    watch.add_argument("--wait-for-first-packet-s", type=float, default=30.0)
    watch.set_defaults(func=_watch)

    send = subparsers.add_parser("send", help="Run the receiver script and send manual joint targets.")
    send.add_argument("--hub-name", default="Pybricks Hub")
    send.add_argument("--program-path", default="gyro/hub_receiver.py")
    send.add_argument("--discover-timeout-s", type=float, default=10.0)
    send.add_argument("--base-pan", type=float, default=0.0)
    send.add_argument("--shoulder-tilt", type=float, default=0.0)
    send.add_argument("--wrist-roll", type=float, default=0.0)
    send.add_argument("--gripper", type=float, default=0.0)
    send.add_argument("--repeat", type=int, default=1)
    send.add_argument("--interval-s", type=float, default=0.5)
    send.add_argument("--expect-echo", action="store_true")
    send.set_defaults(func=_send)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)