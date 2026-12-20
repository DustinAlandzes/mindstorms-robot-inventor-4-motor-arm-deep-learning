"""CLI: ``python -m webcam_agent --arm dry-run`` (default) or ``--arm fifo`` for the real arm."""
from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

from .agent import run_goal
from .arm import ArmBackend, DryRunArm, FifoArmBackend
from .brain import Brain, CrewBrain, KiroCliBrain
from .voice import Listener, TranscribeListener, TypedListener


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="webcam_agent", description=__doc__)
    p.add_argument("--arm", choices=("dry-run", "fifo"), default="dry-run",
                   help="fifo drives the real arm via scripts/arm_daemon.py; dry-run only logs")
    p.add_argument("--input", choices=("text", "voice"), default="text")
    p.add_argument("--brain", choices=("cli", "crew"), default="cli",
                   help="cli: kiro-cli headless (login or KIRO_API_KEY); crew: Kiro Crew gateway")
    p.add_argument("--agent", default="kirocrew", help="Kiro Crew agent (--brain crew only)")
    p.add_argument("--camera", type=int, default=0, help="webcam index (dry-run only; the daemon owns it otherwise)")
    p.add_argument("--max-steps", type=int, default=10)
    p.add_argument("--region", default="us-east-1", help="AWS Transcribe region")
    p.add_argument("--goal", help="run one goal and exit")
    return p


async def amain(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    arm: ArmBackend = FifoArmBackend() if args.arm == "fifo" else DryRunArm(camera_index=args.camera)
    listener: Listener = TranscribeListener(region=args.region) if args.input == "voice" else TypedListener()
    if args.brain == "crew":
        from kirocrew_client import KiroCrewClient

        async with KiroCrewClient(app_name="webcam-agent") as client:
            if not await client.ping():
                print("Kiro Crew gateway is not reachable (is it running on localhost:5476?)")
                return 1
            return await _loop(args, arm, listener, CrewBrain(client, agent=args.agent))
    return await _loop(args, arm, listener, KiroCliBrain())


async def _loop(args: argparse.Namespace, arm: ArmBackend, listener: Listener, brain: Brain) -> int:
    frame_dir = Path("/tmp/webcam_agent")
    frame_dir.mkdir(exist_ok=True)
    while True:
        goal = args.goal or await listener.listen()
        if goal is None:
            return 0
        if goal:
            summary = await run_goal(goal, arm, brain, max_steps=args.max_steps, frame_dir=frame_dir)
            print(f"finished={summary.finished} steps={summary.steps}")
        if args.goal:
            return 0


def main() -> None:
    raise SystemExit(asyncio.run(amain()))


if __name__ == "__main__":
    main()
