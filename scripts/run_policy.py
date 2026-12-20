"""Move the block with the trained policy, from the command line.

    .venv/bin/python scripts/run_policy.py "Put the block on the middle stand."
    .venv/bin/python scripts/run_policy.py left --policy outputs/smolvla_hf/checkpoints/008000

Same behavior as the chat app (robot_tui.py): the arm starts above the stand the camera
sees the block on, the policy does the pick and carry, and the camera centers the block
before release. Actions are clamped (see robot_session.SAFE). Ctrl+C stops.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from robot_session import DEFAULT_POLICY, RobotSession, parse_stand  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("instruction", help='destination, e.g. "left" or "Put the block on the middle stand."')
    parser.add_argument("--policy", default=DEFAULT_POLICY)
    parser.add_argument("--seconds", type=float, default=30.0, help="give up after this long")
    parser.add_argument("--record", help="directory for webcam.mp4, frame times and an event log")
    args = parser.parse_args()
    goal = parse_stand(args.instruction)
    if goal is None:
        parser.error("name a stand: left, middle (front) or right")

    session = RobotSession(args.policy, video_dir=args.record, on_log=lambda m: print(m, flush=True))
    try:
        session.connect()
        result = session.move_to(goal, seconds=args.seconds)
    except KeyboardInterrupt:
        session.stop_requested = True
        result = {"ok": False, "reason": "stopped"}
    finally:
        session.close()
    sys.exit(0 if result.get("ok") else 1)


if __name__ == "__main__":
    main()
