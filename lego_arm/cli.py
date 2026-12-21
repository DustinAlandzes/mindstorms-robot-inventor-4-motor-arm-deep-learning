"""`lego-arm` command line. Run `lego-arm <command> --help` for details.

    lego-arm chat [--demo] [--record DIR]      chat app (an ASCII arm follows the real one)
    lego-arm move middle                       one move with the trained policy
    lego-arm pick-place front left             one scripted move (no policy)
    lego-arm record --start front --episodes 60 --root outputs/ds --repo-id you/ds
    lego-arm daemon                            manual step-by-step control
    lego-arm hub teleop|diagnostics|jog_test   run a program from hub/ on the LEGO hub
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

HUB_DIR = Path(__file__).resolve().parents[1] / "hub"


def _session(args):
    from .policy import Session

    session = Session(args.policy, video=args.record, on_log=lambda m: print(f"  {m}", flush=True))
    try:
        session.connect()
    except Exception as error:  # noqa: BLE001
        print(f"couldn't connect: {type(error).__name__}: {error}")
        session.close()
        sys.exit(1)
    return session


def chat(args) -> None:
    from .tui import RobotApp

    if args.demo:
        RobotApp(True).run()
        return
    # Load the model and connect before Textual takes over the terminal; doing it inside
    # the app (in a worker thread) hung during model loading.
    print("starting brick…", flush=True)
    session = _session(args)
    try:
        RobotApp(False, session).run()
    finally:
        print("disconnecting…", flush=True)
        session.close()


def move(args) -> None:
    from .arm import parse_stand

    goal = parse_stand(args.stand)
    if goal is None:
        sys.exit("name a stand: left, middle (front) or right")
    session = _session(args)
    result = {"ok": False}
    try:
        result = session.move_to(goal, seconds=args.seconds)
    except KeyboardInterrupt:
        session.stop_requested = True
    finally:
        session.close()
    sys.exit(0 if result.get("ok") else 1)


def pick_place(args) -> None:
    from .arm import Arm
    from .bluetooth import Hub
    from .camera import Camera

    if args.cycle:
        order = args.cycle * args.rounds + [args.cycle[0]]
        moves = list(zip(order, order[1:], strict=False))
    elif len(args.stands) == 2:
        moves = [tuple(args.stands)]
    else:
        sys.exit("give SRC DST or --cycle")
    camera, hub = Camera(video=args.video, snap_dir=args.snap_dir), Hub()
    try:
        hub.connect()
        arm = Arm(hub, camera)
        arm.raise_clear()
        t0, done = time.monotonic(), 0
        for src, dst in moves:
            if not arm.transfer(src, dst):
                break
            done += 1
        print(f"{done}/{len(moves)} transfers in {time.monotonic() - t0:.1f}s")
    finally:
        hub.close()
        camera.close()


def record(args) -> None:
    from .record import run

    run(args.start, args.episodes, args.root, args.repo_id, batch=args.batch, seed=args.seed,
        random_start=args.random_start, snap_dir=args.snap_dir)


def daemon(args) -> None:
    from .daemon import run

    run()


def hub(args) -> None:
    """Upload and run a hub program, retrying once (the first macOS BLE connection often drops)."""
    program = HUB_DIR / f"{args.program}.py"
    cmd = [sys.executable, "-m", "pybricksdev", "run", "ble", "--name", args.name, str(program)]
    if args.program == "teleop":
        cmd.insert(5, "--stay-connected")
    for attempt in (1, 2):
        code = subprocess.call(cmd)
        if code in (0, 130) or attempt == 2:
            sys.exit(code)
        print("first connection failed, retrying once…")


def main() -> None:
    from .arm import STANDS
    from .policy import DEFAULT_POLICY

    parser = argparse.ArgumentParser(prog="lego-arm", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    def with_policy(p):
        p.add_argument("--policy", default=DEFAULT_POLICY, help="policy checkpoint directory")
        p.add_argument("--record", help="also save the webcam video of the run to this .mp4")
        return p

    p = with_policy(sub.add_parser("chat", help="chat app"))
    p.add_argument("--demo", action="store_true", help="simulated arm, no hardware")
    p.set_defaults(func=chat)

    p = with_policy(sub.add_parser("move", help="one move with the policy"))
    p.add_argument("stand", help='"left", "middle", "right", or a sentence naming one')
    p.add_argument("--seconds", type=float, default=30.0, help="give up after this long")
    p.set_defaults(func=move)

    p = sub.add_parser("pick-place", help="scripted moves (no policy)")
    p.add_argument("stands", nargs="*", help="source and destination stand")
    p.add_argument("--cycle", nargs="+", choices=sorted(STANDS), help="visit stands in order, starting where the block is")
    p.add_argument("--rounds", type=int, default=1)
    p.add_argument("--snap-dir", help="save camera frames at grasp, lift and place")
    p.add_argument("--video", help="record the camera to this .mp4")
    p.set_defaults(func=pick_place)

    p = sub.add_parser("record", help="record LeRobot episodes with the scripted controller")
    p.add_argument("--start", choices=sorted(STANDS), required=True, help="stand the block is on now")
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--root", required=True, help="dataset directory (resumed if it exists)")
    p.add_argument("--repo-id", required=True, help="dataset name, e.g. you/lego_pick_place")
    p.add_argument("--batch", type=int, default=20, help="finalize the dataset every N episodes")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--random-start", action="store_true", help="rotate to a random base angle before each episode")
    p.add_argument("--snap-dir", help="save camera frames at each pick/place step")
    p.set_defaults(func=record)

    p = sub.add_parser("daemon", help="manual control through /tmp/arm_cmd")
    p.set_defaults(func=daemon)

    p = sub.add_parser("hub", help="run a program from hub/ on the LEGO hub")
    p.add_argument("program", choices=sorted(f.stem for f in HUB_DIR.glob("*.py") if f.stem != "receiver"))
    p.add_argument("--name", default="Pybricks Hub", help="hub Bluetooth name")
    p.set_defaults(func=hub)

    args = parser.parse_args()
    args.func(args)
