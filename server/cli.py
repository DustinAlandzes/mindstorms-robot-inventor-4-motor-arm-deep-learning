"""`lego-arm` command line. Run `lego-arm <command> --help` for details.

    lego-arm chat [--demo] [--show-camera]     chat app (an ASCII arm follows the real one)
    lego-arm move middle                       one move with the trained policy
    lego-arm pick-place front left             one scripted move (no policy)
    lego-arm record --start front --episodes 60 --root outputs/ds --repo-id you/ds
    lego-arm daemon                            manual step-by-step control
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
import time


def _hide_library_noise() -> None:
    """No progress bars or library warnings in the terminal. tqdm reads TQDM_DISABLE when it is
    first imported, so this runs before anything imports lerobot or pybricksdev."""
    os.environ.setdefault("TQDM_DISABLE", "1")  # model loading and the hub program upload
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")  # "`torch_dtype` is deprecated"
    logging.getLogger("lerobot").setLevel(logging.ERROR)  # "Device 'cuda' is not available"


def _session(args):
    from .policy import Session

    session = Session(args.policy, video=args.record, show_camera=args.show_camera,
                      on_log=lambda m: print(f"  {m}", flush=True))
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
        if args.show_camera:
            print("--show-camera needs the real arm; ignoring it in demo mode")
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
    from .arm import connect_arm

    if args.cycle:
        order = args.cycle * args.rounds + [args.cycle[0]]
        moves = list(zip(order, order[1:], strict=False))
    elif len(args.stands) == 2:
        moves = [tuple(args.stands)]
    else:
        sys.exit("give SRC DST or --cycle")
    with connect_arm(args.video) as arm:
        arm.raise_clear()
        t0, done = time.monotonic(), 0
        for src, dst in moves:
            if not arm.transfer(src, dst):
                break
            done += 1
        print(f"{done}/{len(moves)} transfers in {time.monotonic() - t0:.1f}s")


def record(args) -> None:
    from .record import run

    run(args.start, args.episodes, args.root, args.repo_id, batch=args.batch, seed=args.seed)


def daemon(args) -> None:
    from .daemon import run

    run()


def main() -> None:
    _hide_library_noise()
    from .arm import STANDS
    from .policy import DEFAULT_POLICY

    parser = argparse.ArgumentParser(prog="lego-arm", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    def with_policy(p):
        p.add_argument("--policy", default=DEFAULT_POLICY, help="policy checkpoint directory")
        p.add_argument("--record", help="also save the webcam video of the run to this .mp4")
        p.add_argument("--show-camera", action="store_true", help="also show the webcam live in a window")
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
    p.add_argument("--video", help="record the camera to this .mp4")
    p.set_defaults(func=pick_place)

    p = sub.add_parser("record", help="record LeRobot episodes with the scripted controller")
    p.add_argument("--start", choices=sorted(STANDS), required=True, help="stand the block is on now")
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--root", required=True, help="dataset directory (resumed if it exists)")
    p.add_argument("--repo-id", required=True, help="dataset name, e.g. you/lego_pick_place")
    p.add_argument("--batch", type=int, default=20, help="finalize the dataset every N episodes")
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=record)

    p = sub.add_parser("daemon", help="manual control through /tmp/arm_cmd")
    p.set_defaults(func=daemon)

    args = parser.parse_args()
    args.func(args)
