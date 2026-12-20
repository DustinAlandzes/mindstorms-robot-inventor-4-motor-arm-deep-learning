"""Chat with the LEGO arm in the terminal.

    .venv/bin/python scripts/robot_tui.py            # real robot (SmolVLA + camera assist)
    .venv/bin/python scripts/robot_tui.py --demo     # no hardware, simulated arm
    .venv/bin/python scripts/robot_tui.py --record outputs/sessions/demo1   # also save webcam + timestamps

Say things like "put it on the left", "middle please", "where is it?", "do a lap",
"home", "stop", "help". Ctrl+C quits.
"""
from __future__ import annotations

import argparse
import math
import random
import re
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from rich.text import Text  # noqa: E402
from textual import work  # noqa: E402
from textual.app import App, ComposeResult  # noqa: E402
from textual.containers import Horizontal, Vertical  # noqa: E402
from textual.widgets import Input, RichLog, Static  # noqa: E402

NAME = "brick"
STAND_WORDS = {"left": "left", "right": "right", "front": "front", "middle": "front", "center": "front", "centre": "front"}
STAND_LABEL = {"left": "left", "front": "middle", "right": "right"}
# Joint angles of the stands (match scripts/pick_place.py STANDS).
STAND_BASE = {"left": -118.0, "front": -14.0, "right": 90.0}

# ---------------------------------------------------------------- ascii scene
W, H = 48, 15
PIVOT = (24, 3)
STAND_COL = {"left": 8, "front": 24, "right": 40}
STAND_TOP = 10  # row of the stand platform


def base_to_col(base: float) -> float:
    pts = [(-118.0, STAND_COL["left"]), (-14.0, STAND_COL["front"]), (90.0, STAND_COL["right"])]
    if base <= pts[0][0]:
        return pts[0][1] + (base - pts[0][0]) * 0.15
    for (a0, c0), (a1, c1) in zip(pts, pts[1:]):
        if base <= a1:
            return c0 + (c1 - c0) * (base - a0) / (a1 - a0)
    return pts[-1][1] + (base - pts[-1][0]) * 0.15


def shoulder_to_row(shoulder: float) -> float:
    # -150 = fully raised, about -45 = jaws at block height on a stand.
    frac = (shoulder + 150.0) / 105.0
    return 4.0 + max(0.0, min(1.15, frac)) * (STAND_TOP - 2 - 4.0)


def render_scene(joints: dict, block: str | None, holding: bool, phase: str) -> Text:
    grid = [[(" ", "")] * W for _ in range(H)]

    def put(x: int, y: int, ch: str, style: str = "") -> None:
        if 0 <= x < W and 0 <= y < H:
            grid[y][x] = (ch, style)

    def puts(x: int, y: int, s: str, style: str = "") -> None:
        for i, ch in enumerate(s):
            put(x + i, y, ch, style)

    # floor and stands
    puts(0, H - 2, "▀" * W, "grey35")
    for name, col in STAND_COL.items():
        puts(col - 3, STAND_TOP, "▄▄▄▄▄▄▄", "bold dark_cyan")
        for y in range(STAND_TOP + 1, H - 2):
            puts(col - 1, y, "███", "grey23")
        puts(col - len(STAND_LABEL[name]) // 2, H - 1, STAND_LABEL[name], "grey50")
        if block == name and not holding:
            puts(col - 2, STAND_TOP - 2, "▄▄▄▄▄", "bold yellow")
            puts(col - 2, STAND_TOP - 1, "█▒▒▒█", "bold cyan")

    # turret
    puts(PIVOT[0] - 3, 0, "╭─────╮", "grey70")
    puts(PIVOT[0] - 3, 1, "│ ◕‿◕ │", "bold white")
    puts(PIVOT[0] - 3, 2, "╰──┬──╯", "grey70")

    # arm: line from the pivot to the claw
    tip_x = base_to_col(joints.get("base_pan.pos", 0.0))
    tip_y = shoulder_to_row(joints.get("shoulder_tilt.pos", -95.0))
    x0, y0 = PIVOT[0], PIVOT[1]
    steps = int(max(abs(tip_x - x0), abs(tip_y - y0)) * 2) + 1
    dx, dy = (tip_x - x0) / steps, (tip_y - y0) / steps
    slope = (tip_y - y0) / (abs(tip_x - x0) + 1e-6)
    ch = "│" if slope > 2.5 else ("╲" if tip_x > x0 else "╱") if slope > 0.35 else "─"
    for i in range(1, steps):
        put(round(x0 + dx * i), round(y0 + dy * i), ch, "bold white")

    # claw
    cx, cy = round(tip_x), round(tip_y)
    gripper = joints.get("gripper.pos", -120.0)
    if holding:
        puts(cx - 2, cy, "╞███╡", "bold white")
        puts(cx - 1, cy, "███", "bold yellow")
        puts(cx - 1, cy + 1, "▒▒▒", "bold cyan")
    elif gripper < -40:
        puts(cx - 2, cy, "╱   ╲", "bold white")
    else:
        puts(cx - 1, cy, "╲_╱", "bold white")

    out = Text()
    for row in grid:
        for ch, style in row:
            out.append(ch, style=style or None)
        out.append("\n")
    claw = "holding" if holding else ("open" if gripper < -40 else "closed")
    out.append(f"base {joints.get('base_pan.pos', 0):4.0f}°  shoulder {joints.get('shoulder_tilt.pos', 0):4.0f}°  claw {claw}\n", style="grey62")
    seen = {None: "not seen", "held": "in the claw"}.get(block, f"on {STAND_LABEL.get(block, block)}")
    out.append(f"{phase}", style="bold magenta" if phase not in ("idle", "offline") else "grey62")
    out.append(f" · block {seen}", style="grey62")
    return out


# ---------------------------------------------------------------- demo session
class DemoSession:
    """Simulated arm with the same interface as RobotSession, for trying the UI without hardware."""

    def __init__(self, on_state, on_log, **_):
        from robot_session import ArmState

        self.on_state, self.on_log = on_state, on_log
        self.state = ArmState(joints={"base_pan.pos": 0.0, "shoulder_tilt.pos": -95.0, "wrist_roll.pos": 0.0, "gripper.pos": -120.0})
        self.state.block = "front"
        self.stop_requested = False
        self.lock = threading.Lock()

    def _animate(self, seconds: float, **targets) -> None:
        start = dict(self.state.joints)
        keys = {"base": "base_pan.pos", "shoulder": "shoulder_tilt.pos", "gripper": "gripper.pos"}
        t0 = time.monotonic()
        while (t := (time.monotonic() - t0) / seconds) < 1 and not self.stop_requested:
            ease = 0.5 - 0.5 * math.cos(math.pi * t)
            for k, v in targets.items():
                self.state.joints[keys[k]] = start[keys[k]] + (v - start[keys[k]]) * ease
            self.on_state(self.state)
            time.sleep(0.04)
        for k, v in targets.items():
            self.state.joints[keys[k]] = v
        self.on_state(self.state)

    def connect(self) -> None:
        self.state.phase = "warming up"
        self.on_state(self.state)
        self.on_log("demo mode: no hardware, the arm is simulated")
        time.sleep(0.8)
        self.state.phase = "idle"
        self.on_state(self.state)
        self.on_log("ready")

    def where(self):
        return self.state.block

    def home(self) -> None:
        self.state.phase = "homing"
        self._animate(1.0, shoulder=-95, base=0)
        self.state.phase = "idle"
        self.on_state(self.state)

    def move_to(self, goal: str, seconds: float = 30.0) -> dict:
        with self.lock:
            self.stop_requested = False
            src = self.state.block
            if src == goal:
                self.on_log(f"the block is already on the {STAND_LABEL[goal]} stand")
                return {"ok": True, "already": True}
            self.on_log(f"block is on the {STAND_LABEL[src]} stand, moving it to the {STAND_LABEL[goal]} stand")
            t0 = time.monotonic()
            self.state.phase = "reaching"
            self._animate(1.0, shoulder=-95, gripper=-150)
            self._animate(1.2, base=STAND_BASE[src] + random.uniform(-3, 3))
            self._animate(1.0, shoulder=-50)
            self._animate(0.6, gripper=10)
            self.state.holding, self.state.block, self.state.phase = True, "held", "holding"
            self.on_log("got it")
            self._animate(0.8, shoulder=-90)
            self._animate(1.8, base=STAND_BASE[goal])
            self.state.phase = "placing"
            self.on_log(f"lining it up over the {STAND_LABEL[goal]} stand")
            self._animate(1.0, shoulder=-47)
            self._animate(0.5, gripper=-120)
            self.state.holding, self.state.block = False, goal
            self._animate(0.8, shoulder=-95)
            self.state.phase = "idle"
            self.on_state(self.state)
            self.on_log(f"done: the block is on the {STAND_LABEL[goal]} stand ({time.monotonic() - t0:.0f}s)")
            return {"ok": True, "block": goal}

    def close(self) -> None:
        pass


# ---------------------------------------------------------------- app
HELP = (
    "I move the block between three stands: [b]left[/b], [b]middle[/b] and [b]right[/b].\n"
    "Try: \"put it on the left\", \"middle please\", \"where is it?\", \"do a lap\", \"home\", \"stop\"."
)
CHEERS = ["on it!", "okay!", "beep boop, here we go", "sure thing", "let's do it"]


class RobotApp(App):
    CSS = """
    Screen { background: #15151c; }
    #title { height: 1; color: #7fd1d1; text-style: bold; padding: 0 1; }
    #scene { width: 54; border: round #3a3f4b; padding: 0 1; height: 19; }
    #chat { border: round #3a3f4b; padding: 0 1; height: 19; }
    #prompt { border: round #7fd1d1; margin: 0 0; }
    """
    BINDINGS = [("ctrl+c", "quit", "quit"), ("escape", "stop", "stop the arm")]

    def __init__(self, demo: bool, session=None):
        super().__init__()
        self.demo = demo
        self.session = session  # real RobotSession, already connected (see main)
        self.ready = session is not None
        self.busy = False
        self._state = None
        self._dirty = True

    def compose(self) -> ComposeResult:
        yield Static(f"🧱 {NAME} · lego arm · smolvla{' · demo' if self.demo else ''}", id="title")
        with Horizontal():
            yield Static(id="scene")
            yield RichLog(id="chat", wrap=True, markup=True, min_width=20)
        yield Input(placeholder="tell brick where to put the block…", id="prompt")

    def on_mount(self) -> None:
        self.chat = self.query_one("#chat", RichLog)
        self.scene = self.query_one("#scene", Static)
        self.say(f"hi! I'm {NAME}. {HELP}")
        self.set_interval(1 / 15, self.refresh_scene)
        self.query_one("#prompt", Input).focus()
        self.start_session()

    # chat helpers (callable from worker threads via call_from_thread)
    def say(self, message: str) -> None:
        self.chat.write(Text.from_markup(f"[bold #7fd1d1]{NAME} ›[/] {message}"))

    def log_from_thread(self, message: str) -> None:
        self.call_from_thread(self.say, message)

    def state_from_thread(self, state) -> None:
        self._state = state
        self._dirty = True

    def refresh_scene(self) -> None:
        if self._state is None or not self._dirty:
            return
        s = self._state
        self.scene.update(render_scene(dict(s.joints), s.block, s.holding, s.phase))
        self._dirty = False

    def start_session(self) -> None:
        if self.session is not None:  # real robot: connected before the UI started
            self.session.on_state = self.state_from_thread
            self.session.on_log = self.log_from_thread
            self.state_from_thread(self.session.state)
            self.say("connected to the arm. ready!")
            return
        self.start_demo()

    @work(thread=True, exclusive=True, group="robot")
    def start_demo(self) -> None:
        self.session = DemoSession(on_state=self.state_from_thread, on_log=self.log_from_thread)
        self.session.connect()
        self.ready = True

    def on_input_submitted(self, event: Input.Submitted) -> None:
        text = event.value.strip()
        event.input.value = ""
        if not text:
            return
        self.chat.write(Text.from_markup(f"[bold white]you ›[/] {text}"))
        self.handle(text.lower())

    def handle(self, text: str) -> None:
        words = re.findall(r"[a-z]+", text)
        if any(w in ("quit", "exit", "bye") for w in words):
            self.say("bye! 👋")
            self.set_timer(0.5, self.exit)
            return
        if any(w in ("help", "hi", "hello", "hey") for w in words) or text == "?":
            self.say(HELP)
            return
        if "stop" in words:
            self.action_stop()
            return
        if not self.ready:
            self.say("still warming up, one sec…")
            return
        if self.busy:
            self.say("I'm busy moving the block, say [b]stop[/b] to interrupt")
            return
        if "where" in words:
            block = self.session.where()
            self.say(f"the block is on the {STAND_LABEL[block]} stand" if block else "I can't see the block on any stand 🤔")
            return
        if any(w in ("home", "reset", "rest") for w in words):
            self.run_robot([("home", None)])
            return
        if "lap" in words or "tour" in words:
            start = self.session.where() or "front"
            order = {"front": ["left", "right", "front"], "left": ["right", "front", "left"], "right": ["front", "left", "right"]}[start]
            self.say(f"{random.choice(CHEERS)} one lap: " + " → ".join(STAND_LABEL[s] for s in order))
            self.run_robot([("move", s) for s in order])
            return
        goals = [STAND_WORDS[w] for w in words if w in STAND_WORDS]
        if goals:
            self.say(f"{random.choice(CHEERS)} → {STAND_LABEL[goals[-1]]} stand")
            self.run_robot([("move", goals[-1])])
            return
        self.say("hmm, I only know how to move the block to the [b]left[/b], [b]middle[/b] or [b]right[/b] stand")

    @work(thread=True, exclusive=True, group="robot")
    def run_robot(self, steps: list) -> None:
        self.busy = True
        try:
            for kind, arg in steps:
                if kind == "home":
                    self.session.home()
                    self.log_from_thread("home")
                else:
                    result = self.session.move_to(arg)
                    if not result.get("ok") or self.session.stop_requested:
                        break
        except Exception as error:  # noqa: BLE001
            self.log_from_thread(f"[red]error: {type(error).__name__}: {error}[/]")
        finally:
            self.busy = False

    def action_stop(self) -> None:
        if self.session is not None and self.busy:
            self.session.stop_requested = True
            self.say("stopping…")
        else:
            self.say("I'm not moving")

    def on_unmount(self) -> None:
        if self.session is not None and self.busy:
            self.session.stop_requested = True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--demo", action="store_true", help="simulated arm, no hardware")
    parser.add_argument("--policy", default="outputs/smolvla_hf/checkpoints/v2_006000")
    parser.add_argument("--record", help="directory for webcam.mp4, frame times and an event log (for videos)")
    args = parser.parse_args()
    if args.demo:
        RobotApp(True).run()
        return
    # Load the model and connect in the main thread, before Textual takes over the
    # terminal. Doing this inside the app (worker thread) hung during model loading.
    from robot_session import RobotSession

    session = RobotSession(args.policy, video_dir=args.record, on_log=lambda m: print(f"  {m}", flush=True))
    print("starting brick…", flush=True)
    try:
        session.connect()
    except Exception as error:  # noqa: BLE001
        print(f"couldn't connect: {type(error).__name__}: {error}. Is the hub on?")
        session.close()
        sys.exit(1)
    try:
        RobotApp(False, session).run()
    finally:
        print("disconnecting…", flush=True)
        session.close()


if __name__ == "__main__":
    main()
