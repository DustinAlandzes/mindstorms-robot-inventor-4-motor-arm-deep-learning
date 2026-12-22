"""Runs the real hub program on fake Pybricks modules and checks it against the server side
of the protocol (hub.py): startup pose, packets in both directions, clamping,
bad packets, and the two ways the program stops."""
from __future__ import annotations

import math
import runpy
import struct
import sys
import types
from pathlib import Path

from lerobot_robot_lego_4_motor_arm.hub import DEFAULT_POSE, LIMITS, RECEIVER, PacketParser, pack

PORTS = {"A": "shoulder_tilt.pos", "B": "base_pan.pos", "D": "wrist_roll.pos", "F": "gripper.pos"}
JOINT = {"base": "base_pan.pos", "shoulder": "shoulder_tilt.pos", "wrist": "wrist_roll.pos", "gripper": "gripper.pos"}


class FakeHub:
    """The world the hub program sees: a clock, stdin/stdout, the Bluetooth host and the motors."""

    def __init__(self, packets: bytes = b"", angles: dict[str, float] | None = None, press_button_after_ms=None):
        self.ms = 0
        self.stdin = bytearray(packets)
        self.stdout = bytearray()
        self.host_connected = True
        self.press_button_after_ms = press_button_after_ms
        self.angles = {"A": 0.0, "B": 0.0, "D": 0.0, "F": 0.0, **(angles or {})}
        self.moves: list[tuple[str, float]] = []  # (port, target) in the order commanded
        self.stopped: set[str] = set()

    # -- what receiver.py imports ----------------------------------------------------
    def modules(self) -> dict[str, types.ModuleType]:
        world = self

        class Enum:
            def __init__(self, *names):
                for name in names:
                    setattr(self, name, name)

        Button, Port = Enum("BLUETOOTH", "CENTER"), Enum(*PORTS)
        Color, Direction = Enum("GREEN", "ORANGE", "RED"), Enum("CLOCKWISE", "COUNTERCLOCKWISE")

        class PrimeHub:
            def __init__(self):
                self.system = types.SimpleNamespace(info=lambda: {"host_connected_ble": world.host_connected})
                self.buttons = types.SimpleNamespace(pressed=world.pressed)
                self.light = types.SimpleNamespace(on=lambda color: None)

        class Motor:
            def __init__(self, port, direction="CLOCKWISE"):
                self.port = port
                self.control = types.SimpleNamespace(limits=lambda speed, acceleration: None)

            def angle(self):
                return world.angles[self.port]

            def run_target(self, speed, target, wait=True):
                world.moves.append((self.port, target))
                world.angles[self.port] = target  # instant motion

            def done(self):
                return True

            def stop(self):
                world.stopped.add(self.port)

        class StopWatch:
            def __init__(self):
                self.start = world.ms

            def time(self):
                return world.ms - self.start

            def reset(self):
                self.start = world.ms

        def wait(ms):
            world.ms += ms
            if not world.stdin:
                world.host_connected = False  # the PC is done sending: it disconnects

        def module(name, **attrs):
            m = types.ModuleType(name)
            m.__dict__.update(attrs)
            return m

        stdin = types.SimpleNamespace(buffer=types.SimpleNamespace(read=self.read))
        stdout = types.SimpleNamespace(buffer=types.SimpleNamespace(write=self.stdout.extend))
        return {
            "pybricks": module("pybricks"),
            "pybricks.hubs": module("pybricks.hubs", PrimeHub=PrimeHub),
            "pybricks.parameters": module("pybricks.parameters", Button=Button, Color=Color,
                                          Direction=Direction, Port=Port),
            "pybricks.pupdevices": module("pybricks.pupdevices", Motor=Motor),
            "pybricks.tools": module("pybricks.tools", StopWatch=StopWatch, wait=wait),
            "micropython": module("micropython", kbd_intr=lambda value: None),
            "ustruct": struct,
            "usys": module("usys", stdin=stdin, stdout=stdout),
        }

    def read(self, size: int) -> bytes:
        chunk = bytes(self.stdin[:size])
        del self.stdin[:size]
        return chunk

    def pressed(self) -> set:
        if self.press_button_after_ms is not None and self.ms >= self.press_button_after_ms:
            return {"BLUETOOTH"}
        return set()

    def print(self, *args) -> None:  # on the hub, print() and stdout share one stream
        self.stdout.extend((" ".join(str(a) for a in args) + "\n").encode())

    # -- running it ------------------------------------------------------------------
    def run(self, monkeypatch) -> list[dict[str, float]]:
        """Run receiver.py to the end. Returns every observation packet it sent."""
        for name, module in self.modules().items():
            monkeypatch.setitem(sys.modules, name, module)
        runpy.run_path(str(RECEIVER), init_globals={"print": self.print})
        return observations(bytes(self.stdout))

    def text(self) -> str:
        return bytes(self.stdout).decode("latin-1")

    def joint(self, key: str) -> float:
        port = next(p for p, k in PORTS.items() if k == key)
        return self.angles[port]


def observations(stream: bytes) -> list[dict[str, float]]:
    """Every packet the server's parser decodes from the hub's output."""
    parser, seen = PacketParser(), []
    for byte in stream:  # one byte at a time: the worst case for the parser
        before = parser.counts["packets"]
        parser.feed(bytes([byte]))
        if parser.counts["packets"] > before:
            seen.append(parser.latest)
    return seen


def targets(**joints: float) -> bytes:
    """A PC -> hub packet: DEFAULT_POSE with the named joints (base=, shoulder=, ...) changed."""
    return pack({**DEFAULT_POSE, **{JOINT[k]: v for k, v in joints.items()}})


def test_startup_pose_and_order(monkeypatch):
    hub = FakeHub(angles={"A": -20.0, "B": 40.0, "F": 0.0})
    obs = hub.run(monkeypatch)
    # The shoulder goes up before anything turns, so the arm never sweeps low across a stand.
    assert hub.moves[0] == ("A", -95)
    assert {p for p, _ in hub.moves[1:3]} == {"B", "D"}
    assert hub.moves[3][0] == "F"
    assert obs[0] == DEFAULT_POSE  # the server's DEFAULT_POSE is what the hub really starts at
    assert "ready\nstream_start\n" in hub.text()


def test_targets_round_trip_through_both_parsers(monkeypatch):
    want = {"base_pan.pos": 30.0, "shoulder_tilt.pos": -60.0, "wrist_roll.pos": 2.0, "gripper.pos": 10.0}
    hub = FakeHub(pack(want))
    obs = hub.run(monkeypatch)
    assert obs[-1] == want
    assert len(obs) == 2  # one after startup, one per packet


def test_clamps_to_the_same_limits_as_the_server(monkeypatch):
    hub = FakeHub(targets(base=1000.0, shoulder=-1000.0, wrist=1000.0, gripper=1000.0))
    obs = hub.run(monkeypatch)[-1]
    assert obs == {
        "base_pan.pos": LIMITS["base_pan.pos"][1],
        "shoulder_tilt.pos": LIMITS["shoulder_tilt.pos"][0],
        "wrist_roll.pos": LIMITS["wrist_roll.pos"][1],
        "gripper.pos": LIMITS["gripper.pos"][1],
    }


def test_limits_match_the_server():
    source = Path(RECEIVER).read_text()
    names = {"base_pan.pos": "BASE", "shoulder_tilt.pos": "SHOULDER", "wrist_roll.pos": "WRIST", "gripper.pos": "GRIPPER"}
    for key, name in names.items():
        assert f"{name}_LIMITS = ({LIMITS[key][0]:.0f}, {LIMITS[key][1]:.0f})" in source


def test_nan_packet_keeps_every_previous_target(monkeypatch):
    first = targets(base=30.0, shoulder=-60.0)
    bad = struct.pack("!ffff", 80.0, math.nan, 0.0, 0.0)  # base is valid, shoulder isn't
    hub = FakeHub(first + bad)
    obs = hub.run(monkeypatch)
    assert "bad_packet" in hub.text()
    assert obs[-1]["base_pan.pos"] == 30.0 and obs[-1]["shoulder_tilt.pos"] == -60.0


def test_gripper_angle_is_wrapped_like_the_server_expects(monkeypatch):
    # The claw motor's raw angle can sit a full turn away; targets and observations stay in [-180, 180).
    hub = FakeHub(targets(gripper=-120.0), angles={"F": 360.0})
    obs = hub.run(monkeypatch)
    assert obs[0]["gripper.pos"] == -50.0
    assert obs[-1]["gripper.pos"] == -120.0
    assert hub.angles["F"] == 240.0  # the nearest equivalent of -120 to where the motor was


def test_stops_when_the_host_disconnects(monkeypatch):
    hub = FakeHub(targets(base=10.0))
    hub.run(monkeypatch)
    assert hub.text().rstrip().endswith("stopped")
    assert hub.stopped == set(PORTS)  # motors are stopped on the way out


def test_stops_on_the_bluetooth_button(monkeypatch):
    hub = FakeHub(targets(base=10.0), press_button_after_ms=0)
    obs = hub.run(monkeypatch)
    assert hub.text().rstrip().endswith("stopped")
    assert obs[-1]["base_pan.pos"] == 0.0  # the queued packet was never applied
    assert hub.stopped == set(PORTS)

