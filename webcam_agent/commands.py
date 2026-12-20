"""Arm command grammar shared with ``scripts/arm_daemon.py``, plus validation.

The brain (an LLM) proposes command lines. Nothing reaches the arm until it
parses here and stays inside the joint limits.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Final, Literal

JointName = Literal["base", "shoulder", "wrist", "gripper"]
Verb = Literal["move", "rel", "home"]

# Keep in sync with scripts/arm_control.py LIMITS (tests/test_webcam_agent.py checks it).
LIMITS: Final[dict[str, tuple[float, float]]] = {
    "base": (-270.0, 270.0),
    "shoulder": (-150.0, 60.0),
    "wrist": (-180.0, 180.0),
    "gripper": (-50.0, 20.0),
}
# A single relative step larger than this is rejected as probably a mistake.
MAX_REL_STEP_DEG: Final[float] = 90.0
MAX_COMMANDS_PER_TURN: Final[int] = 12


class CommandError(ValueError):
    """The brain produced a command that is malformed or out of range."""


@dataclass(frozen=True)
class ArmCommand:
    verb: Verb
    joints: tuple[tuple[JointName, float], ...] = ()

    def to_line(self) -> str:
        if self.verb == "home":
            return "home"
        args = " ".join(f"{name}={value:g}" for name, value in self.joints)
        return f"{self.verb} {args}"


def parse_command(line: str) -> ArmCommand:
    """Parse ``"move base=30 shoulder=-20"``, ``"rel wrist=10"`` or ``"home"``."""
    parts = line.split()
    if not parts:
        raise CommandError("empty command")
    verb, args = parts[0], parts[1:]
    if verb == "home":
        if args:
            raise CommandError("home takes no arguments")
        return ArmCommand("home")
    if verb not in ("move", "rel"):
        raise CommandError(f"unknown command {verb!r}")
    if not args:
        raise CommandError(f"{verb} needs at least one joint")
    joints: list[tuple[JointName, float]] = []
    seen: set[str] = set()
    for arg in args:
        name, sep, raw = arg.partition("=")
        if not sep or name not in LIMITS:
            raise CommandError(f"bad joint argument {arg!r}")
        if name in seen:
            raise CommandError(f"joint {name} given twice")
        seen.add(name)
        try:
            value = float(raw)
        except ValueError:
            raise CommandError(f"bad number in {arg!r}") from None
        if value != value or value in (float("inf"), float("-inf")):
            raise CommandError(f"non-finite number in {arg!r}")
        lo, hi = LIMITS[name]
        if verb == "move" and not lo <= value <= hi:
            raise CommandError(f"{name}={value:g} outside [{lo:g}, {hi:g}]")
        if verb == "rel" and abs(value) > MAX_REL_STEP_DEG:
            raise CommandError(f"rel {name}={value:g} exceeds {MAX_REL_STEP_DEG:g} deg per step")
        joints.append((name, value))  # type: ignore[arg-type]  # name validated above
    return ArmCommand(verb, tuple(joints))  # type: ignore[arg-type]


def parse_commands(lines: list[str]) -> list[ArmCommand]:
    if len(lines) > MAX_COMMANDS_PER_TURN:
        raise CommandError(f"{len(lines)} commands in one turn (max {MAX_COMMANDS_PER_TURN})")
    return [parse_command(line) for line in lines]
