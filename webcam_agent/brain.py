"""The planner: asks a Kiro Crew agent what to do next, given the goal and a webcam frame."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from .commands import LIMITS, MAX_COMMANDS_PER_TURN


class BrainError(RuntimeError):
    """The brain's reply could not be understood."""


@dataclass(frozen=True)
class Plan:
    say: str
    commands: list[str] = field(default_factory=list)
    done: bool = False


class Brain(Protocol):
    async def plan(self, goal: str, image: Path | None, step: int, history: list[str]) -> Plan: ...


SYSTEM_PROMPT = f"""You control a 4-joint LEGO robot arm using a webcam image.
Joints and limits (degrees): {", ".join(f"{k} [{lo:g}, {hi:g}]" for k, (lo, hi) in LIMITS.items())}.
gripper=20 is open, gripper=-50 is closed. shoulder more negative = arm reaches lower/farther.
Commands: "move base=30 shoulder=-20" (absolute, unlisted joints unchanged), "rel wrist=10" (relative), "home".
Reply with ONLY a JSON object: {{"say": "<short note for the user>", "commands": ["..."], "done": false}}.
At most {MAX_COMMANDS_PER_TURN} commands per reply. Take small steps and re-check the image each turn.
Set "done": true when the goal is achieved or you cannot make progress, and say why."""


def build_prompt(goal: str, image: Path | None, step: int, history: list[str]) -> str:
    lines = [SYSTEM_PROMPT, "", f"Goal: {goal}", f"Step: {step}"]
    if history:
        lines += ["Previous results:", *history[-8:]]
    if image is not None:
        lines.append(f"Current webcam image (read this file and look at it): {image}")
    else:
        lines.append("No webcam image is available this step.")
    return "\n".join(lines)


_JSON_BLOCK = re.compile(r"\{.*\}", re.DOTALL)


def parse_plan(text: str) -> Plan:
    match = _JSON_BLOCK.search(text)
    if match is None:
        raise BrainError(f"no JSON object in reply: {text[:200]!r}")
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError as error:
        raise BrainError(f"invalid JSON in reply: {error}") from error
    if not isinstance(data, dict):
        raise BrainError("reply JSON is not an object")
    commands = data.get("commands", [])
    if not isinstance(commands, list) or not all(isinstance(c, str) for c in commands):
        raise BrainError('"commands" must be a list of strings')
    return Plan(say=str(data.get("say", "")), commands=commands, done=bool(data.get("done", False)))


def reply_text(response: dict[str, Any]) -> str:
    """Pull the assistant text out of a gateway /api/chat response."""
    for key in ("response", "reply", "text", "content", "message"):
        value = response.get(key)
        if isinstance(value, str) and value:
            return value
    return json.dumps(response)


class CrewBrain:
    """Uses ``KiroCrewClient.dispatch_agent`` (one synchronous chat turn per step)."""

    def __init__(self, client: Any, agent: str = "kirocrew") -> None:
        self.client = client
        self.agent = agent

    async def plan(self, goal: str, image: Path | None, step: int, history: list[str]) -> Plan:
        response = await self.client.dispatch_agent(self.agent, build_prompt(goal, image, step, history))
        return parse_plan(reply_text(response))
