"""The observe -> plan -> act loop."""
from __future__ import annotations

import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from .arm import ArmBackend
from .brain import Brain, BrainError, Plan
from .commands import CommandError, parse_commands


@dataclass(frozen=True)
class RunSummary:
    steps: int
    finished: bool  # the brain said done
    notes: list[str]


async def run_goal(
    goal: str,
    arm: ArmBackend,
    brain: Brain,
    *,
    max_steps: int = 10,
    frame_dir: Path | None = None,
    say: Callable[[str], None] = print,
) -> RunSummary:
    """Pursue ``goal`` until the brain reports done or ``max_steps`` is reached."""
    frame_dir = frame_dir or Path(tempfile.mkdtemp(prefix="webcam_agent_"))
    history: list[str] = []
    notes: list[str] = []
    for step in range(1, max_steps + 1):
        frame = frame_dir / f"step_{step:02d}.jpg"
        image = frame if arm.snap(frame) else None
        try:
            plan: Plan = await brain.plan(goal, image, step, history)
        except BrainError as error:
            history.append(f"step {step}: your reply was rejected: {error}")
            say(f"[step {step}] brain error: {error}")
            continue
        if plan.say:
            say(f"[step {step}] {plan.say}")
            notes.append(plan.say)
        try:
            commands = parse_commands(plan.commands)
        except CommandError as error:
            history.append(f"step {step}: commands rejected, nothing was run: {error}")
            say(f"[step {step}] rejected: {error}")
            continue
        for command in commands:
            result = arm.execute(command)
            history.append(f"step {step}: {result.command} -> pose={result.pose} reached={result.reached} error={result.error}")
            if result.error:
                break
        if plan.done:
            return RunSummary(step, True, notes)
    return RunSummary(max_steps, False, notes)
