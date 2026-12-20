from __future__ import annotations

import asyncio
import importlib.util
import json
from pathlib import Path

import pytest

from webcam_agent import commands
from webcam_agent.agent import run_goal
from webcam_agent.arm import ArmResult, DryRunArm, FifoArmBackend
from webcam_agent.brain import KiroCliBrain, BrainError, Plan, build_prompt, parse_plan, reply_text
from webcam_agent.commands import ArmCommand, CommandError, parse_command, parse_commands
from webcam_agent.voice import final_transcript


def _load_arm_control():  # type: ignore[no-untyped-def]
    spec = importlib.util.spec_from_file_location("arm_control", Path(__file__).resolve().parents[1] / "scripts" / "arm_control.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_limits_match_arm_control() -> None:
    ac = _load_arm_control()
    short = {"base": "base_pan.pos", "shoulder": "shoulder_tilt.pos", "wrist": "wrist_roll.pos", "gripper": "gripper.pos"}
    assert {name: ac.LIMITS[key] for name, key in short.items()} == commands.LIMITS


@pytest.mark.parametrize("line", ["home", "move base=30", "move base=-270 shoulder=60 wrist=0 gripper=20", "rel wrist=-10.5"])
def test_parse_roundtrip(line: str) -> None:
    assert parse_command(line).to_line() == line


@pytest.mark.parametrize(
    "line",
    ["", "fly base=1", "move", "move base", "move base=abc", "move base=nan", "move base=inf", "move base=271",
     "move shoulder=61", "move gripper=-51", "move elbow=1", "move base=1 base=2", "home now", "rel base=91", "snap /tmp/x.jpg"],
)
def test_parse_rejects(line: str) -> None:
    with pytest.raises(CommandError):
        parse_command(line)


def test_parse_commands_caps_batch() -> None:
    parse_commands(["home"] * commands.MAX_COMMANDS_PER_TURN)
    with pytest.raises(CommandError):
        parse_commands(["home"] * (commands.MAX_COMMANDS_PER_TURN + 1))


def test_parse_plan_extracts_json_from_prose() -> None:
    plan = parse_plan('Sure!\n```json\n{"say": "ok", "commands": ["home"], "done": true}\n```')
    assert plan == Plan("ok", ["home"], True)


@pytest.mark.parametrize("text", ["no json", "{bad", "[1]", '{"commands": "home"}', '{"commands": [1]}'])
def test_parse_plan_rejects(text: str) -> None:
    with pytest.raises(BrainError):
        parse_plan(text)


def test_reply_text_and_prompt() -> None:
    assert reply_text({"response": "hi"}) == "hi"
    assert json.loads(reply_text({"x": 1})) == {"x": 1}
    prompt = build_prompt("move the brick", Path("/tmp/a.jpg"), 2, ["r1"])
    assert "move the brick" in prompt and "/tmp/a.jpg" in prompt and "r1" in prompt
    assert "No webcam image" in build_prompt("g", None, 1, [])


def test_dry_run_arm_tracks_pose() -> None:
    arm = DryRunArm()
    arm.execute(parse_command("move base=30 gripper=20"))
    arm.execute(parse_command("rel base=-10"))
    assert arm.pose["base"] == 20.0 and arm.pose["gripper"] == 20.0
    arm.execute(parse_command("home"))
    assert arm.pose == {"base": 0.0, "shoulder": 0.0, "wrist": 0.0, "gripper": -50.0}
    assert not arm.snap(Path("/tmp/never.jpg"))  # no camera configured


class ScriptedBrain:
    def __init__(self, plans: list[Plan | BrainError]) -> None:
        self.plans = list(plans)
        self.calls: list[tuple[str, Path | None, int, list[str]]] = []

    async def plan(self, goal: str, image: Path | None, step: int, history: list[str]) -> Plan:
        self.calls.append((goal, image, step, list(history)))
        item = self.plans.pop(0)
        if isinstance(item, BrainError):
            raise item
        return item


def test_run_goal_executes_until_done(tmp_path: Path) -> None:
    arm = DryRunArm()
    brain = ScriptedBrain([Plan("reach", ["move base=30"]), Plan("grab", ["move gripper=20"], done=True)])
    out: list[str] = []
    summary = asyncio.run(run_goal("g", arm, brain, frame_dir=tmp_path, say=out.append))
    assert summary.finished and summary.steps == 2
    assert arm.log == ["move base=30", "move gripper=20"]
    assert "base=30" in brain.calls[1][3][0]  # step 2 saw step 1's result


def test_run_goal_rejected_commands_never_reach_arm(tmp_path: Path) -> None:
    arm = DryRunArm()
    brain = ScriptedBrain([Plan("bad", ["move base=999"]), Plan("fine", ["home"], done=True)])
    summary = asyncio.run(run_goal("g", arm, brain, frame_dir=tmp_path, say=lambda s: None))
    assert arm.log == ["home"]
    assert "rejected" in brain.calls[1][3][0] and summary.finished


def test_run_goal_batch_is_all_or_nothing(tmp_path: Path) -> None:
    arm = DryRunArm()
    brain = ScriptedBrain([Plan("x", ["move base=10", "move base=999"], done=True)])
    summary = asyncio.run(run_goal("g", arm, brain, max_steps=1, frame_dir=tmp_path, say=lambda s: None))
    assert arm.log == [] and not summary.finished


def test_run_goal_survives_brain_error_and_respects_max_steps(tmp_path: Path) -> None:
    arm = DryRunArm()
    brain = ScriptedBrain([BrainError("garbled"), Plan("never done", ["rel base=5"])])
    summary = asyncio.run(run_goal("g", arm, brain, max_steps=2, frame_dir=tmp_path, say=lambda s: None))
    assert not summary.finished and summary.steps == 2 and arm.log == ["rel base=5"]


def test_run_goal_stops_batch_on_arm_error(tmp_path: Path) -> None:
    class FailingArm(DryRunArm):
        def execute(self, command: ArmCommand) -> ArmResult:
            self.log.append(command.to_line())
            return ArmResult(command.to_line(), {}, error="boom")

    arm = FailingArm()
    brain = ScriptedBrain([Plan("x", ["move base=1", "move base=2"], done=True)])
    asyncio.run(run_goal("g", arm, brain, max_steps=1, frame_dir=tmp_path, say=lambda s: None))
    assert arm.log == ["move base=1"]


def test_fifo_backend_waits_for_seq(tmp_path: Path) -> None:
    import os
    import threading

    fifo, state = tmp_path / "cmd", tmp_path / "state.json"
    os.mkfifo(fifo)
    state.write_text(json.dumps({"seq": 4, "pose": {}}))
    received: list[str] = []

    def daemon() -> None:
        with open(fifo) as f:
            received.append(f.read().strip())
        state.write_text(json.dumps({"seq": 5, "pose": {"base_pan.pos": 30.0}, "reached": True}))

    thread = threading.Thread(target=daemon)
    thread.start()
    result = FifoArmBackend(fifo, state, timeout_s=5, poll_s=0.01).execute(parse_command("move base=30"))
    thread.join()
    assert received == ["move base=30"]
    assert result.reached is True and result.pose == {"base_pan.pos": 30.0}


def test_final_transcript_skips_partials() -> None:
    assert final_transcript([(True, "mo"), (False, " move the "), (True, "br"), (False, "brick ")]) == "move the brick"


def test_cli_defaults_to_dry_run_and_text() -> None:
    from webcam_agent.__main__ import build_parser

    args = build_parser().parse_args([])
    assert args.arm == "dry-run" and args.input == "text"


def _cli_brain(code: int, out: str, err: str = "", api_key: str | None = None) -> tuple[KiroCliBrain, list[tuple[list[str], dict[str, str]]]]:
    calls: list[tuple[list[str], dict[str, str]]] = []

    async def runner(argv: list[str], env: dict[str, str]) -> tuple[int, str, str]:
        calls.append((argv, env))
        return code, out, err

    return KiroCliBrain(runner=runner, api_key=api_key), calls


def test_cli_brain_parses_colored_output_and_passes_key() -> None:
    reply = '\x1b[32m> \x1b[0m{"say": "hi", "commands": ["home"], "done": true}'
    brain, calls = _cli_brain(0, reply, api_key="k123")
    plan = asyncio.run(brain.plan("goal", Path("/tmp/f.jpg"), 1, []))
    assert plan == Plan("hi", ["home"], True)
    argv, env = calls[0]
    assert argv[:4] == ["kiro-cli", "chat", "--v3", "--no-interactive"] and "--trust-tools=read_file" in argv
    assert "/tmp/f.jpg" in argv[-1] and env["KIRO_API_KEY"] == "k123"


def test_cli_brain_nonzero_exit_is_brain_error() -> None:
    brain, _ = _cli_brain(1, "", "not logged in")
    with pytest.raises(BrainError, match="not logged in"):
        asyncio.run(brain.plan("g", None, 1, []))


def test_cli_is_default_brain() -> None:
    from webcam_agent.__main__ import build_parser

    assert build_parser().parse_args([]).brain == "cli"
