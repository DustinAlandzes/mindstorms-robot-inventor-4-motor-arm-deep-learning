"""The policy control loop with a scripted stand-in for the model (no torch, no hardware)."""
import numpy as np

from server.arm import Arm
from server.arm_test import FakeHub
from lerobot_robot_lego_4_motor_arm.hub import KEYS
from server.policy import SAFE, Session


def session_with(actions: list[dict[str, float]], seen: list[str | None]):
    """A Session whose model replays `actions` and whose camera reports the stands in `seen`."""
    session = Session(on_log=lambda m: None)
    session.arm = Arm(FakeHub(), log=lambda m: None)
    session.arm.where = lambda settle_s=0.2: seen.pop(0) if len(seen) > 1 else seen[0]
    session.released_over, session.tasks, session.sent = [], [], []
    session.arm.release_over = session.released_over.append
    send = session.arm.send
    session.arm.send = lambda t: (session.sent.append(t), send(t))
    session.policy = type("Model", (), {"reset": lambda self: None})()
    session._observation = lambda joints, task: session.tasks.append(task) or {}
    queue = list(actions)

    def next_action(obs):
        action = queue.pop(0) if len(queue) > 1 else queue[0]  # the last action repeats
        return np.array([action[k] for k in KEYS])

    session._next_action = next_action
    return session


def grab_then_release(base: float) -> list[dict[str, float]]:
    grab = {"base_pan.pos": base, "shoulder_tilt.pos": -50.0, "wrist_roll.pos": 0.0, "gripper.pos": 20.0}
    return [grab] * 15 + [{**grab, "gripper.pos": -120.0}]  # 0.75 s holding, then let go


def test_free_text_goes_to_the_model_verbatim_and_release_uses_the_nearest_stand():
    session = session_with(grab_then_release(base=-110.0), seen=["front", "left"])
    result = session.move_to(task="Put The Block On The LEFT stand!")
    assert set(session.tasks) == {"Put The Block On The LEFT stand!"}
    assert session.released_over == ["left"]  # -110 is nearest the left stand
    assert result["ok"] and result["block"] == "left"


def test_a_named_goal_uses_the_dataset_sentence_and_that_stand():
    session = session_with(grab_then_release(base=60.0), seen=["front", "right"])
    result = session.move_to("right")
    assert set(session.tasks) == {"Put the block on the right stand."}
    assert session.released_over == ["right"]
    assert result["ok"]


def test_without_a_goal_a_block_left_where_it_was_is_a_failure():
    session = session_with(grab_then_release(base=-14.0), seen=["front", "front"])
    assert not session.move_to(task="do something")["ok"]


def test_actions_are_clamped_to_the_safe_range():
    wild = {"base_pan.pos": 500.0, "shoulder_tilt.pos": 0.0, "wrist_roll.pos": 90.0, "gripper.pos": -500.0}
    session = session_with([wild], seen=["front"])
    session.move_to("left", seconds=0.2)
    assert session.sent and all(SAFE[k][0] <= t[k] <= SAFE[k][1] for t in session.sent for k in KEYS)


def test_already_there():
    session = session_with([], seen=["left"])
    assert session.move_to("left") == {"ok": True, "already": True}


def test_quiet_hides_c_level_output_and_replays_it_on_failure(capfd):
    import os

    import pytest

    from server.policy import quiet

    with quiet():
        os.write(2, b"objc[1]: Class AVFFrameReceiver is implemented in both\n")
        print("Loading weights")
    assert capfd.readouterr() == ("", "")

    with pytest.raises(RuntimeError), quiet():
        os.write(2, b"context for the error\n")
        raise RuntimeError("load failed")
    assert "context for the error" in capfd.readouterr().err
