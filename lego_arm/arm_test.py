import math

import pytest

from lego_arm.arm import LIMITS, STAND_X, STAND_Y, Arm, clamp, parse_stand, stand_of
from lego_arm.bluetooth import DEFAULT_POSE


class FakeHub:
    """Joints move instantly to the target, except the claw, which stalls at +10 (a held block)."""

    def __init__(self):
        self.pose = dict(DEFAULT_POSE)

    def joints(self):
        return dict(self.pose)

    def send(self, targets):
        self.pose = {**targets, "gripper.pos": min(targets["gripper.pos"], 10.0)}


def test_parse_stand():
    assert parse_stand("Put the block on the middle stand.") == "front"
    assert parse_stand("left please") == "left"
    assert parse_stand("go home") is None


def test_stand_of():
    assert stand_of((STAND_X["left"] + 10, STAND_Y["left"])) == "left"
    assert stand_of((STAND_X["right"], STAND_Y["right"] + 200)) is None  # fell off
    assert stand_of(None) is None


def test_clamp():
    out = clamp({**DEFAULT_POSE, "gripper.pos": 99.0, "base_pan.pos": -1000.0})
    assert out["gripper.pos"] == LIMITS["gripper.pos"][1] and out["base_pan.pos"] == LIMITS["base_pan.pos"][0]
    with pytest.raises(ValueError):
        clamp({**DEFAULT_POSE, "wrist_roll.pos": math.nan})


def test_move_reaches_or_accepts_stall():
    arm = Arm(FakeHub())
    assert arm.move(base=45.0, shoulder=-60.0)["base_pan.pos"] == 45.0
    assert arm.move(gripper=20.0, timeout_s=1.0)["gripper.pos"] == 10.0  # stalled on the block
    assert arm.holding()
