import math

import pytest

from lerobot_robot_lego_4_motor_arm.hub import DEFAULT_POSE, LIMITS, clamp
from server.arm import PX_PER_DEG, STAND_X, STAND_Y, STANDS, Arm, parse_stand, stand_of


class FakeHub:
    """Joints move instantly to the target. Closing the claw stalls it at +10 (a held block);
    `misses` closes end at +15 first (nothing between the jaws)."""

    def __init__(self, misses: int = 0):
        self.pose = dict(DEFAULT_POSE)
        self.misses = misses
        self.stall = 10.0

    def joints(self):
        return dict(self.pose)

    def send(self, targets):
        closing = targets["gripper.pos"] > 0 and self.pose["gripper.pos"] <= 0
        if closing and self.misses:
            self.misses -= 1
            self.stall = 15.0
        elif closing:
            self.stall = 10.0
        self.pose = {**targets, "gripper.pos": min(targets["gripper.pos"], self.stall)}


def held_block_camera(arm: Arm, offset_deg: float):
    """A held block shows up in the image where the base points, `offset_deg` off the calibration."""
    def find(settle_s=0.15):
        base = arm.pose()["base_pan.pos"]
        stand = min(STANDS, key=lambda s: abs(STANDS[s] - base))
        return STAND_X[stand] + (base - STANDS[stand] - offset_deg) * PX_PER_DEG, STAND_Y[stand]
    return find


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


def test_pick_retries_after_a_miss():
    arm = Arm(FakeHub(misses=1), log=lambda m: None)
    assert arm.pick("left") == 2
    assert arm.holding()
    assert arm.pose()["shoulder_tilt.pos"] == -90.0  # lifted to carry height


def test_pick_gives_up_after_three_misses():
    arm = Arm(FakeHub(misses=3), log=lambda m: None)
    assert arm.pick("front") == 0
    assert arm.pose()["gripper.pos"] < 0  # left open


def test_align_over_centers_the_block_with_the_camera():
    arm = Arm(FakeHub(), log=lambda m: None)
    arm.find = held_block_camera(arm, offset_deg=-6.0)  # the block sits 6 deg off the calibration
    arm.move(base=STANDS["left"], shoulder=-55.0)
    arm.align_over("left")
    assert abs(arm.pose()["base_pan.pos"] - (STANDS["left"] - 6.0)) * PX_PER_DEG <= 12.0


def test_transfer_moves_the_block_and_lets_go():
    arm = Arm(FakeHub(), log=lambda m: None)
    arm.find = held_block_camera(arm, offset_deg=0.0)
    assert arm.transfer("front", "right") == 1
    pose = arm.pose()
    assert abs(pose["base_pan.pos"] - STANDS["right"]) < 1.0
    assert pose["gripper.pos"] < 0 and pose["shoulder_tilt.pos"] == -95.0  # released and raised
