import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("arm_control", Path(__file__).resolve().parents[1] / "scripts" / "arm_control.py")
ac = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ac)


class FakeRobot:
    """Follows commanded targets instantly, optionally stuck."""

    def __init__(self, pose=None, stuck=False):
        self.pose = dict(pose or ac.DEFAULT_POSE)
        self.stuck = stuck
        self.sent = []

    def get_observation(self):
        return dict(self.pose)

    def send_action(self, action):
        self.sent.append(dict(action))
        if not self.stuck:
            self.pose = dict(action)
        return action


def test_home_from_offset_pose():
    robot = FakeRobot({"base_pan.pos": 90, "shoulder_tilt.pos": -40, "wrist_roll.pos": 20, "gripper.pos": 10})
    reached, pose = ac.go_home(robot, poll_s=0)
    assert reached and pose == ac.DEFAULT_POSE


def test_targets_are_clamped():
    robot = FakeRobot()
    ac.move_absolute(robot, {"shoulder_tilt.pos": 500, "base_pan.pos": -999}, poll_s=0)
    assert robot.sent[-1]["shoulder_tilt.pos"] == 60.0
    assert robot.sent[-1]["base_pan.pos"] == -270.0


def test_relative_and_absolute_hold_other_joints():
    robot = FakeRobot()
    ac.move_relative(robot, {"base_pan.pos": 45}, poll_s=0)
    assert robot.pose["base_pan.pos"] == 45 and robot.pose["gripper.pos"] == -50
    ac.move_absolute(robot, {"gripper.pos": 20}, poll_s=0)
    assert robot.pose["base_pan.pos"] == 45 and robot.pose["gripper.pos"] == 20


def test_timeout_when_stuck():
    robot = FakeRobot(stuck=True)
    reached, _ = ac.move_to(robot, {**ac.DEFAULT_POSE, "base_pan.pos": 90}, timeout_s=0.05, poll_s=0.01)
    assert not reached


def test_nan_rejected():
    with pytest.raises(ValueError):
        ac.clamp_pose({**ac.DEFAULT_POSE, "base_pan.pos": float("nan")})
