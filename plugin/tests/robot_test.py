"""The LeRobot Robot interface, with a fake hub link (no hardware)."""
import math

import pytest
from lerobot.robots import make_robot_from_config
from lerobot.utils.errors import DeviceAlreadyConnectedError, DeviceNotConnectedError

from lerobot_robot_lego_4_motor_arm import Lego4MotorArm, Lego4MotorArmConfig, lego_4_motor_arm
from lerobot_robot_lego_4_motor_arm.hub import DEFAULT_POSE, KEYS, LIMITS


class FakeHub:
    def __init__(self, name="Pybricks Hub"):
        self.name, self.sent, self.connected = name, [], False
        self.pose = dict(DEFAULT_POSE)

    def connect(self, first_packet_timeout_s=30.0):
        self.connected, self.timeout = True, first_packet_timeout_s

    def joints(self):
        return dict(self.pose)

    def send(self, targets):
        self.sent.append(targets)

    def close(self):
        self.connected = False


@pytest.fixture
def robot(monkeypatch, tmp_path):
    monkeypatch.setattr(lego_4_motor_arm, "Hub", FakeHub)
    return Lego4MotorArm(Lego4MotorArmConfig(calibration_dir=tmp_path))


def test_lerobot_builds_the_robot_from_its_type_name(monkeypatch, tmp_path):
    monkeypatch.setattr(lego_4_motor_arm, "Hub", FakeHub)
    config = Lego4MotorArmConfig(calibration_dir=tmp_path)
    assert config.type == "lego_4_motor_arm"
    assert isinstance(make_robot_from_config(config), Lego4MotorArm)


def test_features_are_the_four_joints(robot):
    assert robot.action_features == dict.fromkeys(KEYS, float)
    assert robot.observation_features == robot.action_features  # no cameras configured
    assert robot.is_calibrated


def test_connect_and_observe(robot):
    assert not robot.is_connected
    robot.connect()
    assert robot.is_connected and robot.hub.timeout == 30.0
    assert robot.get_observation() == DEFAULT_POSE
    with pytest.raises(DeviceAlreadyConnectedError):
        robot.connect()
    robot.disconnect()
    assert not robot.is_connected
    with pytest.raises(DeviceNotConnectedError):
        robot.get_observation()


def test_send_action_clamps_and_returns_what_was_sent(robot):
    robot.connect()
    applied = robot.send_action({"base_pan.pos": 1000.0, "gripper.pos": -1000.0, **{k: 0.0 for k in KEYS[1:3]}})
    assert applied["base_pan.pos"] == LIMITS["base_pan.pos"][1]
    assert applied["gripper.pos"] == LIMITS["gripper.pos"][0]
    assert robot.hub.sent[-1] == applied


def test_joints_left_out_keep_their_last_target(robot):
    robot.connect()
    robot.send_action(dict.fromkeys(KEYS, 10.0))
    applied = robot.send_action({"base_pan.pos": 30.0})
    assert applied == {**dict.fromkeys(KEYS, 10.0), "base_pan.pos": 30.0}


def test_nan_is_rejected_before_anything_is_sent(robot):
    robot.connect()
    with pytest.raises(ValueError, match="NaN"):
        robot.send_action({"base_pan.pos": math.nan})
    assert robot.hub.sent == []
