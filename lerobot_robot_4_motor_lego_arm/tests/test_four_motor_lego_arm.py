from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

PLUGIN_ROOT = Path(__file__).resolve().parents[1]
if str(PLUGIN_ROOT) not in sys.path:
    sys.path.insert(0, str(PLUGIN_ROOT))

from lerobot.robots.config import RobotConfig

from lerobot_robot_4_motor_lego_arm import FourMotorLegoArm, FourMotorLegoArmConfig
from lerobot_robot_4_motor_lego_arm.protocol import JointPacket


class FakeSerial:
    def __init__(self, read_buffer: bytes = b""):
        self._read_buffer = bytearray(read_buffer)
        self.is_open = True
        self.writes: list[bytes] = []

    @property
    def in_waiting(self) -> int:
        return len(self._read_buffer)

    def read(self, size: int) -> bytes:
        payload = bytes(self._read_buffer[:size])
        del self._read_buffer[:size]
        return payload

    def write(self, payload: bytes) -> int:
        self.writes.append(payload)
        return len(payload)

    def reset_input_buffer(self) -> None:
        return None

    def reset_output_buffer(self) -> None:
        return None

    def close(self) -> None:
        self.is_open = False


class FakeSharedTransport:
    def __init__(self, latest_action: dict[str, float], latest_observation: dict[str, float] | None = None):
        self.latest_action = latest_action
        self.latest_observation = dict(latest_action if latest_observation is None else latest_observation)
        self.is_connected = True
        self.released = False
        self.has_telemetry = True
        self.write_calls: list[dict[str, float]] = []

    def has_observation(self) -> bool:
        return self.has_telemetry

    def read_latest_action(self) -> dict[str, float]:
        return dict(self.latest_action)

    def read_latest_observation(self) -> dict[str, float]:
        return dict(self.latest_observation)

    def write_action(self, action: dict[str, float]) -> dict[str, float]:
        self.write_calls.append(dict(action))
        return dict(action)

    def release(self) -> None:
        self.released = True


class FourMotorLegoArmTests(unittest.TestCase):
    def test_reset_to_default_position_sends_default_pose(self) -> None:
        robot = FourMotorLegoArm(FourMotorLegoArmConfig(command_mode="packet_write"))
        robot.shared_transport = FakeSharedTransport({})
        with patch.object(FourMotorLegoArm, "is_connected", True):
            robot.reset_to_default_position()
        self.assertEqual(
            robot.shared_transport.write_calls,
            [{"base_pan.pos": 0.0, "shoulder_tilt.pos": -95.0, "wrist_roll.pos": 0.0, "gripper.pos": -50.0}],
        )
    def test_robot_type_aliases_are_registered(self) -> None:
        known_choices = RobotConfig.get_known_choices()

        self.assertIn("4_motor_lego_arm", known_choices)
        self.assertIn("my_lego_arm", known_choices)
        self.assertIs(known_choices["4_motor_lego_arm"], FourMotorLegoArmConfig)
        self.assertIs(known_choices["my_lego_arm"], FourMotorLegoArmConfig)

    def test_joint_packet_accepts_legacy_action_keys(self) -> None:
        packet = JointPacket.from_action_dict(
            {
                "base_pan": 1.0,
                "shoulder_tilt": 2.0,
                "wrist_roll": 3.0,
                "gripper": 4.0,
            }
        )

        self.assertEqual(
            packet.to_action_dict(),
            {
                "base_pan.pos": 1.0,
                "shoulder_tilt.pos": 2.0,
                "wrist_roll.pos": 3.0,
                "gripper.pos": 4.0,
            },
        )
        self.assertEqual(JointPacket.from_bytes(packet.to_bytes()), packet)

    @patch("lerobot_robot_4_motor_lego_arm.four_motor_lego_arm.serial.Serial")
    def test_send_action_echoes_observation_without_telemetry(self, serial_cls) -> None:
        fake_serial = FakeSerial()
        serial_cls.return_value = fake_serial

        robot = FourMotorLegoArm(
            FourMotorLegoArmConfig(
                transport="serial",
                command_mode="packet_write",
                port="/dev/null",
            )
        )
        robot.connect()

        expected_action = {
            "base_pan.pos": 10.0,
            "shoulder_tilt.pos": -20.0,
            "wrist_roll.pos": 30.0,
            "gripper.pos": 40.0,
        }

        sent_action = robot.send_action(expected_action)
        observation = robot.get_observation()

        self.assertEqual(sent_action, expected_action)
        self.assertEqual(observation, expected_action)
        self.assertEqual(fake_serial.writes[-1], JointPacket.from_action_dict(expected_action).to_bytes())

        robot.disconnect()

    @patch("lerobot_robot_4_motor_lego_arm.four_motor_lego_arm.serial.Serial")
    def test_latest_telemetry_packet_overrides_echoed_state(self, serial_cls) -> None:
        older_packet = JointPacket(1.0, 2.0, 3.0, 4.0).to_bytes()
        latest_packet = JointPacket(5.0, 6.0, 7.0, 8.0).to_bytes()
        fake_serial = FakeSerial(read_buffer=older_packet + latest_packet)
        serial_cls.return_value = fake_serial

        robot = FourMotorLegoArm(
            FourMotorLegoArmConfig(
                transport="serial",
                command_mode="packet_write",
                port="/dev/null",
            )
        )
        robot.connect()

        observation = robot.get_observation()

        self.assertEqual(
            observation,
            {
                "base_pan.pos": 5.0,
                "shoulder_tilt.pos": 6.0,
                "wrist_roll.pos": 7.0,
                "gripper.pos": 8.0,
            },
        )

        robot.disconnect()

    @patch("lerobot_robot_4_motor_lego_arm.four_motor_lego_arm._get_pybricks_transport")
    def test_observe_only_pybricks_mode_uses_shared_transport(self, get_transport) -> None:
        shared_action = {
            "base_pan.pos": 11.0,
            "shoulder_tilt.pos": 12.0,
            "wrist_roll.pos": 13.0,
            "gripper.pos": 14.0,
        }
        shared_observation = {
            "base_pan.pos": 1.0,
            "shoulder_tilt.pos": 2.0,
            "wrist_roll.pos": 3.0,
            "gripper.pos": 4.0,
        }
        fake_transport = FakeSharedTransport(shared_action, latest_observation=shared_observation)
        get_transport.return_value = fake_transport

        robot = FourMotorLegoArm(FourMotorLegoArmConfig())
        robot.connect()

        observation = robot.get_observation()
        sent_action = robot.send_action(shared_action)

        self.assertEqual(observation, shared_observation)
        self.assertEqual(sent_action, shared_action)
        self.assertEqual(fake_transport.write_calls, [])

        robot.disconnect()
        self.assertTrue(fake_transport.released)

    @patch("lerobot_robot_4_motor_lego_arm.four_motor_lego_arm._get_pybricks_transport")
    def test_packet_write_pybricks_mode_forwards_action(self, get_transport) -> None:
        shared_action = {
            "base_pan.pos": 21.0,
            "shoulder_tilt.pos": 22.0,
            "wrist_roll.pos": 23.0,
            "gripper.pos": 24.0,
        }
        fake_transport = FakeSharedTransport(shared_action)
        get_transport.return_value = fake_transport

        robot = FourMotorLegoArm(FourMotorLegoArmConfig(command_mode="packet_write"))
        robot.connect()
        robot.send_action(shared_action)

        self.assertEqual(fake_transport.write_calls, [shared_action])

        robot.disconnect()

    @patch("lerobot_robot_4_motor_lego_arm.four_motor_lego_arm._get_pybricks_transport")
    def test_pybricks_mode_does_not_echo_action_before_first_telemetry(self, get_transport) -> None:
        action = {
            "base_pan.pos": 21.0,
            "shoulder_tilt.pos": 22.0,
            "wrist_roll.pos": 23.0,
            "gripper.pos": 24.0,
        }
        fake_transport = FakeSharedTransport(action, latest_observation=dict.fromkeys(action, 0.0))
        fake_transport.has_telemetry = False
        get_transport.return_value = fake_transport

        robot = FourMotorLegoArm(FourMotorLegoArmConfig(command_mode="packet_write"))
        robot.connect()
        robot.send_action(action)

        self.assertEqual(robot.get_observation(), dict.fromkeys(action, 0.0))

        fake_transport.has_telemetry = True
        fake_transport.latest_observation = {key: value + 1.0 for key, value in action.items()}
        self.assertEqual(robot.get_observation(), fake_transport.latest_observation)

        robot.disconnect()
