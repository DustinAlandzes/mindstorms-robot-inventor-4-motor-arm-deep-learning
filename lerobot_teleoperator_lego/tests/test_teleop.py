from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

PLUGIN_ROOT = Path(__file__).resolve().parents[1]
if str(PLUGIN_ROOT) not in sys.path:
    sys.path.insert(0, str(PLUGIN_ROOT))

from lerobot_teleoperator_lego.protocol import (
    ACTION_PACKET_TYPE,
    JointPacket,
    OBSERVATION_PACKET_TYPE,
    build_stream_packet,
)
from lerobot_teleoperator_lego.shared_transport import PacketStreamParser
from lerobot_teleoperator_lego.teleop import LegoTeleop, LegoTeleopConfig


class FakeSharedTransport:
    def __init__(self, latest_action: dict[str, float]):
        self.latest_action = latest_action
        self.is_connected = True
        self.released = False

    def read_latest_action(self) -> dict[str, float]:
        return dict(self.latest_action)

    def read_latest_observation(self) -> dict[str, float]:
        return dict(self.latest_action)

    def release(self) -> None:
        self.released = True


class LegoTeleopTests(unittest.TestCase):
    def test_packet_stream_parser_ignores_ready_before_stream_start(self) -> None:
        parser = PacketStreamParser()
        packet = build_stream_packet(ACTION_PACKET_TYPE, JointPacket(1.0, 2.0, 3.0, 4.0))

        action_updated, observation_updated = parser.feed(b"boot {'reset_reason': 0}\nready\n")

        self.assertFalse(action_updated)
        self.assertFalse(observation_updated)
        self.assertFalse(parser.stream_started)

        action_updated, observation_updated = parser.feed(b"stream_start\n" + packet)

        self.assertTrue(action_updated)
        self.assertFalse(observation_updated)
        self.assertTrue(parser.stream_started)
        self.assertEqual(
            parser.latest_action(),
            {
                "base_pan.pos": 1.0,
                "shoulder_tilt.pos": 2.0,
                "wrist_roll.pos": 3.0,
                "gripper.pos": 4.0,
            },
        )

    def test_packet_stream_parser_waits_for_stream_marker(self) -> None:
        parser = PacketStreamParser()
        packet_one = build_stream_packet(OBSERVATION_PACKET_TYPE, JointPacket(1.0, 2.0, 3.0, 4.0))
        packet_two = build_stream_packet(ACTION_PACKET_TYPE, JointPacket(5.0, 6.0, 7.0, 8.0))

        action_updated, observation_updated = parser.feed(
            b"boot {'reset_reason': 0}\nready\nstream_start\n" + packet_one[:6]
        )
        self.assertFalse(action_updated)
        self.assertFalse(observation_updated)
        self.assertTrue(parser.stream_started)

        action_updated, observation_updated = parser.feed(packet_one[6:] + packet_two)
        self.assertTrue(action_updated)
        self.assertTrue(observation_updated)
        self.assertEqual(
            parser.latest_observation(),
            {
                "base_pan.pos": 1.0,
                "shoulder_tilt.pos": 2.0,
                "wrist_roll.pos": 3.0,
                "gripper.pos": 4.0,
            },
        )
        self.assertEqual(
            parser.latest_action(),
            {
                "base_pan.pos": 5.0,
                "shoulder_tilt.pos": 6.0,
                "wrist_roll.pos": 7.0,
                "gripper.pos": 8.0,
            },
        )

    def test_packet_stream_parser_keeps_action_and_observation_separate(self) -> None:
        parser = PacketStreamParser()
        observation_packet = build_stream_packet(OBSERVATION_PACKET_TYPE, JointPacket(1.0, 2.0, 3.0, 4.0))
        action_packet = build_stream_packet(ACTION_PACKET_TYPE, JointPacket(10.0, 20.0, 30.0, 40.0))

        parser.feed(b"stream_start\n" + observation_packet + action_packet)

        self.assertEqual(
            parser.latest_observation(),
            {
                "base_pan.pos": 1.0,
                "shoulder_tilt.pos": 2.0,
                "wrist_roll.pos": 3.0,
                "gripper.pos": 4.0,
            },
        )
        self.assertEqual(
            parser.latest_action(),
            {
                "base_pan.pos": 10.0,
                "shoulder_tilt.pos": 20.0,
                "wrist_roll.pos": 30.0,
                "gripper.pos": 40.0,
            },
        )

    def test_packet_stream_parser_resyncs_after_dropped_byte(self) -> None:
        parser = PacketStreamParser()
        # One byte is lost from the first packet, so its frame swallows the next packet's type
        # byte. The parser must discard it and still decode every later packet.
        damaged = build_stream_packet(OBSERVATION_PACKET_TYPE, JointPacket(1.0, 2.0, 3.0, 4.0))
        damaged = damaged[:5] + damaged[6:]
        good_packets = b"".join(
            build_stream_packet(OBSERVATION_PACKET_TYPE, JointPacket(float(i), 2.0, 3.0, 4.0))
            for i in range(100, 104)
        )

        parser.feed(b"stream_start\n" + damaged + good_packets)

        self.assertGreaterEqual(parser.resync_count, 1)
        self.assertEqual(parser.latest_observation()["base_pan.pos"], 103.0)
        self.assertEqual(parser.observation_count, 4)

    def test_packet_stream_parser_skips_false_type_byte_inside_payload(self) -> None:
        parser = PacketStreamParser()
        # A stray type byte followed by non-finite floats must not be accepted as a packet.
        valid = build_stream_packet(OBSERVATION_PACKET_TYPE, JointPacket(7.0, 8.0, 9.0, 10.0))

        parser.feed(b"stream_start\n" + b"A" + b"\xff" * 16 + valid + valid)

        self.assertEqual(parser.latest_observation()["base_pan.pos"], 7.0)
        self.assertEqual(parser.observation_count, 2)

    @patch("lerobot_teleoperator_lego.teleop._get_shared_transport")
    def test_pybricks_mode_reads_latest_shared_action(self, get_transport) -> None:
        shared_action = {
            "base_pan.pos": 9.0,
            "shoulder_tilt.pos": 8.0,
            "wrist_roll.pos": 7.0,
            "gripper.pos": 6.0,
        }
        fake_transport = FakeSharedTransport(shared_action)
        get_transport.return_value = fake_transport

        teleop = LegoTeleop(LegoTeleopConfig())
        teleop.connect()

        self.assertEqual(teleop.get_action(), shared_action)

        teleop.disconnect()
        self.assertTrue(fake_transport.released)