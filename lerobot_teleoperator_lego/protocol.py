from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import Final, Literal, SupportsFloat
from collections.abc import Mapping

JointActionKey = Literal[
    "base_pan.pos",
    "shoulder_tilt.pos",
    "wrist_roll.pos",
    "gripper.pos",
]

ACTION_KEYS: Final[tuple[JointActionKey, JointActionKey, JointActionKey, JointActionKey]] = (
    "base_pan.pos",
    "shoulder_tilt.pos",
    "wrist_roll.pos",
    "gripper.pos",
)
LEGACY_ACTION_KEYS: Final[tuple[str, str, str, str]] = (
    "base_pan",
    "shoulder_tilt",
    "wrist_roll",
    "gripper",
)
PACKET_FORMAT: Final[str] = "!ffff"
PACKET_SIZE: Final[int] = struct.calcsize(PACKET_FORMAT)
ACTION_PACKET_TYPE: Final[int] = ord("A")
OBSERVATION_PACKET_TYPE: Final[int] = ord("O")
STREAM_PACKET_SIZE: Final[int] = PACKET_SIZE + 1


# Matches hub_receiver.initialize_arm(): shoulder raised to -95, base/wrist at 0, claw at 310 deg (wrapped to -50).
DEFAULT_POSE: Final[dict[str, float]] = {
    "base_pan.pos": 0.0,
    "shoulder_tilt.pos": -95.0,
    "wrist_roll.pos": 0.0,
    "gripper.pos": -50.0,
}


def zero_action() -> dict[str, float]:
    return {key: 0.0 for key in ACTION_KEYS}


def build_stream_packet(packet_type: int, packet: JointPacket) -> bytes:
    if packet_type not in (ACTION_PACKET_TYPE, OBSERVATION_PACKET_TYPE):
        raise ValueError(f"Unknown packet type byte: {packet_type!r}")
    return bytes([packet_type]) + packet.to_bytes()


def canonicalize_action(action: Mapping[str, SupportsFloat]) -> dict[str, float]:
    normalized: dict[str, float] = {}
    missing: list[str] = []

    for canonical_key, legacy_key in zip(ACTION_KEYS, LEGACY_ACTION_KEYS):
        if canonical_key in action:
            normalized[canonical_key] = float(action[canonical_key])
        elif legacy_key in action:
            normalized[canonical_key] = float(action[legacy_key])
        else:
            missing.append(canonical_key)

    if missing:
        raise KeyError(f"Missing required LEGO arm action keys: {missing}")

    return normalized


@dataclass(frozen=True)
class JointPacket:
    base_pan: float = 0.0
    shoulder_tilt: float = 0.0
    wrist_roll: float = 0.0
    gripper: float = 0.0

    @classmethod
    def from_action_dict(cls, action: Mapping[str, SupportsFloat]) -> JointPacket:
        normalized = canonicalize_action(action)
        return cls(*(normalized[key] for key in ACTION_KEYS))

    @classmethod
    def from_bytes(cls, payload: bytes) -> JointPacket:
        if len(payload) != PACKET_SIZE:
            raise ValueError(f"Expected a {PACKET_SIZE}-byte packet, got {len(payload)} bytes.")
        return cls(*struct.unpack(PACKET_FORMAT, payload))

    def to_action_dict(self) -> dict[str, float]:
        return {
            "base_pan.pos": self.base_pan,
            "shoulder_tilt.pos": self.shoulder_tilt,
            "wrist_roll.pos": self.wrist_roll,
            "gripper.pos": self.gripper,
        }

    def to_bytes(self) -> bytes:
        return struct.pack(
            PACKET_FORMAT,
            self.base_pan,
            self.shoulder_tilt,
            self.wrist_roll,
            self.gripper,
        )