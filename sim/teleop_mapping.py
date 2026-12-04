"""Pure-python port of the teleop mapping in gyro/gyro.py.

Hand pose (yaw, pitch, roll in degrees, color sensor reflection 0..100) -> motor
targets in degrees. tests/test_sim.py parses gyro/gyro.py to detect drift.

Action vector order used everywhere in the sim: [turntable B, lift A, wrist D, claw F].
"""

from __future__ import annotations

import numpy as np

# Constants mirrored from gyro/gyro.py
DEFAULT_SPEED = 1000  # deg/s
DEFAULT_ACCELERATION = 800  # deg/s^2
UPDATE_INTERVAL_MS = 50
YAW_LIMIT = 90
TURNTABLE_GAIN = -3
PITCH_MIN, PITCH_MAX = -20, 50
LIFT_GAIN = -3
ROLL_SCALE = 90
WRIST_GAIN = 180
CLAW_SCALE = 0.7
CLAW_OFFSET = -50
CLAW_INIT_ANGLE = 310  # hub claw angle after initialize_arm(); the sim frame is this minus 360

ACTION_NAMES = ("turntable_B", "lift_A", "wrist_D", "claw_F")


def clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))


def nearest_wrapped_target(current: float, target: float) -> float:
    """Same wrap as gyro.nearest_wrapped_target, with `current` passed in."""
    delta = ((target - current + 180) % 360) - 180
    return current + delta


def turntable_target(yaw: float) -> float:
    return clamp(yaw, -YAW_LIMIT, YAW_LIMIT) * TURNTABLE_GAIN


def lift_target(pitch: float) -> float:
    return clamp(pitch, PITCH_MIN, PITCH_MAX) * LIFT_GAIN


def wrist_target(roll_angle: float) -> float:
    roll = clamp(roll_angle / ROLL_SCALE, -1, 1)
    return roll * abs(roll) * WRIST_GAIN


def claw_target(reflection: float, claw_angle: float = 0.0) -> float:
    return nearest_wrapped_target(claw_angle, reflection * CLAW_SCALE + CLAW_OFFSET)


def hand_to_motor_targets(
    yaw: float, pitch: float, roll: float, reflection: float, claw_angle: float = 0.0
) -> np.ndarray:
    """Map one controller reading to [B, A, D, F] targets in motor degrees."""
    return np.array(
        [
            turntable_target(yaw),
            lift_target(pitch),
            wrist_target(roll),
            claw_target(reflection, claw_angle),
        ],
        dtype=np.float32,
    )
