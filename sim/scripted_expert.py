"""Scripted pick-and-place expert.

It reasons in controller space (yaw, pitch, roll, reflection) and converts to motor
targets with sim.teleop_mapping, so demonstrations live in the same action space as
the real teleop program.
"""

from __future__ import annotations

import numpy as np

from sim import teleop_mapping as tm
from sim.lego_arm_env import TARGET_ANGLE_DEG

PITCH_UP = 25.0
PITCH_PICK = -20.0
REFLECTION_OPEN = 0.0  # -> claw motor -50
REFLECTION_CLOSED = 100.0  # -> claw motor 20
HOLD_STEPS = 12  # 0.6 s, enough for the claw to finish moving
REACH_TOL_DEG = 4.0

PHASES = ("approach", "descend", "grasp", "lift", "transport", "lower", "release", "retreat")


class ScriptedExpert:
    """Stateful policy: ``act(obs)`` returns motor targets [B, A, D, F] in degrees.

    ``obs`` must contain ``agent_pos`` and ``environment_state`` (env obs_type="state"), or their
    ``observation.state`` / ``observation.environment_state`` equivalents (schema="lerobot_real").
    """

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.phase = 0
        self.timer = 0
        self._last_action = None

    @property
    def phase_name(self) -> str:
        return PHASES[min(self.phase, len(PHASES) - 1)]

    def _hand(self, yaw: float, pitch: float, reflection: float, claw_angle: float) -> np.ndarray:
        return tm.hand_to_motor_targets(yaw, pitch, 0.0, reflection, claw_angle)

    def act(self, obs: dict) -> np.ndarray:
        pos = np.asarray(obs["agent_pos"] if "agent_pos" in obs else obs["observation.state"], dtype=np.float64)
        env_state = obs["environment_state"] if "environment_state" in obs else obs["observation.environment_state"]
        block = np.asarray(env_state, dtype=np.float64)
        block_angle = float(np.rad2deg(np.arctan2(block[1], block[0])))
        # Turntable motor = 3 * table angle (CCW). Controller yaw is clockwise positive.
        yaw_block = -block_angle
        yaw_target = -TARGET_ANGLE_DEG

        name = self.phase_name
        if name == "approach":
            action = self._hand(yaw_block, PITCH_UP, REFLECTION_OPEN, pos[3])
        elif name == "descend":
            action = self._hand(yaw_block, PITCH_PICK, REFLECTION_OPEN, pos[3])
        elif name == "grasp":
            action = self._hand(yaw_block, PITCH_PICK, REFLECTION_CLOSED, pos[3])
        elif name == "lift":
            action = self._hand(yaw_block, PITCH_UP, REFLECTION_CLOSED, pos[3])
        elif name == "transport":
            action = self._hand(yaw_target, PITCH_UP, REFLECTION_CLOSED, pos[3])
        elif name == "lower":
            action = self._hand(yaw_target, PITCH_PICK, REFLECTION_CLOSED, pos[3])
        elif name == "release":
            action = self._hand(yaw_target, PITCH_PICK, REFLECTION_OPEN, pos[3])
        else:  # retreat
            action = self._hand(yaw_target, PITCH_UP, REFLECTION_OPEN, pos[3])

        self._advance(name, pos, action)
        self._last_action = action
        return action

    def _reached(self, pos: np.ndarray, action: np.ndarray) -> bool:
        return bool(np.all(np.abs(pos[:3] - action[:3]) < REACH_TOL_DEG))

    def _advance(self, name: str, pos: np.ndarray, action: np.ndarray) -> None:
        if name in ("grasp", "release"):
            self.timer += 1
            if self.timer >= HOLD_STEPS:
                self.phase, self.timer = self.phase + 1, 0
        elif name != "retreat" and self._reached(pos, action):
            self.phase += 1
