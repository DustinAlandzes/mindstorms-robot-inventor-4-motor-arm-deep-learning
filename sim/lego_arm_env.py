"""Gymnasium environment for the LEGO 4-motor arm, simulated with MuJoCo.

Conventions follow LeRobot gym envs (gym-aloha / gym-pusht): ``obs_type`` selects
between ``state``, ``pixels``, ``pixels_agent_pos``; observations are dicts with
``agent_pos`` (float32), ``pixels`` (dict of HWC uint8 images) and
``environment_state``. ``to_lerobot_observation`` flattens them to the canonical
``observation.state`` / ``observation.images.<cam>`` keys.

Action: absolute motor targets in degrees [turntable B, lift A, wrist D, claw F],
the same units as ``Motor.run_target`` in gyro/gyro.py.
"""

from __future__ import annotations

from collections import deque
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from sim import teleop_mapping as tm

ASSET_PATH = Path(__file__).parent / "assets" / "lego_arm.xml"

# Motor limits in degrees (reachable ranges implied by gyro/gyro.py). Order: B, A, D, F.
MOTOR_LOW = np.array([-270.0, -150.0, -180.0, -50.0], dtype=np.float32)
MOTOR_HIGH = np.array([270.0, 60.0, 180.0, 20.0], dtype=np.float32)

# Assumed gear ratios (motor degrees per output degree). See sim/README.md.
TURNTABLE_RATIO = 3.0
LIFT_RATIO = 3.0
WRIST_RATIO = 1.0
CLAW_OPEN_M, CLAW_CLOSED_M = -50.0, 20.0  # motor degrees
CLAW_RELEASED_M = -10.0  # claw reading below this counts as released (success condition)
FINGER_OPEN_Q = 0.025  # metres of travel per finger at fully open

CAMERAS = ("front", "top")
BLOCK_RADIUS = 0.263
TARGET_ANGLE_DEG = -45.0
TARGET_RADIUS_TOL = 0.03
TARGET_XY = np.array(
    [BLOCK_RADIUS * np.cos(np.deg2rad(TARGET_ANGLE_DEG)), BLOCK_RADIUS * np.sin(np.deg2rad(TARGET_ANGLE_DEG))]
)


def to_lerobot_observation(obs: dict) -> dict:
    """Convert an env observation to canonical LeRobot keys."""
    out = {}
    if "agent_pos" in obs:
        out["observation.state"] = obs["agent_pos"]
    if "environment_state" in obs:
        out["observation.environment_state"] = obs["environment_state"]
    for cam, img in obs.get("pixels", {}).items():
        out[f"observation.images.{cam}"] = img
    return out


class LegoArm4MotorEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 20}

    def __init__(
        self,
        obs_type: str = "state",
        render_mode: str | None = None,
        observation_width: int = 128,
        observation_height: int = 128,
        render_camera: str = "front",
        action_latency_steps: int = 0,
        angle_noise_std: float = 0.0,
        control_dt: float = tm.UPDATE_INTERVAL_MS / 1000.0,
    ):
        super().__init__()
        if obs_type not in ("state", "pixels", "pixels_agent_pos"):
            raise ValueError(f"unknown obs_type {obs_type!r}")
        if render_mode not in (None, "rgb_array"):
            raise ValueError(f"unsupported render_mode {render_mode!r}")
        self.obs_type = obs_type
        self.render_mode = render_mode
        self.width, self.height = observation_width, observation_height
        self.render_camera = render_camera
        self.action_latency_steps = int(action_latency_steps)
        self.angle_noise_std = float(angle_noise_std)

        self.model = mujoco.MjModel.from_xml_path(str(ASSET_PATH))
        self.data = mujoco.MjData(self.model)
        self.control_dt = control_dt
        self.n_substeps = max(1, round(control_dt / self.model.opt.timestep))
        self._sub_dt = control_dt / self.n_substeps
        self._renderer: mujoco.Renderer | None = None

        m = self.model
        self._qadr = {n: m.joint(n).qposadr[0] for n in ("turntable", "shoulder", "wrist", "finger_left", "finger_right")}
        self._block_qadr = m.joint("block_free").qposadr[0]
        self._gripper_body = m.body("wrist").id

        self.action_space = spaces.Box(MOTOR_LOW, MOTOR_HIGH, dtype=np.float32)
        spaces_dict: dict = {}
        if obs_type.startswith("pixels"):
            spaces_dict["pixels"] = spaces.Dict(
                {c: spaces.Box(0, 255, (self.height, self.width, 3), dtype=np.uint8) for c in CAMERAS}
            )
        if obs_type in ("state", "pixels_agent_pos"):
            spaces_dict["agent_pos"] = spaces.Box(MOTOR_LOW, MOTOR_HIGH, dtype=np.float32)
        if obs_type == "state":
            spaces_dict["environment_state"] = spaces.Box(-np.inf, np.inf, (7,), dtype=np.float32)
        self.observation_space = spaces.Dict(spaces_dict)

        self._motor_angle = np.zeros(4)
        self._motor_vel = np.zeros(4)
        self._target = np.zeros(4)
        self._latency_buf: deque = deque()

    # ------------------------------------------------------------------ helpers
    def _joint_targets(self) -> np.ndarray:
        """Motor-profile angles (deg) -> actuator controls."""
        b, a, d, f = self._motor_angle
        claw_frac = np.clip((CLAW_CLOSED_M - f) / (CLAW_CLOSED_M - CLAW_OPEN_M), 0.0, 1.0)
        q = claw_frac * FINGER_OPEN_Q
        return np.array(
            [np.deg2rad(b / TURNTABLE_RATIO), np.deg2rad(a / LIFT_RATIO), np.deg2rad(d / WRIST_RATIO), q, q]
        )

    def _measured_motor_angles(self) -> np.ndarray:
        """Motor angles (deg) implied by the physical joints (what motor.angle() would read)."""
        qp = self.data.qpos
        b = np.rad2deg(qp[self._qadr["turntable"]]) * TURNTABLE_RATIO
        a = np.rad2deg(qp[self._qadr["shoulder"]]) * LIFT_RATIO
        d = np.rad2deg(qp[self._qadr["wrist"]]) * WRIST_RATIO
        fq = 0.5 * (qp[self._qadr["finger_left"]] + qp[self._qadr["finger_right"]])
        f = CLAW_CLOSED_M - np.clip(fq / FINGER_OPEN_Q, 0, 1) * (CLAW_CLOSED_M - CLAW_OPEN_M)
        return np.array([b, a, d, f], dtype=np.float32)

    def _advance_motors(self, dt: float) -> None:
        """Emulate run_target with limits(1000 deg/s, 800 deg/s^2) per motor."""
        err = self._target - self._motor_angle
        v_des = np.sign(err) * np.minimum(tm.DEFAULT_SPEED, np.sqrt(2 * tm.DEFAULT_ACCELERATION * np.abs(err)))
        dv = np.clip(v_des - self._motor_vel, -tm.DEFAULT_ACCELERATION * dt, tm.DEFAULT_ACCELERATION * dt)
        self._motor_vel += dv
        self._motor_angle += self._motor_vel * dt
        done = (np.abs(self._target - self._motor_angle) < 0.02) & (np.abs(self._motor_vel) < 4 * tm.DEFAULT_ACCELERATION * dt)
        self._motor_angle[done] = self._target[done]
        self._motor_vel[done] = 0.0

    def _block_pose(self) -> np.ndarray:
        qa = self._block_qadr
        return self.data.qpos[qa : qa + 7].astype(np.float32)

    def _gripper_pos(self) -> np.ndarray:
        # Gripper centre: wrist frame origin plus 0.06 m along its x axis.
        xmat = self.data.xmat[self._gripper_body].reshape(3, 3)
        return self.data.xpos[self._gripper_body] + 0.06 * xmat[:, 0]

    def _render_cam(self, cam: str) -> np.ndarray:
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, self.height, self.width)
        self._renderer.update_scene(self.data, camera=cam)
        return self._renderer.render().copy()

    def _get_obs(self) -> dict:
        agent_pos = self._measured_motor_angles()
        if self.angle_noise_std > 0:
            agent_pos = agent_pos + self.np_random.normal(0.0, self.angle_noise_std, 4).astype(np.float32)
        agent_pos = np.clip(agent_pos, MOTOR_LOW, MOTOR_HIGH).astype(np.float32)
        obs: dict = {}
        if self.obs_type.startswith("pixels"):
            obs["pixels"] = {c: self._render_cam(c) for c in CAMERAS}
        if self.obs_type in ("state", "pixels_agent_pos"):
            obs["agent_pos"] = agent_pos
        if self.obs_type == "state":
            obs["environment_state"] = self._block_pose()
        return obs

    def _task_info(self) -> dict:
        block = self._block_pose()
        dist_target = float(np.linalg.norm(block[:2] - TARGET_XY))
        dist_grip = float(np.linalg.norm(block[:3] - self._gripper_pos()))
        on_table = bool(block[2] < 0.03)
        claw_open = bool(self._measured_motor_angles()[3] < CLAW_RELEASED_M)
        return {
            "dist_to_target": dist_target,
            "dist_gripper_block": dist_grip,
            "block_lifted": bool(block[2] > 0.04),
            "is_success": bool(dist_target < TARGET_RADIUS_TOL and on_table and claw_open),
        }

    # ---------------------------------------------------------------- gym API
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        options = options or {}
        mujoco.mj_resetData(self.model, self.data)

        angle = options.get("block_angle_deg", self.np_random.uniform(25.0, 65.0))
        radius = options.get("block_radius", BLOCK_RADIUS + self.np_random.uniform(-0.01, 0.01))
        yaw_jitter = options.get("block_yaw_jitter_deg", self.np_random.uniform(-10.0, 10.0))
        th = np.deg2rad(angle)
        qa = self._block_qadr
        self.data.qpos[qa : qa + 3] = [radius * np.cos(th), radius * np.sin(th), 0.02]
        half = np.deg2rad(angle + yaw_jitter) / 2
        self.data.qpos[qa + 3 : qa + 7] = [np.cos(half), 0, 0, np.sin(half)]

        # Same start as initialize_arm(): B, A, D at 0 and claw open.
        self._motor_angle = np.array([0.0, 0.0, 0.0, CLAW_OPEN_M])
        self._motor_vel = np.zeros(4)
        self._target = self._motor_angle.copy()
        self._latency_buf = deque([self._target.astype(np.float32)] * self.action_latency_steps)
        ctrl = self._joint_targets()
        self.data.ctrl[:] = ctrl
        self.data.qpos[self._qadr["finger_left"]] = ctrl[3]
        self.data.qpos[self._qadr["finger_right"]] = ctrl[4]
        mujoco.mj_forward(self.model, self.data)
        for _ in range(self.n_substeps * 4):  # let the block settle
            mujoco.mj_step(self.model, self.data)
        return self._get_obs(), self._task_info()

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float32), MOTOR_LOW, MOTOR_HIGH)
        if action.shape != (4,):
            raise ValueError(f"action must have shape (4,), got {action.shape}")
        if self.action_latency_steps > 0:
            self._latency_buf.append(action)
            action = self._latency_buf.popleft()
        self._target = action.astype(np.float64)
        for _ in range(self.n_substeps):
            self._advance_motors(self._sub_dt)
            self.data.ctrl[:] = self._joint_targets()
            mujoco.mj_step(self.model, self.data)

        info = self._task_info()
        reward = (
            0.2 * (1.0 - np.tanh(5.0 * info["dist_gripper_block"]))
            + 0.3 * float(info["block_lifted"])
            + 0.5 * (1.0 - np.tanh(5.0 * info["dist_to_target"]))
            + 10.0 * float(info["is_success"])
        )
        terminated = info["is_success"]
        return self._get_obs(), float(reward), bool(terminated), False, info

    def render(self):
        if self.render_mode != "rgb_array":
            return None
        return self._render_cam(self.render_camera)

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
