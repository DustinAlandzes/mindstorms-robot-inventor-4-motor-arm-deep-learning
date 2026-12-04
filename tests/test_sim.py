import re
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest

import sim  # registers LegoArm4Motor-v0
from sim import teleop_mapping as tm
from sim.lego_arm_env import MOTOR_HIGH, MOTOR_LOW, to_lerobot_observation
from sim.record_demos import main as record_main
from sim.scripted_expert import ScriptedExpert

GYRO = (Path(__file__).resolve().parents[1] / "gyro" / "gyro.py").read_text()


def make(**kw):
    return gym.make("LegoArm4Motor-v0", **kw)


def run_expert(env, seed, max_steps=300):
    obs, _ = env.reset(seed=seed)
    expert = ScriptedExpert()
    for t in range(max_steps):
        obs, r, terminated, truncated, info = env.step(expert.act(obs))
        if terminated or truncated:
            break
    return t, terminated, info


def test_env_loads_and_steps_headless():
    env = make()
    obs, info = env.reset(seed=0)
    assert env.observation_space.contains(obs)
    obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
    assert env.observation_space.contains(obs)
    assert np.isfinite(reward)
    env.close()


def test_spaces_and_dtypes_follow_lerobot_convention():
    env = make()
    assert env.action_space.shape == (4,) and env.action_space.dtype == np.float32
    obs, _ = env.reset(seed=1)
    assert obs["agent_pos"].dtype == np.float32 and obs["agent_pos"].shape == (4,)
    assert obs["environment_state"].dtype == np.float32
    flat = to_lerobot_observation(obs)
    assert flat["observation.state"].shape == (4,)
    pix = make(obs_type="pixels_agent_pos").observation_space["pixels"]
    for cam in ("front", "top"):
        assert pix[cam].dtype == np.uint8 and pix[cam].shape[-1] == 3  # HWC


def test_actions_are_clipped():
    env = make()
    env.reset(seed=0)
    for _ in range(40):
        obs, *_ = env.step(np.array([1e6, 1e6, 1e6, 1e6]))
    assert np.all(obs["agent_pos"] <= MOTOR_HIGH + 1e-3)
    for _ in range(40):
        obs, *_ = env.step(np.array([-1e6, -1e6, -1e6, -1e6]))
    assert np.all(obs["agent_pos"] >= MOTOR_LOW - 1e-3)


def test_speed_limit_respected():
    env = make()
    obs, _ = env.reset(seed=0)
    max_step = tm.DEFAULT_SPEED * tm.UPDATE_INTERVAL_MS / 1000
    prev = obs["agent_pos"]
    for i in range(30):
        obs, *_ = env.step(np.array([270, -150, 180, 20] if i < 15 else [-270, 60, -180, -50]))
        assert np.all(np.abs(obs["agent_pos"] - prev) <= max_step * 1.05)
        prev = obs["agent_pos"]


def test_reset_seed_is_deterministic():
    a, b, c = make(), make(), make()
    oa, _ = a.reset(seed=7)
    ob, _ = b.reset(seed=7)
    oc, _ = c.reset(seed=8)
    assert np.array_equal(oa["environment_state"], ob["environment_state"])
    assert not np.array_equal(oa["environment_state"], oc["environment_state"])
    act = np.array([30, -20, 10, -10], dtype=np.float32)
    for _ in range(5):
        oa, *_ = a.step(act)
        ob, *_ = b.step(act)
    assert np.array_equal(oa["agent_pos"], ob["agent_pos"])


def test_action_latency_delays_motion():
    fast, slow = make(), make(action_latency_steps=3)
    fast.reset(seed=0)
    slow.reset(seed=0)
    act = np.array([100, 0, 0, -50], dtype=np.float32)
    for _ in range(3):
        of, *_ = fast.step(act)
        os_, *_ = slow.step(act)
    assert abs(of["agent_pos"][0]) > 1.0
    assert abs(os_["agent_pos"][0]) < 0.5


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_expert_succeeds(seed):
    steps, terminated, info = run_expert(make(), seed)
    assert terminated and info["is_success"], (steps, info)


# --- teleop mapping vs gyro.py -------------------------------------------------
def gyro_const(name):
    return float(re.search(rf"^{name}\s*=\s*(-?[\d.]+)", GYRO, re.M).group(1))


def test_mapping_constants_match_gyro_py():
    assert tm.DEFAULT_SPEED == gyro_const("DEFAULT_SPEED")
    assert tm.DEFAULT_ACCELERATION == gyro_const("DEFAULT_ACCELERATION")
    assert tm.UPDATE_INTERVAL_MS == gyro_const("UPDATE_INTERVAL_MS")
    assert f"clamp(hub.imu.heading(), -{tm.YAW_LIMIT}, {tm.YAW_LIMIT})" in GYRO
    assert f"set_target(motor_b, yaw * {tm.TURNTABLE_GAIN})" in GYRO
    assert f"clamp(pitch, {tm.PITCH_MIN}, {tm.PITCH_MAX}) * {tm.LIFT_GAIN}" in GYRO
    assert f"clamp(roll_angle / {tm.ROLL_SCALE}, -1, 1)" in GYRO
    assert f"roll * abs(roll) * {tm.WRIST_GAIN}" in GYRO
    assert f"reflection * {tm.CLAW_SCALE} - {-tm.CLAW_OFFSET}" in GYRO


def test_mapping_values():
    t = tm.hand_to_motor_targets(yaw=30, pitch=10, roll=45, reflection=100)
    assert np.allclose(t, [-90, -30, 0.5 * 0.5 * 180, 20])
    t = tm.hand_to_motor_targets(yaw=500, pitch=-90, roll=-500, reflection=0)
    assert np.allclose(t, [-270, 60, -180, -50])
    # claw wraps to the nearest equivalent angle
    assert tm.claw_target(0, claw_angle=310) == pytest.approx(310)


# --- demo recording ------------------------------------------------------------
def test_record_demos_writes_loadable_npz(tmp_path):
    assert record_main(["--episodes", "2", "--out", str(tmp_path)]) == 0
    files = sorted(tmp_path.glob("episode_*.npz"))
    assert len(files) == 2
    with np.load(files[0]) as ep:
        n = len(ep["action"])
        assert ep["observation.state"].shape == (n, 4)
        assert ep["observation.state"].dtype == np.float32
        assert ep["timestamp"].shape == (n,) and ep["episode_index"].shape == (n,)
        assert bool(ep["success"])
    assert (tmp_path / "meta.json").exists()


def _gl_available():
    try:
        env = make(obs_type="pixels_agent_pos", render_mode="rgb_array")
        env.reset(seed=0)
        env.close()
        return True
    except Exception:
        return False


@pytest.mark.skipif(not _gl_available(), reason="offscreen GL unavailable (try MUJOCO_GL=egl or osmesa)")
def test_rendering():
    env = make(obs_type="pixels_agent_pos", render_mode="rgb_array", observation_width=64, observation_height=48)
    obs, _ = env.reset(seed=0)
    assert obs["pixels"]["front"].shape == (48, 64, 3) and obs["pixels"]["front"].dtype == np.uint8
    assert env.render().shape == (48, 64, 3)
    env.close()
