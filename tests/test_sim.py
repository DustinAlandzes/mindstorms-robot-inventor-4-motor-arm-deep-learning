import ast
import functools
import json
import re
import struct
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest

import sim  # registers LegoArm4Motor-v0
from sim import teleop_mapping as tm
from sim import lego_arm_env as lae
from sim.lego_arm_env import MOTOR_HIGH, MOTOR_LOW, to_lerobot_observation
from sim.record_demos import main as record_main
from sim.scripted_expert import ScriptedExpert

ROOT = Path(__file__).resolve().parents[1]
GYRO = (ROOT / "gyro" / "gyro.py").read_text()
INFO_PATH = ROOT / "outputs" / "lego_block_dataset_v2" / "meta" / "info.json"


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


def _norm(text):
    return re.sub(r"\s+", "", text)


def test_mapping_constants_match_gyro_py():
    g = _norm(GYRO)
    assert tm.DEFAULT_SPEED == gyro_const("DEFAULT_SPEED")
    assert tm.DEFAULT_ACCELERATION == gyro_const("DEFAULT_ACCELERATION")
    assert tm.UPDATE_INTERVAL_MS == gyro_const("UPDATE_INTERVAL_MS")
    assert _norm(f"clamp(hub.imu.heading(), -{tm.YAW_LIMIT}, {tm.YAW_LIMIT})") in g
    assert _norm(f"set_target(motor_b, yaw * {tm.TURNTABLE_GAIN})") in g
    assert _norm(f"clamp(pitch, {tm.PITCH_MIN}, {tm.PITCH_MAX}) * {tm.LIFT_GAIN}") in g
    assert _norm(f"clamp(roll_angle / {tm.ROLL_SCALE}, -1, 1)") in g
    assert _norm(f"roll * abs(roll) * {tm.WRIST_GAIN}") in g
    assert _norm(f"reflection * {tm.CLAW_SCALE} - {-tm.CLAW_OFFSET}") in g
    assert _norm(f"nearest_wrapped_target(motor_f, {tm.CLAW_INIT_ANGLE})") in g


def test_nearest_wrapped_target_matches_gyro_py():
    import ast

    fn = next(
        n
        for n in ast.parse(GYRO).body
        if isinstance(n, ast.FunctionDef) and n.name == "nearest_wrapped_target"
    )
    ns = {"Motor": object}
    exec(compile(ast.Module([fn], []), "gyro.py", "exec"), ns)

    class FakeMotor:
        def __init__(self, angle):
            self._angle = angle

        def angle(self):
            return self._angle

    for current in (-400, -50, 0, 310, 380, 700):
        for target in (-50, 0, 20, 179, 310, 500):
            assert tm.nearest_wrapped_target(current, target) == pytest.approx(
                ns["nearest_wrapped_target"](FakeMotor(current), target)
            )


def test_compute_target_packet_matches_mapping():
    """Run gyro.compute_target_packet against fake hub objects and compare with teleop_mapping."""
    tree = ast.parse(GYRO)
    clamp = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "clamp")
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "compute_target_packet")

    class Imu:
        def __init__(self, yaw, pitch, roll):
            self.vals = (yaw, pitch, roll)

        def heading(self):
            return self.vals[0]

        def tilt(self):
            return self.vals[1], self.vals[2]

    class Hub:
        def __init__(self, *vals):
            self.imu = Imu(*vals)

    class Sensor:
        def __init__(self, reflection):
            self._r = reflection

        def reflection(self):
            return self._r

    ns = {"ustruct": struct}
    exec(compile(ast.Module([clamp, fn], []), "gyro.py", "exec"), ns)
    for yaw, pitch, roll, refl in [(30, 10, 45, 100), (-200, -90, 500, 0), (12.5, 33, -20, 37), (0, 0, 0, 50)]:
        ns["hub"] = Hub(yaw, pitch, roll)
        ns["colorsensor_c"] = Sensor(refl)
        packet = ns["compute_target_packet"]()
        assert len(packet) == 16
        got = struct.unpack("!ffff", packet)
        want = tm.hand_to_motor_targets(yaw, pitch, roll, refl)
        assert np.allclose(got, want, atol=1e-3), (got, want)


def test_compute_target_packet_formulas_present():
    g = _norm(GYRO)
    assert _norm(f"target_base = yaw * {tm.TURNTABLE_GAIN}") in g
    assert _norm(f"target_shoulder = clamp(pitch, {tm.PITCH_MIN}, {tm.PITCH_MAX}) * {tm.LIFT_GAIN}") in g
    assert _norm(f"target_wrist = roll_fraction * abs(roll_fraction) * {tm.WRIST_GAIN}") in g
    assert _norm(f"target_claw = reflection * {tm.CLAW_SCALE} - {-tm.CLAW_OFFSET}") in g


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


# --- real LeRobot schema -------------------------------------------------------
def make_real(**kw):
    return gym.make("LegoArm4Motor-lerobot-v0", **kw)


@pytest.mark.skipif(not INFO_PATH.exists(), reason="real dataset info.json not present")
def test_sim_features_equal_real_info_json():
    real = json.loads(INFO_PATH.read_text())["features"]
    sim_features = lae.lerobot_features()
    for key, feat in sim_features.items():
        assert feat["dtype"] == real[key]["dtype"], key
        assert list(feat["shape"]) == real[key]["shape"], key
        assert feat["names"] == real[key]["names"], key
    assert lae.FPS == json.loads(INFO_PATH.read_text())["fps"]
    assert lae.ROBOT_TYPE == json.loads(INFO_PATH.read_text())["robot_type"]


def test_real_schema_constants_and_space():
    assert lae.ACTION_NAMES == ("base_pan.pos", "shoulder_tilt.pos", "wrist_roll.pos", "gripper.pos")
    assert lae.FPS == 30
    env = make_real()
    base = env.unwrapped
    assert base.control_dt == pytest.approx(1 / 30)
    assert env.action_space.shape == (4,) and env.action_space.dtype == np.float32
    space = env.observation_space
    assert set(space.spaces) == {"observation.state", "observation.images.front"}
    assert space["observation.state"].shape == (4,) and space["observation.state"].dtype == np.float32
    img = space["observation.images.front"]
    assert img.shape == (480, 640, 3) and img.dtype == np.uint8
    assert env.metadata["render_fps"] == 30
    small = make_real(observation_width=64, observation_height=48).observation_space
    assert small["observation.images.front"].shape == (48, 64, 3)


def test_real_schema_state_obs_without_gl():
    env = gym.make("LegoArm4Motor-lerobot-v0", obs_type="state")
    obs, _ = env.reset(seed=0)
    assert obs["observation.state"].shape == (4,) and obs["observation.state"].dtype == np.float32
    assert np.array_equal(obs["observation.state"], np.round(obs["observation.state"]))  # integer degrees
    obs, *_ = env.step(env.action_space.sample())
    assert env.observation_space.contains(obs)


def test_hub_rate_holds_actions():
    # At 30 fps and a 20 Hz hub, 1 of every 3 control steps repeats the previous hub action.
    env = make_real(obs_type="state").unwrapped
    env.action_latency_steps = 0
    env.reset(seed=0)
    held = []
    rng = np.random.default_rng(0)
    prev = None
    for _ in range(30):
        env.step(rng.uniform(MOTOR_LOW, MOTOR_HIGH).astype(np.float32))
        target = env._target.copy()
        held.append(prev is not None and np.array_equal(target, prev))
        prev = target
    assert sum(held) == 10
    free = make()
    free.reset(seed=0)
    assert free.unwrapped.hub_rate_hz is None


def test_action_latency_default_matches_real_lag():
    env = make_real(obs_type="state")
    assert env.unwrapped.action_latency_steps == lae.REAL_ACTION_LATENCY_STEPS == 3
    assert env.unwrapped.hub_rate_hz == 20.0


def test_v0_defaults_unchanged():
    env = make().unwrapped
    assert env.control_dt == pytest.approx(0.05)
    assert env.schema == "default" and env.hub_rate_hz is None and not env.quantize_state


def test_record_demos_real_schema(tmp_path):
    assert record_main(["--episodes", "1", "--out", str(tmp_path)]) == 0
    meta = json.loads((tmp_path / "meta.json").read_text())
    assert meta["fps"] == 30 and meta["robot_type"] == "4_motor_lego_arm"
    assert meta["action_names"] == list(lae.ACTION_NAMES) == meta["state_names"]
    assert meta["task"] == lae.TASK
    with np.load(next(tmp_path.glob("episode_*.npz"))) as ep:
        n = len(ep["action"])
        assert ep["action"].shape == (n, 4) and ep["action"].dtype == np.float32
        assert ep["observation.state"].shape == (n, 4) and ep["observation.state"].dtype == np.float32
        assert ep["timestamp"][1] == pytest.approx(1 / 30)


def test_record_demos_default_schema(tmp_path):
    assert record_main(["--episodes", "1", "--out", str(tmp_path), "--schema", "default"]) == 0
    meta = json.loads((tmp_path / "meta.json").read_text())
    assert meta["fps"] == 20 and meta["action_names"] == list(tm.ACTION_NAMES)


@functools.lru_cache(maxsize=1)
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


@pytest.mark.skipif(not _gl_available(), reason="offscreen GL unavailable (try MUJOCO_GL=egl or osmesa)")
def test_real_schema_rendering_default_size():
    env = make_real()
    obs, _ = env.reset(seed=0)
    assert obs["observation.images.front"].shape == (480, 640, 3)
    assert obs["observation.images.front"].dtype == np.uint8
    assert obs["observation.state"].shape == (4,) and obs["observation.state"].dtype == np.float32
    assert env.observation_space.contains(obs)
    env.close()


def test_sim_effective_lag_is_near_measured_real_lag():
    """A step in the base target should show up in the state about 3 to 4 frames later."""
    env = gym.make("LegoArm4Motor-lerobot-v0", obs_type="state")
    env.reset(seed=0)
    hold = np.zeros(4, dtype=np.float32)
    hold[3] = -50.0
    for _ in range(5):
        env.step(hold)
    step_action = hold.copy()
    step_action[0] = 30.0
    first_move = None
    for t in range(1, 15):
        obs, *_ = env.step(step_action)
        if first_move is None and abs(float(obs["observation.state"][0])) >= 1.0:
            first_move = t
    assert first_move is not None
    # Measured: mean |action - state| is smallest at 3 to 4 frames. The first visible
    # movement is expected a little before that, once the latency and hub hold have passed.
    assert 2 <= first_move <= 7, first_move
