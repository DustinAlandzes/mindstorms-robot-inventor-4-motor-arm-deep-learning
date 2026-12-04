# LEGO 4-motor arm simulation

MuJoCo + Gymnasium model of the [51515 4-motor arm](https://www.onekitprojects.com/51515/4-motor-arm),
following the [LeRobot simulation](https://huggingface.co/docs/lerobot/en/simulation) conventions
(dict observations, `agent_pos` float32, HWC uint8 images, `observation.state` /
`observation.images.<cam>` after `to_lerobot_observation`).

This is separate from the hub code in `gyro/`, which only runs on the Pybricks hub.

## Install

```sh
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-sim.txt   # do not use requirements.txt (macOS-only freeze)
python -m pytest tests -q
```

Rendering needs offscreen GL. Set `MUJOCO_GL=egl` or `osmesa` on headless machines. State-only
use and all tests except `test_rendering` work without GL.

## Use

```python
import gymnasium as gym, sim
env = gym.make("LegoArm4Motor-v0", obs_type="state")   # or "pixels_agent_pos", "pixels"
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
```

- Action: 4 absolute motor targets in degrees `[turntable B, lift A, wrist D, claw F]`, clipped to
  `[-270,-150,-180,-50]..[270,60,180,20]` (the ranges reachable through `gyro.py`).
- Control rate 20 Hz (50 ms, `UPDATE_INTERVAL_MS`). Each motor emulates `run_target` with 1000 deg/s and 800 deg/s^2.
- `agent_pos` is the measured angle from the simulated joints, so it can lag the command and the claw stalls on the block.
- Options: `action_latency_steps`, `angle_noise_std` (deg), `observation_width/height`, `render_mode="rgb_array"`.
- Task: pick the block (random position on an arc, seed controlled) and put it on the red zone with the claw released.
  Reward is dense (reach, lift, distance to target) plus 10 on success.

## Scripted expert and demos

```sh
python -m sim.record_demos --episodes 2 --out /tmp/demos            # state only
python -m sim.record_demos --episodes 2 --out /tmp/demos --images   # needs GL
python -m sim.record_demos --episodes 50 --lerobot-repo-id me/lego_arm_sim  # needs lerobot (export path is untested)
```

The expert (`sim/scripted_expert.py`) picks hand poses (yaw, pitch, roll, reflection) and converts them with
`sim/teleop_mapping.py`, a pure-python port of `gyro/gyro.py`. `tests/test_sim.py` parses `gyro.py` so
the port cannot drift silently.

Limits:

- The LeRobotDataset export (`export_lerobot`) is experimental. It was never run, the import path and `create` signature vary by lerobot version, it drops `environment_state`, and it will fail if the output directory already exists. Pin a lerobot version and test before relying on it.
- Camera and pixel paths (`--images`, `pixels*` observations) had no passing run where this was written (no offscreen GL). Run `MUJOCO_GL=egl pytest tests/test_sim.py -k rendering` first.
- The expert always passes roll 0, so the wrist action is constant (0) in every demo. Policies trained on them show nothing about wrist control. Block placement is also narrow and the expert is unimodal.

## Modelling assumptions

The build instructions give no CAD data, so these are estimates:

| Item | Assumption |
| --- | --- |
| Turntable | 3:1 reduction. Table angle = motor B / 3, +-90 deg (matches the `yaw * -3` mapping and the +-90 yaw clamp). |
| Lift | 3:1. Shoulder joint = motor A / 3, elevation = -joint, so pitch -20..50 deg maps to elevation -20..50 deg. |
| Wrist | 1:1, +-180 deg roll of the gripper about the arm axis. |
| Claw | Motor F -50 (open) .. 20 (closed) deg, mapped linearly to 0..25 mm per-finger travel. The code wraps this range with `nearest_wrapped_target`, the sim uses it unwrapped. Open/closed direction is a guess. On hardware, `initialize_arm()` leaves the claw near 310..380, so subtract 360 from real claw angles before mixing with sim data. |
| Geometry | Shoulder 0.12 m above table, upper arm 0.22 m, gripper centre 0.28 m from shoulder. Block 30x30x40 mm, 20 g. |
| Compliance | Position actuators with finite gain, joint damping and armature stand in for LEGO backlash and flex. Not fitted to hardware. |
| Zero pose | Arm horizontal, as the build guide requires at the motor zero positions. |
| Color sensor C | Not a joint. It is the claw command input, represented by `reflection` in the mapping. |
