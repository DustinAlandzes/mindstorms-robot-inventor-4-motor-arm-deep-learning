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
- Control rate 20 Hz (50 ms, `UPDATE_INTERVAL_MS`) for `LegoArm4Motor-v0`, 30 Hz for the lerobot id. Each motor emulates `run_target` with 1000 deg/s and 800 deg/s^2.
- `agent_pos` is the measured angle from the simulated joints, so it can lag the command and the claw stalls on the block.
- Options: `action_latency_steps`, `angle_noise_std` (deg), `observation_width/height`, `render_mode="rgb_array"`, `schema`, `hub_rate_hz`, `quantize_state`, `control_dt`.
- Task: pick the block (random position on an arc, seed controlled) and put it on the red zone with the claw released.
  Reward is dense (reach, lift, distance to target) plus 10 on success.

## Same policy config in sim and real

`LegoArm4Motor-lerobot-v0` (or `schema="lerobot_real"`) mirrors `outputs/lego_block_dataset_v2/meta/info.json`:

| Item | Value |
| --- | --- |
| fps / `control_dt` | 30 / 1/30 s |
| `action` | float32 (4,) `base_pan.pos, shoulder_tilt.pos, wrist_roll.pos, gripper.pos` (motors B, A, D, F, motor degrees) |
| `observation.state` | float32 (4,), same names, integer degrees (`quantize_state=True`, like `motor.angle()`) |
| `observation.images.front` | uint8 (480, 640, 3), HWC |
| robot_type / task | `4_motor_lego_arm` / `Pick up the LEGO block and place it in the target area.` |

`sim.lego_arm_env` exports `ACTION_NAMES`, `FPS`, `TASK` and `lerobot_features(height, width)`, which equals the `info.json` features for these keys (`tests/test_sim.py` checks it when the dataset is present).

Timing options, all on by default in the lerobot id:

- `hub_rate_hz=20`: the real hub updates targets every 50 ms (`gyro.py` `UPDATE_INTERVAL_MS`), so at 30 fps one control step in three repeats the previous action (the data shows 34.8% identical consecutive action rows).
- `action_latency_steps=3`: the measured state follows the action by 3 to 4 frames (`scripts/analyze_dataset.py`).
- `quantize_state=True`: integer-degree state.

Rollout fps must equal the training fps. `rollout.sh` defaults to `ROLLOUT_FPS=15`, which is half of 30 and is one of the failure causes in `docs/WHY_IT_FAILED.md`.

```python
import gymnasium as gym, sim
env = gym.make("LegoArm4Motor-lerobot-v0")                       # needs offscreen GL for the image
env = gym.make("LegoArm4Motor-lerobot-v0", observation_width=128, observation_height=96)  # smaller, for quick runs
```

Train on sim demos with the same config as real (untested here, lerobot is not installed):

```sh
python -m sim.record_demos --episodes 50 --images --out outputs/sim_demos --lerobot-repo-id local/lego_arm_sim
lerobot-train --dataset.repo_id=local/lego_arm_sim --dataset.root=outputs/sim_demos/lerobot \
  --policy.type=diffusion --steps=100000 --batch_size=8 --output_dir=outputs/train/sim_diffusion
```

Gym env config sketch following the [LeRobot simulation guide](https://huggingface.co/docs/lerobot/en/simulation) (untested, the `EnvConfig` API varies by lerobot version):

```python
from dataclasses import dataclass
from lerobot.envs.configs import EnvConfig

@EnvConfig.register_subclass("lego_arm_4_motor")
@dataclass
class LegoArmEnv(EnvConfig):
    task: str = "LegoArm4Motor-lerobot-v0"
    fps: int = 30
    # features / features_map: action -> "action", observation.state -> "observation.state",
    # observation.images.front -> "observation.images.front"; see the guide for the exact fields.

    @property
    def gym_kwargs(self) -> dict:
        return {"obs_type": "pixels_agent_pos"}
```

Known gaps: the arm geometry and gear ratios are assumed (see below), the sim camera pose is not calibrated to the real webcam, the scripted expert always uses wrist roll 0 and a binary claw, and sim episodes (about 175 steps) are shorter than real ones (255 to 357).

## Scripted expert and demos

```sh
python -m sim.record_demos --episodes 2 --out /tmp/demos            # state only, real schema (30 fps, real names)
python -m sim.record_demos --episodes 2 --out /tmp/demos --schema default  # old 20 Hz layout
python -m sim.record_demos --episodes 2 --out /tmp/demos --images   # needs GL
python -m sim.record_demos --episodes 50 --lerobot-repo-id me/lego_arm_sim  # needs lerobot (export path is untested)
```

The expert (`sim/scripted_expert.py`) picks hand poses (yaw, pitch, roll, reflection) and converts them with
`sim/teleop_mapping.py`, a pure-python port of `gyro/gyro.py`. `tests/test_sim.py` parses `gyro.py` so
the port cannot drift silently.

Limits:

- The LeRobotDataset export (`export_lerobot`) is experimental. It was never run, the import path and `create` signature vary by lerobot version, it drops `environment_state`, and it will fail if the output directory already exists. Pin a lerobot version and test before relying on it.
- Camera and pixel paths (`--images`, `pixels*` observations) had no passing run where this was written (no offscreen GL). Run `MUJOCO_GL=egl pytest tests/test_sim.py -k rendering` first.
- The gripper has no stall. The modeled claw angle follows the commanded target (up to 20) even when the fingers touch the block, while the real state tops out near 13 when gripping. A policy trained in sim therefore never sees the permanent gripper action-state gap described in `docs/WHY_IT_FAILED.md` section E.
- The expert always passes roll 0, so the wrist action is constant (0) in every demo. Policies trained on them show nothing about wrist control. Block placement is also narrow and the expert is unimodal.

## Modelling assumptions

The build instructions give no CAD data, so these are estimates:

| Item | Assumption |
| --- | --- |
| Turntable | 3:1 reduction. Table angle = motor B / 3, +-90 deg (matches the `yaw * -3` mapping and the +-90 yaw clamp). |
| Lift | 3:1. Shoulder joint = motor A / 3, elevation = -joint, so pitch -20..50 deg maps to elevation -20..50 deg. |
| Wrist | 1:1, +-180 deg roll of the gripper about the arm axis. |
| Claw | Motor F -50 (open) .. 20 (closed) deg, mapped linearly to 0..25 mm per-finger travel. The code wraps this range with `nearest_wrapped_target`, the sim uses it unwrapped. Open/closed direction is a guess. The real recordings store `wrap_angle(motor_f.angle())` (`gyro.py` `stream_observation_packet`), which lies in the same -50..20 frame as the sim claw, so no offset is needed. |
| Geometry | Shoulder 0.12 m above table, upper arm 0.22 m, gripper centre 0.28 m from shoulder. Block 30x30x40 mm, 20 g. |
| Compliance | Position actuators with finite gain, joint damping and armature stand in for LEGO backlash and flex. Not fitted to hardware. |
| Zero pose | Arm horizontal, as the build guide requires at the motor zero positions. |
| Color sensor C | Not a joint. It is the claw command input, represented by `reflection` in the mapping. |
