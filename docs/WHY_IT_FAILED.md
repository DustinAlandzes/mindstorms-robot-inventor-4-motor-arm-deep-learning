# Why the project failed

Goal: control a LEGO Robot Inventor 4-motor arm with a diffusion policy or flow matching.

The repo does contain a full pipeline: hub teleop and streaming (`gyro/gyro.py`), a hub receiver for policy rollout (`gyro/hub_receiver.py`), two LeRobot plugins (`lerobot_robot_4_motor_lego_arm/`, `lerobot_teleoperator_lego/`), a front camera, a recorded dataset (`outputs/lego_block_dataset_v2`), and `record.sh`, `train.sh`, `rollout.sh`. The failure is in how that pipeline was used, not in a missing piece.

Short answer, most likely cause first:

1. If `train.sh` was run with its defaults, the policy is ACT (not diffusion or flow matching) trained for 0.66 epochs. No training output is in the repo, so this is inferred from the script defaults (see A).
2. The dataset is 10 episodes.
3. Record, train and rollout run at different rates and through different hub programs.
4. The action labels are a lagged teleop signal with a near-binary gripper and an unused wrist.

"Measured" below means computed from the dataset by `scripts/analyze_dataset.py` or read from a file. "Inference" means a reasoned guess I could not test without the hardware.

Reproduce the numbers: `../analysis_venv/bin/python scripts/analyze_dataset.py` (needs pandas and pyarrow).

## A. Training was probably a smoke test, and it was probably ACT (inferred from `train.sh` defaults)

No checkpoint, log or `outputs/train` directory exists in the repo, so I cannot confirm what command was actually run. Everything below holds only if `train.sh` ran with no environment overrides. The `_smoke` job name makes that the most likely case. If you ran something else, send me the command or the wandb log and this section should be corrected.


- What `train.sh` does by default (read from the file): `POLICY_TYPE=act`, `TRAIN_STEPS=500`, `BATCH_SIZE=4`, output dir suffix `_smoke`, job name `lego_act_smoke_10ep_v2`.
- 500 steps x batch 4 = 2000 samples = 0.66 epoch of the 3037 frames. The policy saw each frame less than once on average.
- `SAVE_FREQ=0`, `EVAL_SPLIT=0.0`, `EVAL_STEPS=0`: no validation split and no periodic checkpoints. There was no way to see overfitting or underfitting.
- ACT in LeRobot is normally trained for tens of thousands of steps. From memory, the LeRobot default is 100k steps at batch size 8 and ACT `chunk_size=100`. I could not check these against a pinned version because `lerobot` is not installed in `.venv`; verify them against the version you use.
- Under the default run, the diffusion or flow matching policy requested in the goal was never trained. Nothing in the repo shows `POLICY_TYPE` set to `diffusion` (or a flow matching policy such as `pi0`/`smolvla`). Any conclusion about those methods is untested.
- **Fix:** train at least 50k to 100k steps with `TRAIN_STEPS=100000 BATCH_SIZE=8 SAVE_FREQ=10000`, hold out 1 to 2 episodes (`EVAL_SPLIT`; `train.sh` forwards it as `--dataset.eval_split` together with `--eval_steps`, flags I could not confirm exist in your lerobot version), and plot the loss. Then try `POLICY_TYPE=diffusion`.

## B. Too little data (measured)

- `meta/info.json`: 10 episodes, 3037 frames, 30 fps, 1 task, 1 camera (`front`, 640x480, AV1).
- Episode lengths are 255 to 357 frames (8.5 s to 11.9 s). Mean about 304.
- LeRobot guidance for a single task is on the order of 50 or more episodes, with deliberate variation in object position.
- Nothing in the repo records where the block was placed per episode, so variation cannot be checked. That is unknown, not measured.
- **Fix:** record 50+ episodes with the block at varied positions. Use the sim (`sim/`) to prototype the training loop first.

## C. Record, train and rollout use different rates (measured from scripts)

| Stage | Rate | Source |
| --- | --- | --- |
| Camera and dataset | 30 fps | `record.sh` (`fps: 30`), `info.json` `fps` |
| Hub teleop loop (`gyro.py`) | at most 20 Hz (`wait(UPDATE_INTERVAL_MS=50)`) | `gyro/gyro.py:10` and `:161` |
| Policy rollout | 15 Hz | `rollout.sh` `ROLLOUT_FPS=15` |

- The hub produces a new action at most every 50 ms, but the dataset samples at 30 Hz. In the data, 34.8% of consecutive action rows are identical. This is about what a 30 fps recorder sampling a 20 Hz signal produces (one repeat in three), so it comes mostly from this rate mismatch and is not a separate sign of a constant label, and 55.1% of consecutive state rows are identical (includes stationary periods).
- Rollout runs at half the training rate. With ACT's default `chunk_size=100`, one chunk covers 3.3 s of demonstration time but 6.7 s of wall time at 15 fps, so the arm moves at half speed and runs 100 steps open loop. `ROLLOUT_DURATION=15` is also longer than any demo (8.5 to 11.9 s).
- **Fix:** run rollout at the dataset fps (`ROLLOUT_FPS=30`), and stream hub state at a rate at or above the control rate. Shorten the action chunk (for example 20 to 30 steps) so the policy re-plans.

## D. Different hub program and dynamics at record vs rollout (measured from scripts, effect inferred)

- `record.sh` uses the robot default `program_path=gyro/gyro.py` with `command_mode=observe_only` (`config_four_motor_lego_arm.py`). The hub drives the arm itself from the IMU at 20 Hz using `run_target`, and the PC only records.
- `rollout.sh` uses `gyro/hub_receiver.py` with `command_mode=packet_write`. That program blocks on a 16-byte read, applies targets, streams state, and does `wait(20)`. Its cadence and latency depend on the BLE link and the PC loop.
- Measured lag: mean |action[t] - state[t+lag]| is smallest at lag 4 for base_pan (2.24 vs 4.66 at lag 0) and lag 3 to 4 for shoulder_tilt (2.37 at lag 3, 2.38 at lag 4, vs 3.70 at lag 0). That is roughly 100 to 130 ms between the teleop target and the measured joint.
- Inference: the demonstrations contain that lag from the teleop loop. Under rollout the lag is different (BLE round trip plus the policy), so the learned state-to-action relation does not hold exactly.
- **Fix:** record with the same hub program and command path used at rollout, or measure and match the latency. The sim exposes `action_latency_steps` for this.

## E. The action labels are weak (measured)

- Action is a teleop target (hand pose mapped by `compute_target_packet`), not a measured pose. The target for the claw is `reflection * 0.7 - 50` from a color sensor reading.
- Gripper action is effectively binary: -50.0 in 2083 frames and 20.0 in 834 frames (96% of 3037), 38 unique values in total. Gripper state never exceeds 13.0. The mean |action - state| for the gripper is 8.94 and shrinks only slowly with lag (8.94 at lag 0 to 6.35 at lags 9 and 10, then rising again). It stays large at its best lag, so a gap remains. A plausible mechanism is the block stopping the fingers, but the data only shows that state is capped near 13 when the action is 20.
- `wrist_roll.pos` was effectively unused. Action std is 1.00 (range -0.21 to 6.88) and state std is 0.65 (range -1 to 3). The mean |action - state| of 1.01 is the same at every lag. The wrist state takes only the values -1 to 3 (counts: -1: 2, 0: 659, 1: 1840, 2: 503, 3: 33) and its correlation with the wrist action is -0.16, so neither signal follows the other. A constant offset, a deadband or a unit mismatch would all give this. I did not find which one. ACT normalizes each dimension by `stats.json` mean and std, so this joint is rescaled to unit variance and its small variation is amplified to look like signal (inference). `stats.json` action std: [43.31, 34.95, 1.00, 31.46].
- State values are integers (`motor.angle()`), so all of the state is quantized to 1 degree (checked: every value is an integer).
- **Fix:** drop the wrist from the action space (or give it a real range), and use a leader arm or a smoother gripper signal. Record the motor-space target, which is what is already stored.

## F. Frame and start pose vary across episodes (measured start poses, cause inferred)

- `initialize_arm()` in `gyro/gyro.py` drives B, A, D to 0 and then `reset_angle(0)`. There is no hard-stop homing, so "0" is wherever the arm happened to be.
- Measured episode start states (base, shoulder): ep0 (0, 0), ep1 (9, 0), ep4 (-12, 3), ep6 (-16, 0), ep9 (-9, 3). Base start ranges from -16 to 9 degrees. Episode end poses also vary a lot (shoulder from -58 to 0).
- The base action is `yaw * -3` where yaw is `hub.imu.heading()`, an integrated gyro value reset only at startup (`reset_heading(0)`). Inference: heading drifts over a session, so the same hand pose can map to a different base angle later.
- **Fix:** home against a mechanical stop, and re-zero the heading between episodes.

## G. Camera (measured from scripts, effect inferred)

- One fixed webcam through OpenCV (`backend=1200`, AVFoundation), 640x480, 30 fps. The camera pose and calibration are not recorded.
- `rollout.sh` has a camera preflight that silently switches to whatever width, height and fps the camera reports when the requested mode is not supported. A different resolution changes the policy input shape, and a different fps changes timing. The dataset is 480x640.
- The video is 3037 frames of AV1 at CRF 30. Inference: heavy compression is unlikely to be the main problem, but decoding AV1 needs `pyav` (`DATASET_VIDEO_BACKEND=pyav`).
- **Fix:** fail instead of falling back when the mode differs, and fix the camera mount.

## H. Risks I could not verify (inference)

- `lerobot_teleoperator_lego/shared_transport.py` (`_consume_packet_bytes`) parses a fixed 17-byte packet starting with `b"A"` or `b"O"`, with no checksum. Float32 payload bytes can equal 0x41 or 0x4F. After one dropped BLE byte the parser could stay out of sync. The code only discards bytes that are not `A` or `O`. I did not reproduce this.
- `echo_last_action_as_observation=True` (default in `config_four_motor_lego_arm.py`) makes `get_observation` return the last commanded action as `observation.state` until the first observation packet arrives (`four_motor_lego_arm.py:163`). That would leak the action into the state for early frames. Whether it affected recordings is unknown.

## Recommended path

1. Use the sim (`sim/`, `LegoArm4Motor-lerobot-v0`) to get a policy training loop working end to end with the same feature names and fps as the real dataset. Try `diffusion` there first.
2. Train for 50k+ steps with a held-out episode, and save checkpoints.
3. Record 50+ real episodes with one hub program and a fixed rate, then use the same fps for rollout.
4. Remove or fix the wrist dimension and the binary gripper before comparing policies.
