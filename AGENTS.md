# AGENTS.md

## Project

- This repo contains a Pybricks Python port of a Mindstorms Robot Inventor 4-motor arm controller, plus a LeRobot data collection, training and rollout pipeline built on top of it.
- The main program is `gyro/gyro.py`. It drives the arm locally from the hub IMU and color sensor, and also streams `O` (measured joint angles) and `A` (commanded targets) 17-byte packets (`b"A"`/`b"O"` + 4 big-endian float32) on stdout after printing `stream_start`.
- `gyro/hub_receiver.py` is the rollout-side hub program. It reads 16-byte target packets from stdin, moves the motors, and streams `O` packets back.
- `lerobot_robot_4_motor_lego_arm/` (robot `4_motor_lego_arm`) and `lerobot_teleoperator_lego/` (teleop `lego_teleop`) are the LeRobot plugins. They talk to the hub over Pybricks BLE.
- `record.sh`, `train.sh`, `rollout.sh` run `lerobot-record`, `lerobot-train` and `lerobot-rollout`. The existing recorded data is in `outputs/lego_block_dataset_v2` (10 episodes, 30 fps). `record.sh` now writes new recordings to `outputs/lego_block_dataset_v3`.
- `scripts/analyze_dataset.py` prints the dataset statistics quoted in `docs/WHY_IT_FAILED.md`.
- `pipeline_config.zsh` holds `LEGO_FPS` (default 20), the shared control rate sourced by `record.sh` (`--dataset.fps`) and `rollout.sh` (`--fps`). Keep it equal to the fps the training dataset was recorded at and below the hub loop rate (`UPDATE_INTERVAL_MS` in `gyro/gyro.py`).
- `gyro/hub_diagnostics.py` is a short hardware diagnostics script for checking hub state, IMU, motors, and the color sensor.
- `test.py` is a minimal known-good BLE deployment test.

## Environment

- Python is expected to run from the local virtual environment: `.venv`.
- Validate Python syntax with:

```zsh
source .venv/bin/activate && python -m py_compile gyro/gyro.py gyro/hub_receiver.py gyro/hub_diagnostics.py
```

## Run Commands

- Preferred development launcher from the repo root:

```zsh
./run_gyro.sh
```

- Direct run command:

```zsh
source .venv/bin/activate && pybricksdev run ble --stay-connected --name "Pybricks Hub" gyro/gyro.py
```

- Diagnostics command:

```zsh
cd gyro
pybricksdev run ble --name "Pybricks Hub" hub_diagnostics.py
```

## Known BLE Quirk

- On macOS, the first BLE connection attempt may fail with `bleak.exc.BleakError: disconnected` before the script is uploaded.
- This is not caused by `gyro/gyro.py`; it happens during CoreBluetooth service discovery.
- `run_gyro.sh` works around this by retrying the first failed connection once.
- If BLE is flaky, an immediate retry is usually more useful than changing the robot code.

## Current Robot Behavior

- Port A is the lift motor and is intentionally initialized with `Direction.COUNTERCLOCKWISE`.
- The lift mapping currently uses `clamp(pitch, -20, 50) * -3`.
- The turntable uses yaw limited to `[-90, 90]` and maps to motor B with `yaw * -3`.
- The wrist uses a nonlinear roll response: `roll * abs(roll) * 180` on motor D.
- The claw uses the color sensor reflection reading on port C and maps it to motor F.
- The program stops cleanly when the hub Bluetooth button is pressed.

## Motion Tuning Notes

- Continuous control works better with `motor.run_target(..., wait=False)` than `track_target()` for this project.
- Removing `round()` from target updates reduced quantization jitter.
- The control loop reads heading, tilt, and reflection once per cycle before updating all motors.
- Hardware feel still needs real-robot validation; `py_compile` only checks syntax.

## Useful Troubleshooting

- If the robot behavior seems wrong, first confirm the hub is healthy with `gyro/hub_diagnostics.py`.
- The last known-good diagnostics output showed:
  - `reset_reason: 0`
  - `imu_ready: True`
  - motors and color sensor responding normally
- If a run appears stuck during startup, check whether the controller is actually flat enough for IMU calibration.
- If redeploys are awkward, avoid `--no-wait` during normal iteration because it leaves the control loop running on the hub.

## Review Follow-up

- One remaining review concern is that startup waits in `initialize_arm()` do not currently have a dedicated abort path.
- Do not add an automatic timeout casually; that could bypass IMU calibration and make control behavior worse.
- If this area is changed later, prefer a manual abort path during startup over an auto-continue timeout.

## Simulation

- `sim/` is a MuJoCo + Gymnasium model of the arm (`LegoArm4Motor-v0`). It is separate from the hub code and never imports `pybricks`.
- `LegoArm4Motor-lerobot-v0` matches the real dataset schema (`outputs/lego_block_dataset_v2/meta/info.json`): 30 fps, `observation.state` (4,), `observation.images.front` (480, 640, 3), names `base_pan.pos, shoulder_tilt.pos, wrist_roll.pos, gripper.pos`. It also emulates the 20 Hz hub update rate and a 3 step action latency. `sim.record_demos` writes this schema by default. Keep `sim/lego_arm_env.py` constants in sync with `info.json` (`tests/test_sim.py` checks it).
- `sim/teleop_mapping.py` mirrors the mapping in `gyro/gyro.py`. If you change the mapping constants in `gyro.py`, update it; `tests/test_sim.py` fails on drift.
- Install with `pip install -r requirements-sim.txt` (not `requirements.txt`, which is a macOS-only freeze).
- Tests: `source .venv/bin/activate && python -m pytest -q` (`pytest.ini` limits collection to `tests/`). The plugin tests in `lerobot_robot_4_motor_lego_arm/tests` and `lerobot_teleoperator_lego/tests` need `lerobot` installed; run them explicitly, for example `python -m pytest lerobot_teleoperator_lego/tests`. Rendering tests skip without offscreen GL (`MUJOCO_GL=egl` or `osmesa`).
- Record scripted demos: `python -m sim.record_demos --episodes 2 --out outputs/demos`.
- See `sim/README.md` for assumptions and `docs/WHY_IT_FAILED.md` for the failure analysis.


## Arm Control Notes (measured on hardware)

### Setup that works
- Camera: laptop webcam (OpenCV index 0, 1280x720) tilted down so the whole robot and all three teal stands are in view, arm facing the camera. The earlier low side view hid depth and made grasping fail.
- The hub plus color sensor on the left is the handheld controller lying on the table; it does not move with the arm. The arm is the assembly on the turntable.
- `scripts/arm_daemon.py` holds one BLE connection and a live camera stream, so the arm is not re-homed between commands. Start it with `.venv/bin/python scripts/arm_daemon.py &`, then send `echo "move base=78 shoulder=-50" > /tmp/arm_cmd`. Results land in `/tmp/arm_state.json`. Commands: `move`, `rel`, `home`, `snap <path>`, `quit`. `ARM_TIMEOUT_S` sets the per-move wait.
- Work in small steps and check a camera crop after each move.

### Joints
- Shoulder (A): -150 is fully raised and leaning back away from the stands. Moving toward 0 swings the claw forward and down over the stands. Block height on a stand is about shoulder -44 to -50.
- Base (B): rotates the turntable. Large moves are needed: the stands are about 90 deg apart. It often stops 3-6 deg short.
- Wrist (D): roll around the arm axis. Keep it at 0 for grasping.
- Claw (F): positive closes (hard stop +21), negative opens (about -201 fully open). Use -150 to open wide, 20 to close. A held block makes the close stall around +10 (`reached: False`); closing all the way to about +15 means nothing was grabbed. Hub and CLI limits are (-170, 21).

### Stand positions (base angle, wrist 0)
- `STANDS` in `scripts/pick_place.py`: right 90, front -14 (the "middle" stand), left -118. These are commanded values; the base stops a few degrees short, so they sit slightly past the stand.
- Image x/y of the block's yellow top when centered on each stand: `STAND_X` / `STAND_Y` (right 981/374, front 718/455, left 412/405). Valid only for the current camera position.
- Don't "fix" the undershoot with exact base positioning: grasps are tuned to where the base actually stops, and exact positioning shifted every grasp by 3-5 deg and knocked the block off.

### Pick and place that worked (right stand to front stand)
1. `move shoulder=-95`, `move gripper=-150` (raise, open wide).
2. `move base=78` (over the right stand), then lower in steps: `shoulder=-70`, `-58`, `-50`. The shoulder stops near -50 when the lower jaw rests on the base frame; that is fine.
3. `move gripper=20`. Success is the gripper stalling near +10 (`reached: False`).
4. `move shoulder=-62`, then `-90` to lift. Confirm in the camera that the block left the stand.
5. `move base=-11` (carry over the front stand), then lower: `shoulder=-65`, `-55`, `-48` until the block sits on the teal top.
6. `move gripper=-120` (release), then `move shoulder=-95` and confirm the block stays on the stand.
- Approach from above (shoulder about -90 or higher) before rotating the base, otherwise the jaws sweep the block off the stand.

### Scripted controller, recording and policies
- `scripts/pick_place.py SRC DST` (or `--cycle front left right --rounds N`) runs the scripted pick/place: camera-corrected pick angle, slow final descent, gripper-stall grasp check, slow carry, camera alignment (`block_vision.py`) before release. About 8-11 s per transfer.
- `scripts/record_batches.sh START BATCHES [PER]` records instruction-labeled LeRobot episodes in batches (each batch is finalized). Stop between episodes with `touch /tmp/stop_recording`; never kill the recorder mid-save, it corrupts the dataset parquet files.
- Datasets (private on Hugging Face, user `f0000`): `lego_pick_place_instruct` (60 episodes), `lego_pick_place_instruct_v2` (108: 60 + 48 random-start). Models: `f0000/lego_pick_place_smolvla` (`checkpoints/008000`, `checkpoints/v2_006000`).
- Run a policy: `.venv/bin/python scripts/run_policy.py outputs/smolvla_hf/checkpoints/v2_006000 --task "Put the block on the middle stand." --assist --start-over-block`. `--start-over-block` is required (the policy learned that the arm starts above the block); `--assist` centers the block with the camera before release. "middle"/"center" map to "front".
- Training runs on Colab (A100 via the `colab-other-mcp` tools): fine-tune `lerobot/smolvla_base` with `--rename_map` front->camera1 and `--policy.empty_cameras=2`. Upload checkpoints from the runtime as they appear; runtimes can disappear.
