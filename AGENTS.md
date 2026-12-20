# AGENTS.md

## Project

A LEGO Mindstorms Robot Inventor 4-motor arm (Pybricks firmware) that moves a block between three
stands. A scripted, camera-guided controller records LeRobot datasets; a fine-tuned SmolVLA policy
follows instructions like "Put the block on the left stand."; a terminal chat app drives it.

- `gyro/`: hub programs (Pybricks MicroPython). `hub_receiver.py` is the one the PC scripts use:
  it reads 16-byte joint-target packets (4 big-endian float32) and streams `O` packets with the
  measured angles after `stream_start`. `gyro.py` is standalone handheld teleop (hub IMU and color
  sensor). `hub_diagnostics.py` and `jog_test.py` are hardware checks. See `gyro/README.md`.
- `lerobot_teleoperator_lego/`: the shared Pybricks BLE transport, the packet protocol, and the
  `lego_teleop` teleoperator. `lerobot_robot_4_motor_lego_arm/`: the `4_motor_lego_arm` robot.
- `scripts/`:
  - `pick_place.py`: scripted pick and place, stand calibration (`STANDS`, `STAND_X/Y`), `parse_stand`.
  - `block_vision.py`: finds the block's yellow top in a frame (OpenCV color threshold).
  - `record_scripted.py`, `record_batches.sh`: record instruction-labeled LeRobot episodes.
  - `robot_session.py`: one connection, policy and camera kept open; `move_to(stand)`.
  - `run_policy.py`: one instructed move from the command line. `robot_tui.py`: chat app.
  - `arm_daemon.py`: persistent connection for step-by-step manual moves. `arm_control.py`: one-shot CLI.
  - `async_chunks.py`: overlapped inference (off unless inference < half a chunk; see below).
  - `demo_video.py`: TUI + webcam side-by-side video.
- `docs/blog/`: blog post draft. `outputs/` (gitignored): datasets, checkpoints, videos, sessions.

## Environment

- macOS, Python 3.12 in `.venv`: `uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt`.
- Tests (no hardware):
  ```zsh
  .venv/bin/python -m unittest discover -s lerobot_robot_4_motor_lego_arm/tests
  .venv/bin/python -m unittest discover -s lerobot_teleoperator_lego/tests
  uv run --no-project --python .venv/bin/python --with pytest python -m pytest -q   # tests/
  ```
- `py_compile` and tests don't exercise hardware. Check robot changes with one real move.

## Running

```zsh
.venv/bin/python scripts/robot_tui.py                 # chat app (--demo: no hardware, --record DIR)
.venv/bin/python scripts/run_policy.py middle         # one move with the policy
.venv/bin/python scripts/pick_place.py front left     # scripted move (--cycle front left right --rounds N)
.venv/bin/python scripts/arm_daemon.py &              # then: echo "move base=90 shoulder=-50" > /tmp/arm_cmd
./run_gyro.sh                                         # handheld teleop (hub is the controller)
```

Before a run: hub on, room lit (the policy and the block detector need normal lighting), block on a stand.

## Hardware behavior

- BLE: the first connection on macOS often fails with `BleakError: disconnected` during service
  discovery; `connect_with_retry` retries once, and re-running usually works. `TimeoutError` means
  the hub isn't advertising: it's off, or a program is still running (green light: press the
  Bluetooth button once).
- Hub programs exit when the PC that started them disconnects, and the transport stops the program
  before disconnecting, so the hub stays reachable. Startup waits can be aborted with the
  Bluetooth button; don't add an auto-continue timeout (it would skip IMU calibration in `gyro.py`).
- Firmware: custom Pybricks v4.0.1 build with a 30-minute idle timeout (stock is 3). Stock and custom
  zips and `flash_when_dfu.sh` are in `~/pybricks-build`; DFU needs a USB cable/port that carries data.
- Joints (degrees): shoulder A, `Direction.COUNTERCLOCKWISE`, -150 fully raised, block height on a
  stand about -44 to -50. Base B: stands are ~100 deg apart and it stops 3-6 deg short. Wrist D: keep 0.
  Claw F: positive closes (hard stop +21), negative opens (about -201). A held block stalls the
  close around +10; reaching about +15 means nothing was grabbed. Hub/CLI limits (-170, 21).
- Startup pose (`DEFAULT_POSE`): shoulder raised to -95 first, then base and wrist 0, claw -50.
  Motor angles are not reset at startup.

## Calibration (current camera position only)

- Camera: laptop webcam, OpenCV index 0, 1280x720, looking down at the robot, arm facing the camera.
- `STANDS` (commanded base angle): right 90, front -14 (called "middle"), left -118. They sit past
  the stands because the base undershoots; grasps are tuned to that, so don't add exact positioning
  (it shifted grasps 3-5 deg and knocked the block off).
- `STAND_X/STAND_Y`: image position of the block's yellow top when centered on each stand.
- Approach from above (shoulder -90 or higher) before rotating, or the jaws sweep the block off.

## Data, training, policy

- Recording: `scripts/record_batches.sh START BATCHES [PER]` (finalizes each batch). Stop between
  episodes with `touch /tmp/stop_recording`; killing the recorder mid-save corrupts the parquet files.
- Private Hugging Face (user `f0000`): datasets `lego_pick_place_instruct` (60 episodes),
  `lego_pick_place_instruct_v2` (108: 60 + 48 random-start); model `lego_pick_place_smolvla`
  (`checkpoints/008000`, `checkpoints/v2_006000`, the default). Local copies in `outputs/`.
- Training (Colab A100 via the `colab-other-mcp` tools, ~1.5 steps/s at batch 64):
  `lerobot-train --policy.path=lerobot/smolvla_base --dataset.repo_id=... --dataset.root=... --dataset.video_backend=pyav --policy.device=cuda --policy.push_to_hub=false --policy.empty_cameras=2 --batch_size=64 --steps=8000 --save_freq=2000 --rename_map='{"observation.images.front": "observation.images.camera1"}'`.
  Upload checkpoints as they appear (runtimes can disappear); poll the runtime with short calls.
  Check ideas offline on recorded frames before paying for a training run.
- The policy needs two helpers, both built into `RobotSession`: start above the stand the camera
  sees the block on (it learned that episodes start there), and center the block with the camera
  before release (it stops ~6 deg short).
- Inference: ~1.9-2.1 s per 50-action chunk on an M1 (MPS). Fewer flow steps and fp16 don't help.
  Overlapping inference needs < 1.25 s, so `AsyncChunker` stays off locally.
