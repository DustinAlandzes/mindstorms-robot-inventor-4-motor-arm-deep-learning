# AGENTS.md

## Project

A LEGO Mindstorms Robot Inventor 4-motor arm (Pybricks firmware) that moves a block between three
stands. A scripted, camera-guided controller records LeRobot datasets; a fine-tuned SmolVLA policy
follows instructions like "Put the block on the left stand."; a terminal chat app drives it.

- `plugin/` is the LeRobot plugin, published to PyPI as `lerobot_robot_lego_4_motor_arm` (project
  name spelled with underscores: LeRobot only imports installed packages whose name starts with
  `lerobot_robot_`). Package `plugin/lerobot_robot_lego_4_motor_arm/`:
  - `receiver.py`: the Pybricks MicroPython program that runs on the hub. It reads 16-byte
    joint-target packets (4 big-endian float32) and streams `O` packets with the measured angles
    after `stream_start`. `Hub` uploads and starts it on every connect.
  - `hub.py`: `Hub` (BLE connection, retries the first connect once, stops the program on close),
    `PacketParser`, `KEYS`, `DEFAULT_POSE`, `LIMITS`, `clamp`.
  - `lego_4_motor_arm.py`, `config_lego_4_motor_arm.py`: the LeRobot `Robot` (`--robot.type=lego_4_motor_arm`).
  - Tests are in `plugin/tests/` (hub program on fake Pybricks modules, `Hub` on a fake BLE link, the Robot).
- `server/` runs on the computer (installed with `uv pip install -e plugin -e .`, command `lego-arm`):
  - `camera.py`: `Camera` (threaded webcam, optional .mp4), `find_block`.
  - `arm.py`: calibration (`STANDS`, `STAND_X/Y`, `LABEL`, `parse_stand`, `stand_of`),
    motion constants, `Arm` (move/ease, scripted pick/place/transfer, camera alignment).
  - `policy.py`: `load_policy`, `Session` (hub + camera + policy; `move_to(stand)`), `SAFE` limits.
  - `record.py`: LeRobot recording. `tui.py`: chat app + demo session. `daemon.py`: manual control.
    `cli.py`: `lego-arm` subcommands.
- `README.md`: setup, running, recording and training. `outputs/` (gitignored): datasets,
  checkpoints, videos.

## Environment

- macOS, Python 3.12 in `.venv`: `uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -e plugin -e .`.
- Tests (no hardware; `server/*_test.py` next to each module, plugin tests in `plugin/tests/`): `uv run --no-project --python .venv/bin/python --with pytest python -m pytest -q`.
- Lint: `uvx ruff check .` (rules in `pyproject.toml`). CI (`.github/workflows/ci.yml`) runs lint and tests on pull requests, and builds and tests the plugin wheel on its own.
- Release the plugin: bump `version` in `plugin/pyproject.toml`, merge, then `git tag plugin-vX.Y.Z && git push origin plugin-vX.Y.Z`; `.github/workflows/publish-plugin.yml` publishes to PyPI (trusted publishing, no token in GitHub).
- `py_compile` and tests don't exercise hardware. Check robot changes with one real move.

## Running

```zsh
lego-arm chat                        # chat app (--demo: no hardware, --record FILE.mp4)
lego-arm move middle                 # one move with the policy
lego-arm pick-place front left       # scripted move (--cycle front left right --rounds N)
lego-arm daemon &                    # then: echo "move base=90 shoulder=-50" > /tmp/arm_cmd
```

Before a run: hub on, room lit (the policy and the block detector need normal lighting), block on a stand.

## Hardware behavior

- BLE: the first connection on macOS often fails with `BleakError: disconnected` during service
  discovery; `Hub.connect` retries once, and re-running usually works. `TimeoutError` means
  the hub isn't advertising: it's off, or a program is still running (green light: press the
  Bluetooth button once).
- Hub programs exit when the PC that started them disconnects, and the transport stops the program
  before disconnecting, so the hub stays reachable. Startup waits can be aborted with the
  Bluetooth button.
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

- Recording: `lego-arm record --start STAND --episodes N --root DIR --repo-id NAME` (finalizes the
  dataset every `--batch` episodes). Stop between episodes with `touch /tmp/stop_recording`; killing
  the recorder mid-save corrupts the parquet files.
- Public on Hugging Face (user `f0000`): dataset `lego_pick_place_instruct_v2` (108 episodes: 60, then
  48 random-start) and model `lego_pick_place_smolvla` (`checkpoints/008000` from the first 60,
  `checkpoints/v2_006000`, the default). Local copies in `outputs/`.
- Training (steps in `README.md`; Colab A100 via the `colab-other-mcp` tools, ~1.5 steps/s at batch 64):
  `lerobot-train --policy.path=lerobot/smolvla_base --dataset.repo_id=... --dataset.root=... --dataset.video_backend=pyav --policy.device=cuda --policy.push_to_hub=false --policy.empty_cameras=2 --batch_size=64 --steps=8000 --save_freq=2000 --rename_map='{"observation.images.front": "observation.images.camera1"}'`.
  Upload checkpoints as they appear (runtimes can disappear); poll the runtime with short calls.
  Check ideas offline on recorded frames before paying for a training run.
- The policy needs two helpers, both built into `policy.Session`: start above the stand the camera
  sees the block on (it learned that episodes start there), and center the block with the camera
  before release (it stops ~6 deg short).
- Inference: ~1.9-2.1 s per 50-action chunk on an M1 (MPS), so the arm pauses between chunks.
  Fewer flow steps and fp16 don't help. Overlapping inference with execution would need < 1.25 s
  per chunk (tried and removed).
