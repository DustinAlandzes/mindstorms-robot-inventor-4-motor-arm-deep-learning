# LEGO robot arm + LeRobot

A LEGO Mindstorms Robot Inventor arm (the 51515 hub and four motors) that moves a block between
three stands when you tell it to. You type "put it on the left" into a terminal chat app, a
fine-tuned [SmolVLA](https://huggingface.co/lerobot/smolvla_base) model looks at the laptop webcam,
and the arm picks the block up and puts it on that stand.

- Model: [f0000/lego_pick_place_smolvla](https://huggingface.co/f0000/lego_pick_place_smolvla)
- Dataset: [f0000/lego_pick_place_instruct_v2](https://huggingface.co/datasets/f0000/lego_pick_place_instruct_v2) (108 episodes)
- Build log: [`docs/blog/building-a-robot-arm-from-legos.mdx`](docs/blog/building-a-robot-arm-from-legos.mdx)

## How it works

1. **Hub program.** The hub runs [Pybricks](https://pybricks.com) firmware and `gyro/hub_receiver.py`,
   which takes joint targets over Bluetooth, moves the motors, and streams the measured angles back.
2. **Scripted controller.** `scripts/pick_place.py` moves the block with hand-tuned waypoints. It
   finds the block's yellow top in the webcam image (OpenCV color threshold) to center the claw, and
   checks the grasp by whether the claw stalls on the block.
3. **Recording.** `scripts/record_scripted.py` runs the scripted controller with a random destination
   each time and records [LeRobot](https://github.com/huggingface/lerobot) episodes labeled with the
   instruction ("Put the block on the left stand."): webcam frames, joint angles and joint targets at 20 fps.
4. **Training.** SmolVLA is fine-tuned on that dataset on a Colab A100 (about 90 minutes).
5. **Running.** `scripts/robot_session.py` loads the model and runs it on the arm on the Mac's GPU.
   It moves the arm above the block's stand before starting and centers the block with the camera
   before letting go. The model doesn't do those two steps reliably on its own.

## What's in the repo

| Path | What it is |
|---|---|
| `gyro/hub_receiver.py` | Hub program used by everything in `scripts/`: joint targets in, measured angles out. |
| `gyro/gyro.py`, `run_gyro.sh` | Standalone handheld teleop: tilt the hub to drive the arm, color sensor for the claw. |
| `gyro/hub_diagnostics.py`, `gyro/jog_test.py` | Hardware checks: hub state, IMU, sensors, and each motor's commanded vs measured movement. |
| `lerobot_teleoperator_lego/` | Bluetooth transport and packet protocol (shared by everything), plus the `lego_teleop` LeRobot teleoperator. |
| `lerobot_robot_4_motor_lego_arm/` | The `4_motor_lego_arm` LeRobot robot. |
| `scripts/robot_tui.py` | Terminal chat app with an ASCII arm that follows the real joint angles. |
| `scripts/robot_session.py` | Keeps the hub connection, model and camera open; `move_to("left")`. |
| `scripts/run_policy.py` | One instructed move from the command line. |
| `scripts/pick_place.py`, `scripts/block_vision.py` | Scripted pick and place, stand calibration, block detection. |
| `scripts/record_scripted.py`, `scripts/record_batches.sh` | Record LeRobot episodes with the scripted controller. |
| `scripts/arm_daemon.py`, `scripts/arm_control.py` | Manual control: move joints step by step, take camera snapshots. |
| `scripts/async_chunks.py` | Predicts the next action chunk during the current one (only useful with faster inference). |
| `scripts/demo_video.py` | Records the chat app and the webcam and stitches them side by side. |
| `tests/`, `*/tests/` | Unit tests; none of them need hardware. |
| `AGENTS.md` | Detailed notes: hardware behavior, calibration values, training command, known quirks. |

## Setup

macOS with Python 3.12:

```zsh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/hf download f0000/lego_pick_place_smolvla --include "checkpoints/v2_006000/*" --local-dir outputs/smolvla_hf
```

## Usage

```zsh
.venv/bin/python scripts/robot_tui.py --demo           # chat app with a simulated arm, no hardware
.venv/bin/python scripts/robot_tui.py                  # with the arm: hub on, room lit, block on a stand
.venv/bin/python scripts/run_policy.py middle          # one move with the model
.venv/bin/python scripts/pick_place.py front left      # one scripted move
.venv/bin/python scripts/record_scripted.py --start front --episodes 20 --root outputs/my_dataset --repo-id you/my_dataset
```

In the chat app you can say "left", "middle" or "right" (in any sentence), "where is it?",
"do a lap", "home" or "stop".

Tests:

```zsh
.venv/bin/python -m unittest discover -s lerobot_robot_4_motor_lego_arm/tests
.venv/bin/python -m unittest discover -s lerobot_teleoperator_lego/tests
uv run --no-project --python .venv/bin/python --with pytest python -m pytest -q
```

## Limitations

- Calibrated for one camera position and one robot placement (`STANDS`, `STAND_X`, `STAND_Y` in
  `scripts/pick_place.py`). Moving either means re-measuring those values.
- The model needs the two camera helpers described above. It also sometimes goes to the wrong stand,
  for example dropping the block on the middle stand on its way from left to right.
- Each model prediction takes about 2 s on an M1 MacBook Air, so the arm pauses briefly every 2.5 s.
- On macOS the first Bluetooth connection often drops; the scripts retry, and running again usually works.
