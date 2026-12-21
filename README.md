# LEGO robot arm + LeRobot

A LEGO Mindstorms Robot Inventor arm (the 51515 hub and four motors) that moves a block between
three stands when you tell it to. You type "put it on the left" into a terminal chat app, a
fine-tuned [SmolVLA](https://huggingface.co/lerobot/smolvla_base) model looks at the laptop webcam,
and the arm picks the block up and puts it on that stand.

- Model: [f0000/lego_pick_place_smolvla](https://huggingface.co/f0000/lego_pick_place_smolvla)
- Dataset: [f0000/lego_pick_place_instruct_v2](https://huggingface.co/datasets/f0000/lego_pick_place_instruct_v2) (108 episodes)

## Two halves

| Folder | Runs on | What it is |
|---|---|---|
| [`hub/`](hub/README.md) | the LEGO hub | Pybricks programs. `receiver.py` takes joint targets over Bluetooth and streams the measured angles back. `lego-arm` sends it automatically; you only install the Pybricks firmware once. |
| `lego_arm/` | your computer | Everything else: the Bluetooth link, camera, arm motions, the policy runner, the chat app and the `lego-arm` command. |

`lego_arm/` in more detail:

| Module | What it does |
|---|---|
| `bluetooth.py` | Connects to the hub, starts `hub/receiver.py`, sends targets and parses the measured angles. |
| `camera.py` | Reads the webcam in a background thread; finds the block's yellow top in a frame. |
| `arm.py` | Stand calibration, joint limits, motions, and the scripted (camera-guided) pick and place. |
| `policy.py` | Loads a trained model and runs it on the arm (`Session.move_to("left")`). |
| `record.py` | Records LeRobot episodes using the scripted pick and place. |
| `tui.py` | The chat app: an ASCII arm that follows the real joint angles, plus a demo mode. |
| `daemon.py` | Manual step-by-step control through a named pipe. |
| `chunks.py` | Predicts the next action chunk during the current one (only useful with faster inference). |
| `cli.py` | The `lego-arm` command. |

## Setup

macOS with Python 3.12 and [uv](https://docs.astral.sh/uv/):

```zsh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e .
source .venv/bin/activate
hf download f0000/lego_pick_place_smolvla --include "checkpoints/v2_006000/*" --local-dir outputs/smolvla_hf
```

Then install the Pybricks firmware on the hub ([`hub/README.md`](hub/README.md)).

## Usage

```zsh
lego-arm chat --demo                 # chat app with a simulated arm, no hardware
lego-arm chat                        # with the arm: hub on, room lit, block on a stand
lego-arm move middle                 # one move with the model
lego-arm pick-place front left       # one scripted move, no model
lego-arm hub teleop                  # drive the arm by tilting the hub
lego-arm hub diagnostics             # check the hub, motors and sensors
```

In the chat app you can say "left", "middle" or "right" (in any sentence), "where is it?",
"do a lap", "home" or "stop".

## Training

Recording a dataset, training on a Colab GPU, and running your own checkpoint:
[`docs/TRAINING.md`](docs/TRAINING.md).

## How it works

1. **Hub program.** `hub/receiver.py` moves the motors to whatever joint targets arrive and streams
   the measured angles back.
2. **Scripted controller.** `lego_arm/arm.py` moves the block with hand-tuned waypoints. It finds the
   block's yellow top in the webcam image (an OpenCV color threshold) to center the claw, and checks
   the grasp by whether the claw stalls on the block.
3. **Recording.** `lego-arm record` runs the scripted controller with a random destination each time
   and saves [LeRobot](https://github.com/huggingface/lerobot) episodes labeled with the instruction
   ("Put the block on the left stand."): webcam frames, joint angles and joint targets at 20 fps.
4. **Training.** SmolVLA is fine-tuned on that dataset on a Colab A100 (about 90 minutes).
5. **Running.** `lego_arm/policy.py` runs the model on the Mac's GPU. It moves the arm above the
   block's stand before starting and centers the block with the camera before letting go; the model
   doesn't do those two steps reliably on its own.

## Tests

```zsh
uv run --no-project --python .venv/bin/python --with pytest python -m pytest -q   # no hardware needed
```

## Limitations

- Calibrated for one camera position and one robot placement (`STANDS`, `STAND_X`, `STAND_Y` in
  `lego_arm/arm.py`). Moving either means re-measuring them ([`docs/TRAINING.md`](docs/TRAINING.md#1-check-the-calibration)).
- The model needs the two camera helpers described above, and it sometimes goes to the wrong stand,
  for example dropping the block on the middle stand on its way from left to right.
- Each model prediction takes about 2 s on an M1 MacBook Air, so the arm pauses briefly every 2.5 s.
- On macOS the first Bluetooth connection often drops; `lego-arm` retries once, and running it again
  usually works.

[`AGENTS.md`](AGENTS.md) has the detailed hardware notes: joint behavior, calibration values and
known quirks.
