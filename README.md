# LEGO robot arm + LeRobot

A LEGO Mindstorms Robot Inventor arm that moves a block between three stands when you tell it to.
Type "put it on the left", a fine-tuned [SmolVLA](https://huggingface.co/lerobot/smolvla_base) model
looks through the laptop webcam, and the arm does it.

Model: [f0000/lego_pick_place_smolvla](https://huggingface.co/f0000/lego_pick_place_smolvla) ·
Dataset: [f0000/lego_pick_place_instruct_v2](https://huggingface.co/datasets/f0000/lego_pick_place_instruct_v2)

- [`client/`](client/README.md) runs on the LEGO hub and moves the motors to the targets it receives over Bluetooth.
- [`server/`](server/README.md) runs on your computer: Bluetooth link, camera, scripted pick and place, policy, chat app.

As in LeRobot's remote inference, the robot is a thin client and the policy runs on a server.

This has only been tested on MacOS Golden Gate 27.3 on a Macbook Air M1.

## Setup

1. **Install** (macOS, Python 3.12, [uv](https://docs.astral.sh/uv/)):
   ```zsh
   uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -e .
   source .venv/bin/activate
   ```
2. **Hub firmware** (once): install Pybricks, see [`client/README.md`](client/README.md). You never
   upload the hub program yourself: `lego-arm` sends `client/receiver.py` each time it connects.
3. **Model:**
   ```zsh
   hf download f0000/lego_pick_place_smolvla --include "checkpoints/v2_006000/*" --local-dir outputs/smolvla_hf
   ```

Ports: A shoulder, B turntable, D wrist, F claw.

## Run

Hub on, room lit, block on a stand, webcam looking down at the robot.

```zsh
lego-arm chat               # chat app: what you type goes to the model ("Put the block on the left stand.")
lego-arm chat --demo        # same, with a simulated arm
lego-arm move middle        # one move from the command line
```

## Train your own

1. **Calibrate** if the camera or robot moved: the stand angles and image positions are at the top of
   `server/arm.py`. Check them with `lego-arm pick-place --cycle front left right`.
2. **Record** with the scripted controller (about 10 s per episode; failed episodes are discarded):
   ```zsh
   lego-arm record --start front --episodes 60 --root outputs/my_data --repo-id you/my_data
   ```
3. **Upload:** `hf auth login`, then `hf upload you/my_data outputs/my_data . --repo-type dataset`.
4. **Train** on a Colab GPU runtime (about 90 minutes on an A100):
   ```python
   !pip install -q "lerobot[smolvla,dataset,training]==0.6.1"
   from huggingface_hub import login, snapshot_download
   login()  # paste a Hugging Face token
   snapshot_download("you/my_data", repo_type="dataset", local_dir="/content/data")
   !lerobot-train --policy.path=lerobot/smolvla_base --policy.device=cuda \
     --policy.push_to_hub=false --policy.empty_cameras=2 \
     --rename_map='{"observation.images.front": "observation.images.camera1"}' \
     --dataset.repo_id=you/my_data --dataset.root=/content/data --dataset.video_backend=pyav \
     --batch_size=64 --steps=8000 --save_freq=2000 --output_dir=/content/out
   ```
   Upload `/content/out/checkpoints/008000/pretrained_model` to a model repo (Colab can stop a long
   run, so upload checkpoints as they appear).
5. **Run it:** download the checkpoint and pass it with `--policy`, e.g. `lego-arm move left --policy outputs/my_model`.

## Limitations

- Calibrated for one camera and robot position.
- The model doesn't find the block or place it precisely by itself; `server/policy.py` moves the arm
  above the block first and centers it with the camera before release. It sometimes picks the wrong stand.
- About 2 s per prediction on an M1, so the arm pauses briefly between moves.
- The first Bluetooth connection on macOS often drops; `lego-arm` retries once.

## Development

```zsh
uv pip install --python .venv/bin/python pytest ruff
pytest && ruff check .     # CI runs the same on every pull request
```

Hardware notes and calibration details: [`AGENTS.md`](AGENTS.md).
