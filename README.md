# LEGO robot arm + LeRobot

A LEGO Mindstorms Robot Inventor 4-motor arm that moves a block between three stands when you
tell it to. A camera-guided scripted controller records [LeRobot](https://github.com/huggingface/lerobot)
datasets, a fine-tuned [SmolVLA](https://huggingface.co/lerobot/smolvla_base) policy follows
instructions, and a terminal chat app drives it.

```zsh
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python scripts/robot_tui.py --demo     # chat app without hardware
.venv/bin/python scripts/robot_tui.py            # with the arm (hub on, block on a stand)
```

See `AGENTS.md` for the layout, hardware notes, calibration and training, and
`docs/blog/building-a-robot-arm-from-legos.mdx` for the build log.
