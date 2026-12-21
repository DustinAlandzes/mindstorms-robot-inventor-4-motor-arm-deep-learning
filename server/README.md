# The program that runs on your computer

Installed as the `lego-arm` command (`uv pip install -e .` from the repo root).

| Module | What it does |
| --- | --- |
| `bluetooth.py` | Uploads `client/receiver.py` to the hub, sends joint targets, reads joint angles |
| `camera.py` | Webcam reader and block detection |
| `arm.py` | Stand calibration, motions, scripted pick and place, `connect_arm()` |
| `policy.py` | Runs the trained SmolVLA policy (`Session.move_to(stand)`) |
| `record.py` | Records LeRobot episodes with the scripted controller |
| `tui.py` | Terminal chat app |
| `daemon.py` | Manual control through a FIFO, for calibrating |
| `cli.py` | The `lego-arm` command |

```zsh
lego-arm chat [--demo] [--show-camera] # chat app; simulated arm / live webcam window
lego-arm move left                     # one move with the policy
lego-arm pick-place front left         # one scripted move
lego-arm record --start front --episodes 60 --root outputs/ds --repo-id you/ds
lego-arm daemon                        # manual control
```

Tests sit next to the modules (`*_test.py`) and need no hardware: `pytest`.
