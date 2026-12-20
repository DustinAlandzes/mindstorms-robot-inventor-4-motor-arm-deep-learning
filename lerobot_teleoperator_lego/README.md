# LeRobot LEGO Teleoperator

This package exposes a third-party LeRobot teleoperator named `lego_teleop`.

It supports two transport modes:

- `pybricks_ble`: the default for this repo. It connects to a Pybricks hub over BLE using `pybricksdev`, starts `gyro/gyro.py`, and decodes the streamed 4-float packets.
- `serial`: fallback for a plain serial bridge.

Install it into the same Python environment as `lerobot`:

```bash
uv pip install --python .venv/bin/python -e ./lerobot_teleoperator_lego
```

Then verify LeRobot can discover it:

```bash
lerobot-record --help
```

You should see `lego_teleop` listed under `--teleop.type` choices.

## One-Hub Recording

For this repo's current recording setup, one LEGO hub plays both roles:

1. `gyro/gyro.py` reads the IMU and color sensor.
2. The same script moves the motors locally.
3. The same script streams the resulting joint targets to the PC.

LeRobot still instantiates both a teleoperator and a robot, but in this mode they share one BLE connection and one hub-side program.

## Example

```bash
lerobot-record \
	--teleop.type=lego_teleop \
	--teleop.transport=pybricks_ble \
	--robot.type=4_motor_lego_arm \
	--robot.transport=pybricks_ble \
	--robot.command_mode=observe_only \
	--robot.cameras="{ front: {type: opencv, index_or_path: 0, width: 640, height: 480, fps: 30}}" \
	--dataset.repo_id=local/lego_block_dataset \
	--dataset.num_episodes=1
```

`observe_only` is important for the current one-hub recording path: the hub is already controlling itself, so LeRobot should not try to drive it again.
