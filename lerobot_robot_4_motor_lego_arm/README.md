# 4-Motor LEGO Arm Robot Plugin

This package provides a LeRobot robot plugin for a 4-motor LEGO arm.

It is designed around the same four-joint mapping used in `gyro/gyro.py`:

- `base_pan.pos`
- `shoulder_tilt.pos`
- `wrist_roll.pos`
- `gripper.pos`

The plugin registers both `4_motor_lego_arm` and `my_lego_arm` as valid `--robot.type` values.

## What It Does Today

- Supports `pybricks_ble` transport for this repo's current one-hub workflow.
- Keeps `serial` transport as a fallback for a plain serial bridge.
- Shares one BLE connection with `lego_teleop` during recording.
- Can run in `observe_only` mode so LeRobot records from the same self-driven hub without trying to command it twice.
- Can run in `packet_write` mode for a packet-receiver hub script.
- Exposes optional LeRobot camera configs alongside the four joint observations.

## Serial Protocol

Both directions use the same 16-byte packet layout:

```text
!ffff
base_pan, shoulder_tilt, wrist_roll, gripper
```

That means the PC-side robot plugin and any Pybricks hub script must agree on:

- packet size: 16 bytes
- byte order: network / big-endian
- joint order: base, shoulder, wrist, gripper

## Recording And Rollout Model

LeRobot treats teleoperation and robot execution as separate devices.

For a normal `lerobot-record` setup you need:

1. A teleoperator plugin that reads the human command stream.
2. A robot plugin that controls the follower arm and provides observations.

The current `gyro/gyro.py` script is useful inspiration for the joint mapping, but it is still a single-hub teleop program that drives the motors locally and streams targets outward. It is not the final rollout program for this robot plugin.

For live inference or high-quality recording, the robot hub should instead run a dedicated receiver loop that:

1. reads 16-byte target packets from the PC,
2. applies those targets to the LEGO motors,
3. optionally streams measured joint positions back to the PC using the same packet layout.

Without that telemetry stream, this plugin can only report the last commanded targets as joint observations.

## Installation

Install both local plugins into the same environment as `lerobot`:

```bash
uv pip install --python .venv/bin/python -e ./lerobot_teleoperator_lego
uv pip install --python .venv/bin/python -e ./lerobot_robot_4_motor_lego_arm
```

You can verify registration with:

```bash
.venv/bin/lerobot-record --help
```

## Example Recording Command

This repo's current recording path uses one hub as both the teleop source and the robot observation source:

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

If you keep using `my_lego_arm`, that alias is still accepted.

For future rollout or manual packet tests, switch the robot to `packet_write` mode and point the program path at `gyro/hub_receiver.py`.

## Tests

Run the package tests from the repo root with:

```bash
.venv/bin/python -m unittest discover -s lerobot_robot_4_motor_lego_arm/tests
```

## Near-Term Follow-Ups

1. Expand the receiver script to expose richer observations if needed.
2. Add reconnect and packet-resynchronization logic if the BLE stream proves noisy.
3. Add a rollout wrapper script once the policy path is fixed.