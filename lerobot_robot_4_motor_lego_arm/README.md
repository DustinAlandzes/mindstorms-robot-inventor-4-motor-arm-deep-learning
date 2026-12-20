# lerobot_robot_4_motor_lego_arm

LeRobot robot `4_motor_lego_arm` (alias `my_lego_arm`): the 4-motor LEGO arm over
Pybricks Bluetooth, through the shared transport in `lerobot_teleoperator_lego`.

- `command_mode="packet_write"` with `program_path="gyro/hub_receiver.py"`: send joint
  targets and read measured angles. This is what everything in `scripts/` uses.
- `command_mode="observe_only"` with `gyro/gyro.py`: the hub drives itself (handheld
  teleop) and the robot only reports the measured angles.

Observations are `base_pan.pos`, `shoulder_tilt.pos`, `wrist_roll.pos`, `gripper.pos`
(degrees) plus any configured cameras; actions use the same keys.

Tests: `.venv/bin/python -m unittest discover -s lerobot_robot_4_motor_lego_arm/tests`
