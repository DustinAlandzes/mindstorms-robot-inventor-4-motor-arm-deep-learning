# lerobot_teleoperator_lego

LeRobot teleoperator `lego_teleop`, plus the Pybricks Bluetooth transport and packet
protocol shared with the robot plugin.

- `shared_transport.py`: one BLE connection per hub, shared by the teleoperator and the
  robot. It uploads and starts the hub program, parses the `A` (targets) and `O`
  (measured angles) packets the hub streams after `stream_start`, and writes 16-byte target
  packets. On disconnect it stops the hub program so the hub stays reachable.
- `protocol.py`: `JointPacket` (4 big-endian float32: base, shoulder, wrist, gripper),
  action keys, and the default pose.
- `teleop.py`: with `gyro/gyro.py` on the hub, the hub is a handheld controller and its
  streamed targets are the actions.

Tests: `.venv/bin/python -m unittest discover -s lerobot_teleoperator_lego/tests`
