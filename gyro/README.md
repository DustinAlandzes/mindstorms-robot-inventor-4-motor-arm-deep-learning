# Hub programs

Pybricks MicroPython programs that run on the Robot Inventor hub.

- `hub_receiver.py`: the program the PC scripts use (`scripts/`, the LeRobot robot plugin).
  At startup it raises the shoulder, then moves base and wrist to 0 and opens the claw. It then
  reads 16-byte joint-target packets (4 big-endian float32: base, shoulder, wrist, gripper) from
  stdin, clamps them, moves the motors, and streams `O` packets with the measured angles back.
  It exits when the PC that started it disconnects or the Bluetooth button is pressed.
- `gyro.py`: standalone teleop. The hub is the handheld controller: yaw drives the turntable,
  pitch the shoulder, roll the wrist, and the color sensor the claw. It also streams `A` (targets)
  and `O` (measured) packets for LeRobot recording.
- `hub_diagnostics.py`: prints hub state, IMU, motor angles and the color sensor reading.
- `jog_test.py`: moves each motor +/-20 deg and prints commanded vs measured angles.
