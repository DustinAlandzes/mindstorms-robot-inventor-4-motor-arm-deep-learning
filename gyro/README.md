# 4-Motor Robot Arm

## Usage

- `gyro.py`: self-driven teleop program. Reads the hub IMU and color sensor, drives the arm locally, and streams `A` (4-float joint targets) and `O` (4-float measured joint angles) packets to the PC at about 20 Hz.
- `hub_receiver.py`: packet receiver for PC-driven tests or future rollout. Reads 4-float targets (16 bytes) from hub stdin, moves the motors, and streams the current joint angles (`O` packets) back.

## Description
The robot initializes its motors, calibrates its orientation, and then continuously updates the arm, wrist, lift, and claw positions based on gyro and light sensor data while giving audible feedback during setup.

The robot sets motor speeds and acceleration for the main and auxiliary motors at startup
It centers the arm and opens the claw before starting operation
A loop broadcasts an “Update” event every 0.05 seconds to drive real‑time control
The robot listens for the “Update” broadcast and reads yaw, pitch, and roll from the gyro sensor
Yaw is limited to ±90 degrees and drives a turntable motor proportionally to the measured angle
Pitch is constrained between –50 and 20 degrees to avoid mechanical limits and drives a lift motor accordingly
Roll is scaled to a 0–1 range with a nonlinear response that increases wrist rotation; the wrist motor is moved to a position based on the squared roll value
The light sensor on port C is used to set the claw position by scaling reflectivity to a motor position between 50 and 90
The robot provides audible beeps to indicate calibration stages and to signal when orientation is zeroed
All movements are performed at a fixed speed of 100, with the robot operating in parallel stacks for responsiveness

Note: the actual code in `gyro.py` clamps pitch to -20..50 (not -50..20 as described above) and maps it to the lift motor with `pitch * -3`.
