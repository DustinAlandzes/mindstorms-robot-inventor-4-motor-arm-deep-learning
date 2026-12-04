# Why the project failed

Goal: control a LEGO Robot Inventor 4-motor arm with a diffusion policy or flow matching.
Short answer: the repo contains a working teleoperation program and nothing else. The ML half was never built, and the teleop half cannot produce usable training data in its current form.

Evidence comes from this repo at commit `e4c5294` (`git log` shows only `initial commit` and `add agents.md, retry script`). Line numbers refer to `gyro/gyro.py` unless stated.

## 1. There is no ML code

- **Evidence:** the repo holds `gyro/gyro.py`, `gyro/hub_diagnostics.py`, `test.py`, `run_gyro.sh`, `requirements.txt`. No dataset, model, training loop, or inference code exists. `requirements.txt` has no torch, numpy, or lerobot.
- **Why it breaks diffusion/flow matching:** these policies are trained on (observation, action chunk) pairs. With no data pipeline there is nothing to train.
- **Fix:** add a dataset format (LeRobotDataset), a trainer (LeRobot `diffusion` or a flow matching policy), and a host-side inference loop. `sim/record_demos.py` is the first piece.

## 2. No logging and no camera

- **Evidence:** the main loop (lines 111-123) reads yaw, pitch, roll, and reflection, sets targets, and waits. Nothing is stored or printed per step. No camera or other external sensor is involved anywhere.
- **Why it breaks diffusion/flow matching:** the policy needs an observation to condition on. Without images or at least a measured state, the task (where is the object?) is not observable, and the demonstrations cannot be replayed or regressed.
- **Fix:** log `(timestamp, measured motor angles, commanded targets, camera frame)` at a fixed rate for every demo. Add a fixed camera.

## 3. No absolute position reference

- **Evidence:** `initialize_arm()` (lines 61-90) drives B, A, D to 0 and then calls `reset_angle(0)` (lines 67-76). The motors are never homed against a hard stop, so "0" is wherever the arm happened to be. The claw is driven to `nearest_wrapped_target(motor_f, 310)` (line 78), which depends on the unknown starting angle.
- **Why it breaks diffusion/flow matching:** joint angles from different sessions are in different frames. A policy learns a state-to-action map, and a shifted frame makes the same physical pose look like different states. Demonstrations become inconsistent.
- **Fix:** home each axis against a mechanical stop (run until stalled, then reset to a known offset). Record the homing offsets with each dataset.

## 4. Open-loop IMU teleop over BLE at 50 ms

- **Evidence:** `UPDATE_INTERVAL_MS = 50` (line 8). Yaw comes from `hub.imu.heading()` (line 114), which is integrated gyro and drifts, and is reset only at startup (line 87). The program runs on the hub and is started through `pybricksdev run ble` (`run_gyro.sh`, `AGENTS.md`). There is no host-to-hub data channel after upload.
- **Why it breaks diffusion/flow matching:**
  - The hub cannot run a torch policy, so inference must run on the host and send actions over BLE. BLE through pybricksdev has no documented high-rate command stream, and latency is variable.
  - Heading drift means the same hand pose maps to different yaw over time, so demonstrator actions are noisy labels.
  - 20 Hz is acceptable for diffusion with action chunking, but only if the latency is bounded and known.
- **Fix:** run a small hub program that only streams sensor state and accepts target angles (Pybricks stdin/stdout over the pybricksdev connection, or `hub.ble` broadcast/observe; check what the installed Pybricks firmware supports. `pybricks.messaging` is the EV3 API and is not available on Prime hubs), with timestamps. Prefer a magnetometer-free but drift-compensated teleop device, or a leader arm (a second LEGO arm with encoders) so demonstrations are in joint space.

## 5. The mapping from teleop to action is hard to learn from

- **Evidence:**
  - Claw: `claw_target = reflection * 0.7 - 50` (line 107), then `nearest_wrapped_target` (lines 29-32) shifts it to the equivalent angle closest to the current motor angle. Because `initialize_arm()` drives the claw to 310 (line 78), the hub commands the claw in 310..380 while the sim and any dataset built from `MOTOR_LOW/HIGH` use -50..20. Real recordings need the 360 degree offset removed before being mixed with sim data. The claw is controlled by how much light reflects off a hand held near a color sensor.
  - Wrist: `roll * abs(roll) * 180` with `roll = clamp(roll_angle/90, -1, 1)` (lines 101-103), a quadratic response.
  - Turntable: `yaw * -3` (line 94), so a 90 degree yaw sweep is 270 degrees of motor rotation. Lift: `clamp(pitch, -20, 50) * -3` (line 98).
- **Why it breaks diffusion/flow matching:**
  - Reflection is a noisy function of lighting and hand distance, so the claw action is partly noise unrelated to the scene.
  - The wrap is only an offset hack, not a discontinuity: the sensor span maps to 70 degrees, well under the 180 degree flip point, so the target does not jump. The cost is the frame mismatch above, which silently corrupts the claw dimension if hub angles and sim angles are mixed.
  - Nonlinear and unit-mismatched mappings are fine for a human, but the dataset must store the resulting motor targets, not the raw IMU values, or the policy action space and teleop space diverge.
- **Fix:** make the claw a bounded joint with hard stops (open and closed angles, no wrap). Record the motor-space target. Use a smooth, monotonic mapping. `sim/teleop_mapping.py` ports the current mapping so it can be compared.

## 6. README and code disagree

- **Evidence:** `gyro/README.md` says pitch is constrained between -50 and 20 and the claw maps to 50..90 at speed 100. The code clamps pitch to `-20..50` (line 98), maps the claw to `-50..20` before wrapping (reflection 0 to 100 gives `-50` to `20`), and uses speed 1000 (line 6).
- **Why it matters:** the README appears to describe the original Robot Inventor block program, not this port. Anyone tuning from the README works from the wrong ranges, and the sign of the lift range is the opposite of the code.
- **Fix:** README now has a note on the actual clamp. Treat `gyro.py` as the source of truth.

## 7. Commanded is not achieved

- **Evidence:** targets are sent with `run_target(speed, target, wait=False)` (line 26) every 50 ms, with limits of 1000 deg/s and 800 deg/s^2 (lines 6-7, 22). `AGENTS.md` notes `track_target()` was tried and rejected, and rounding was removed to cut jitter.
- **Why it breaks diffusion/flow matching:** the motor is still moving toward the previous setpoint when the next arrives. Gear backlash and compliance in the LEGO build add more error. A dataset that stores only the commanded targets as the state hides the real arm pose, and the action-to-next-state relationship is not learnable without the measured angles.
- **Fix:** record `motor.angle()` as the observation state and the commanded target as the action. Train on action chunks (for example 16 steps at 20 Hz). Model the speed and acceleration limits in sim, as `sim/lego_arm_env.py` does.

## 8. Environment is not set up for ML

- **Evidence:** `requirements.txt` is a macOS `pip freeze` (`pyobjc-*` packages) of pybricksdev only. It cannot install on Linux, where training usually happens, and has no torch or lerobot.
- **Fix:** keep `requirements.txt` for hub tooling and use a separate file (`requirements-sim.txt`) for simulation and training.

## Recommended path

1. **Simulation first.** Use `sim/` (MuJoCo + Gymnasium, LeRobot observation conventions). Verify the pipeline end to end without hardware risk.
2. **Record demonstrations in sim** with the scripted expert (`python -m sim.record_demos`). Train a diffusion or flow matching policy on that dataset and confirm it solves the sim task.
3. **Fix the real robot data path:** home the axes against stops (finding 3), replace the claw reflection hack with a bounded joint command (5), stream timestamped measured state and accept targets over a defined protocol (4, 7), add a fixed camera (2).
4. **Collect real demonstrations** in LeRobotDataset format with that setup, then train, optionally pretraining on sim data and fine tuning on real data.
5. **Deploy** with host-side inference, action chunking, and a bounded latency budget.
