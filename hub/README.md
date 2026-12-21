# Programs that run on the LEGO hub

These are [Pybricks](https://pybricks.com) MicroPython programs for the Robot Inventor (51515) hub. 

Everything else in the repo runs on your computer.

## One-time setup: install Pybricks firmware

The hub needs Pybricks firmware instead of the LEGO firmware (you can switch back later).

1. Open <https://code.pybricks.com> in Chrome or Edge.
2. Turn the hub off. Hold the Bluetooth button and plug it into your computer with a USB
   cable that carries data (a charge-only cable or USB-C hub port won't work). Let go when the
   light flashes colors: the hub is in update (DFU) mode.
3. In Pybricks Code, open the settings and choose "Install Pybricks firmware". Keep the default
   hub name, `Pybricks Hub`.

Command-line alternative, with the hub in update mode:
`.venv/bin/pybricksdev flash pybricks-primehub-<version>.zip`
(firmware zips are on the [Pybricks releases page](https://github.com/pybricks/pybricks-micropython/releases)).
Stock firmware turns the hub off after 3 minutes with nothing connected; that's harmless, press
the center button to turn it back on.

## You don't upload these by hand

Pybricks receives programs over Bluetooth when they run. 

`lego-arm` sends `receiver.py` and starts it every time it connects, and `lego-arm hub <name>` does the same for the others.

The hub only needs to be on.

## The programs

- `receiver.py`: the one the computer uses. At startup it raises the shoulder, then moves the
  base and wrist to 0 and opens the claw. Then it reads 16-byte joint-target packets
  (4 big-endian float32: base, shoulder, wrist, gripper), clamps them, moves the motors, and
  streams `O` + measured angles back. It exits when the computer disconnects or the Bluetooth
  button is pressed.
- `teleop.py` (`lego-arm hub teleop`): standalone handheld control. Lay the hub flat until it
  beeps, then tilt and turn it: yaw drives the turntable, pitch the shoulder, roll the wrist,
  and the color sensor's reflection opens and closes the claw.
- `diagnostics.py` (`lego-arm hub diagnostics`): prints hub state, IMU, motor angles and the
  color sensor reading.
- `jog_test.py` (`lego-arm hub jog_test`): moves each motor +/-20 deg and prints commanded vs
  measured angles.

## Wiring

Port A: shoulder (lift), B: turntable (base), C: color sensor, D: wrist, F: claw.
