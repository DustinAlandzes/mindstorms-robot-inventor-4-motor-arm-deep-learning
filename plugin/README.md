# lerobot_robot_lego_4_motor_arm

A [LeRobot](https://github.com/huggingface/lerobot) plugin for the LEGO Mindstorms Robot Inventor (51515)
4-motor arm, built from the [One Kit 4 Motor Arm](https://www.onekitprojects.com/51515/4-motor-arm) design.
It talks to the hub over Bluetooth through [Pybricks](https://pybricks.com), so no other hardware is needed.

```zsh
pip install lerobot-robot-lego-4-motor-arm
```

LeRobot finds the plugin by itself. Use the type `lego_4_motor_arm` anywhere LeRobot takes a robot:

```zsh
lerobot-record --robot.type=lego_4_motor_arm \
  --robot.cameras='{front: {type: opencv, index_or_path: 0, width: 1280, height: 720, fps: 30}}' ...
```

```python
from lerobot_robot_lego_4_motor_arm import Lego4MotorArm, Lego4MotorArmConfig

robot = Lego4MotorArm(Lego4MotorArmConfig())
robot.connect()  # uploads and starts the hub program
print(robot.get_observation())  # {"base_pan.pos": 0.0, "shoulder_tilt.pos": -95.0, ...}
robot.send_action({"base_pan.pos": -40.0})
robot.disconnect()
```

| Config | Default | |
| --- | --- | --- |
| `hub_name` | `"Pybricks Hub"` | the name the hub advertises |
| `first_packet_timeout_s` | `30.0` | how long to wait for the hub program to start |
| `cameras` | none | any LeRobot cameras |

**Joints** (motor degrees, as the hub reports them; actions are absolute targets, clamped to the travel range):

| Key | Motor port | Travel |
| --- | --- | --- |
| `base_pan.pos` | B, turntable | -270 to 270 |
| `shoulder_tilt.pos` | A, lift | -150 to 60 |
| `wrist_roll.pos` | D, wrist | -180 to 180 |
| `gripper.pos` | F, claw | -170 (open) to 21 (closed) |

Port C (color sensor) is not used.

## One-time hub setup: install Pybricks firmware

The hub needs Pybricks firmware instead of the LEGO firmware (you can switch back later).

1. Open <https://code.pybricks.com> in Chrome or Edge.
2. Turn the hub off.
3. Hold the Bluetooth button and plug the hub into your computer with a USB cable that carries data
   (a charge-only cable won't work). Let go when the light flashes colors: the hub is in update (DFU) mode.
4. In Pybricks Code, open the settings and choose "Install Pybricks firmware". Keep the default hub name, `Pybricks Hub`.

You never upload the hub program yourself: `connect()` sends `receiver.py` and starts it.
Stock firmware turns the hub off after 3 minutes with nothing connected; press the center button to turn it back on.

## How it works

`receiver.py` runs on the hub. At startup it raises the shoulder, moves the base and wrist to 0 and opens the claw.
Then it reads 16-byte packets (four big-endian float32 joint targets: base, shoulder, wrist, gripper), clamps them,
moves the motors, and streams `O` + the four measured angles back. It exits when the computer disconnects or the
Bluetooth button is pressed, because a Pybricks hub only advertises when no program is running.

The first Bluetooth connection on macOS often drops during service discovery; `connect()` retries once.

## More

This plugin is the robot interface only. The [full project](https://github.com/DustinAlandzes/mindstorms-robot-inventor-4-motor-arm-deep-learning)
adds the scripted pick and place, a fine-tuned SmolVLA policy, and a chat app on top of it.
