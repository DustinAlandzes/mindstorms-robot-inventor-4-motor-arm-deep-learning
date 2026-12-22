"""LeRobot plugin for a LEGO Mindstorms Robot Inventor 4-motor arm (Pybricks over Bluetooth).

`lerobot-record --robot.type=lego_4_motor_arm ...` finds it once this package is installed."""
from .config_lego_4_motor_arm import Lego4MotorArmConfig
from .lego_4_motor_arm import Lego4MotorArm

__all__ = ["Lego4MotorArm", "Lego4MotorArmConfig"]
