from dataclasses import dataclass, field

from lerobot.cameras import CameraConfig
from lerobot.robots.config import RobotConfig


@RobotConfig.register_subclass("lego_4_motor_arm")
@dataclass
class Lego4MotorArmConfig(RobotConfig):
    """The arm over Pybricks Bluetooth. Connecting uploads and starts the hub program."""

    hub_name: str = "Pybricks Hub"  # the name the hub advertises
    first_packet_timeout_s: float = 30.0  # how long to wait for the hub program to start
    cameras: dict[str, CameraConfig] = field(default_factory=dict)
