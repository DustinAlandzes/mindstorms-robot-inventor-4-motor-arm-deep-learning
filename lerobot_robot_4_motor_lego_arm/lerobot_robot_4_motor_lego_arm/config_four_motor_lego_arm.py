from dataclasses import dataclass, field
from typing import Literal

from lerobot.cameras import CameraConfig
from lerobot.robots.config import RobotConfig


@RobotConfig.register_subclass("my_lego_arm")
@RobotConfig.register_subclass("4_motor_lego_arm")
@dataclass
class FourMotorLegoArmConfig(RobotConfig):
    transport: Literal["pybricks_ble", "serial"] = "pybricks_ble"
    hub_name: str = "Pybricks Hub"
    program_path: str | None = "gyro/gyro.py"
    autostart_program: bool = True
    discover_timeout_s: float = 10.0
    wait_for_first_packet_s: float = 30.0
    command_mode: Literal["observe_only", "packet_write"] = "observe_only"
    port: str | None = None
    baudrate: int = 115200
    read_timeout_s: float = 0.05
    write_timeout_s: float = 0.05
    echo_last_action_as_observation: bool = True
    cameras: dict[str, CameraConfig] = field(default_factory=dict)

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.transport == "serial" and not self.port:
            raise ValueError("`port` is required when `transport=serial`.")