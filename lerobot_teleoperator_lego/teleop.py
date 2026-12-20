from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from lerobot.lerobot_types import RobotAction
from lerobot.teleoperators.config import TeleoperatorConfig
from lerobot.teleoperators.teleoperator import Teleoperator

from .protocol import ACTION_KEYS
from .shared_transport import acquire_lego_hub_transport


@TeleoperatorConfig.register_subclass("lego_teleop")
@dataclass
class LegoTeleopConfig(TeleoperatorConfig):
    """The hub running gyro/gyro.py is the controller; its streamed joint targets are the actions."""

    hub_name: str = "Pybricks Hub"
    program_path: str | None = "gyro/gyro.py"
    autostart_program: bool = True
    discover_timeout_s: float = 10.0
    wait_for_first_packet_s: float = 30.0


class LegoTeleop(Teleoperator):
    config_class = LegoTeleopConfig
    name = "lego_teleop"

    def __init__(self, config: LegoTeleopConfig):
        super().__init__(config)
        self.config = config
        self.shared_transport = None

    @property
    def action_features(self) -> dict[str, type]:
        return {name: float for name in ACTION_KEYS}

    @property
    def feedback_features(self) -> dict[str, type]:
        return {}

    @property
    def is_connected(self) -> bool:
        return self.shared_transport is not None and self.shared_transport.is_connected

    @property
    def is_calibrated(self) -> bool:
        return True

    def connect(self, calibrate: bool = True) -> None:
        self.shared_transport = acquire_lego_hub_transport(self.config)

    def calibrate(self) -> None:
        return None

    def configure(self) -> None:
        return None

    def disconnect(self) -> None:
        if self.shared_transport is not None:
            self.shared_transport.release()
            self.shared_transport = None

    def get_action(self) -> RobotAction:
        if not self.is_connected:
            raise RuntimeError("Lego teleoperator is not connected.")
        return dict(self.shared_transport.read_latest_action())

    def send_feedback(self, feedback: dict[str, Any]) -> None:
        return None
