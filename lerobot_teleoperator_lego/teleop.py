from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal
import warnings

import serial  # type: ignore[import-untyped]

from lerobot.lerobot_types import RobotAction
from lerobot.teleoperators.config import TeleoperatorConfig
from lerobot.teleoperators.teleoperator import Teleoperator

from .protocol import ACTION_KEYS, JointPacket, PACKET_SIZE, zero_action


def _get_shared_transport(config: "LegoTeleopConfig"):
    from .shared_transport import acquire_lego_hub_transport

    return acquire_lego_hub_transport(config)


@TeleoperatorConfig.register_subclass("lego_teleop")
@dataclass
class LegoTeleopConfig(TeleoperatorConfig):
    transport: Literal["pybricks_ble", "serial"] = "pybricks_ble"
    hub_name: str = "Pybricks Hub"
    program_path: str | None = "gyro/gyro.py"
    autostart_program: bool = True
    discover_timeout_s: float = 10.0
    wait_for_first_packet_s: float = 30.0
    port: str | None = None
    baudrate: int = 115200

    def __post_init__(self) -> None:
        if self.transport == "serial" and not self.port:
            raise ValueError("`port` is required when `transport=serial`.")


class LegoTeleop(Teleoperator):
    config_class = LegoTeleopConfig
    name = "lego_teleop"

    def __init__(self, config: LegoTeleopConfig):
        super().__init__(config)
        self.config = config
        self.serial_connection: serial.Serial | None = None
        self.shared_transport = None
        self.latest_action = zero_action()

    @property
    def action_features(self) -> dict[str, type]:
        return {name: float for name in ACTION_KEYS}

    @property
    def feedback_features(self) -> dict[str, type]:
        return {}

    @property
    def is_connected(self) -> bool:
        if self.config.transport == "pybricks_ble":
            return self.shared_transport is not None and self.shared_transport.is_connected
        return self.serial_connection is not None and self.serial_connection.is_open

    @property
    def is_calibrated(self) -> bool:
        return True

    def connect(self, calibrate: bool = True) -> None:
        if self.config.transport == "pybricks_ble":
            self.shared_transport = _get_shared_transport(self.config)
            if calibrate:
                self.calibrate()
            return

        try:
            self.serial_connection = serial.Serial(self.config.port, self.config.baudrate, timeout=1)
            self.serial_connection.reset_input_buffer()
            print(f"Successfully connected to Lego Hub on {self.config.port}")
        except serial.SerialException as error:
            raise RuntimeError(f"Could not connect to Lego Hub on {self.config.port}: {error}") from error

        if calibrate:
            self.calibrate()

    def calibrate(self) -> None:
        return None

    def configure(self) -> None:
        return None

    def disconnect(self) -> None:
        if self.shared_transport is not None:
            self.shared_transport.release()
            self.shared_transport = None

        serial_connection = self.serial_connection
        if serial_connection is not None and serial_connection.is_open:
            serial_connection.close()
        self.serial_connection = None

    def get_action(self) -> RobotAction:
        if self.config.transport == "pybricks_ble":
            if self.shared_transport is None or not self.shared_transport.is_connected:
                raise RuntimeError("Lego teleoperator is not connected.")
            self.latest_action = self.shared_transport.read_latest_action()
            return dict(self.latest_action)

        serial_connection = self.serial_connection
        if serial_connection is None or not serial_connection.is_open:
            raise RuntimeError("Lego teleoperator is not connected.")

        while serial_connection.in_waiting >= PACKET_SIZE:
            data = serial_connection.read(PACKET_SIZE)
            if len(data) != PACKET_SIZE:
                break
            try:
                self.latest_action = JointPacket.from_bytes(data).to_action_dict()
            except ValueError:
                warnings.warn("Received malformed data packet from Lego Hub. Skipping.")

        return self.latest_action

    def send_feedback(self, feedback: dict[str, Any]) -> None:
        return None