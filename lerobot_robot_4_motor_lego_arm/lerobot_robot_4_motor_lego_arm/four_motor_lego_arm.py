from __future__ import annotations

import logging
from functools import cached_property
from typing import Any

import serial  # type: ignore[import-untyped]

from lerobot.cameras import make_cameras_from_configs
from lerobot.lerobot_types import RobotAction, RobotObservation
from lerobot.robots.robot import Robot
from lerobot.utils.decorators import check_if_already_connected, check_if_not_connected

from .config_four_motor_lego_arm import FourMotorLegoArmConfig
from .protocol import ACTION_KEYS, DEFAULT_POSE, PACKET_SIZE, JointPacket

logger = logging.getLogger(__name__)


def _get_pybricks_transport(config: FourMotorLegoArmConfig):
    try:
        from lerobot_teleoperator_lego.shared_transport import (  # type: ignore[import-not-found]
            acquire_lego_hub_transport,
        )
    except ImportError as error:
        raise RuntimeError(
            "Pybricks BLE mode requires `lerobot_teleoperator_lego` to be installed in the same environment."
        ) from error

    return acquire_lego_hub_transport(config)


class FourMotorLegoArm(Robot):
    config_class = FourMotorLegoArmConfig
    name = "4_motor_lego_arm"

    def __init__(self, config: FourMotorLegoArmConfig):
        super().__init__(config)
        self.config = config
        self.serial_connection: serial.Serial | None = None
        self.shared_transport = None
        self.cameras = make_cameras_from_configs(config.cameras)
        self._last_command = JointPacket()
        self._last_observation = JointPacket()
        self._received_observation_packet = False
        self._warned_no_observation = False

    @property
    def _echo_action_as_observation(self) -> bool:
        # Echoing the commanded action as the measured state is only a fallback for the serial
        # transport. With pybricks_ble the hub streams real telemetry, and echoing would leak the
        # action into the observation (state) the policy is trained on.
        return self.config.echo_last_action_as_observation and self.config.transport == "serial"

    @property
    def _joint_features(self) -> dict[str, type]:
        return {key: float for key in ACTION_KEYS}

    @property
    def _camera_features(self) -> dict[str, tuple[int, int, int]]:
        features: dict[str, tuple[int, int, int]] = {}
        for camera_name, camera_config in self.config.cameras.items():
            if camera_config.width is None or camera_config.height is None:
                raise ValueError(f"Camera '{camera_name}' must define width and height.")
            if getattr(camera_config, "use_rgb", True):
                features[camera_name] = (camera_config.height, camera_config.width, 3)
            if getattr(camera_config, "use_depth", False):
                features[f"{camera_name}_depth"] = (camera_config.height, camera_config.width, 1)
        return features

    @cached_property
    def observation_features(self) -> dict[str, type | tuple[int, int, int]]:
        return {**self._joint_features, **self._camera_features}

    @cached_property
    def action_features(self) -> dict[str, type]:
        return self._joint_features

    @property
    def is_connected(self) -> bool:
        if self.config.transport == "pybricks_ble":
            transport_connected = self.shared_transport is not None and self.shared_transport.is_connected
            return transport_connected and all(camera.is_connected for camera in self.cameras.values())

        serial_connected = self.serial_connection is not None and self.serial_connection.is_open
        return serial_connected and all(camera.is_connected for camera in self.cameras.values())

    @check_if_already_connected
    def connect(self, calibrate: bool = True) -> None:
        if self.config.transport == "pybricks_ble":
            self.shared_transport = _get_pybricks_transport(self.config)
        else:
            try:
                self.serial_connection = serial.Serial(
                    port=self.config.port,
                    baudrate=self.config.baudrate,
                    timeout=self.config.read_timeout_s,
                    write_timeout=self.config.write_timeout_s,
                )
            except serial.SerialException as error:
                raise RuntimeError(
                    f"Could not connect to 4-motor LEGO arm on {self.config.port}: {error}"
                ) from error

            self.serial_connection.reset_input_buffer()
            self.serial_connection.reset_output_buffer()

        try:
            for camera in self.cameras.values():
                camera.connect()
        except Exception:
            if self.shared_transport is not None:
                self.shared_transport.release()
                self.shared_transport = None
            if self.serial_connection is not None and self.serial_connection.is_open:
                self.serial_connection.close()
            self.serial_connection = None
            raise

        if calibrate:
            self.calibrate()

        self.configure()
        logger.info("%s connected.", self)

    @property
    def is_calibrated(self) -> bool:
        return True

    def calibrate(self) -> None:
        return None

    def _drain_serial_packets(self) -> None:
        if self.serial_connection is None:
            return

        latest_packet: JointPacket | None = None
        while self.serial_connection.in_waiting >= PACKET_SIZE:
            payload = self.serial_connection.read(PACKET_SIZE)
            if len(payload) != PACKET_SIZE:
                break
            try:
                latest_packet = JointPacket.from_bytes(payload)
            except ValueError:
                logger.warning("Dropped malformed %s-byte telemetry packet.", len(payload))

        if latest_packet is not None:
            self._last_observation = latest_packet
            self._received_observation_packet = True

    def configure(self) -> None:
        if self.config.transport == "serial":
            self._drain_serial_packets()

    def _update_observation_from_shared_transport(self) -> None:
        if self.shared_transport is None:
            return

        if not self.shared_transport.has_observation():
            # No telemetry yet: keep the zero default instead of reporting it as a real reading.
            if not self._warned_no_observation:
                logger.warning("No observation packet received from the LEGO hub yet; reporting zeros.")
                self._warned_no_observation = True
            return

        latest_observation = self.shared_transport.read_latest_observation()
        latest_packet = JointPacket.from_action_dict(latest_observation)
        self._last_observation = latest_packet
        self._received_observation_packet = True

    @check_if_not_connected
    def get_observation(self) -> RobotObservation:
        if self.config.transport == "pybricks_ble":
            self._update_observation_from_shared_transport()
        else:
            self._drain_serial_packets()

        if not self._received_observation_packet and self._echo_action_as_observation:
            joint_observation = self._last_command.to_action_dict()
        else:
            joint_observation = self._last_observation.to_action_dict()

        observation: RobotObservation = {str(key): value for key, value in joint_observation.items()}
        for camera_name, camera in self.cameras.items():
            camera_config = self.config.cameras[camera_name]
            if getattr(camera_config, "use_rgb", True):
                observation[camera_name] = camera.read_latest()
            if getattr(camera_config, "use_depth", False):
                read_latest_depth = getattr(camera, "read_latest_depth", None)
                if read_latest_depth is None:
                    raise AttributeError(f"Camera '{camera_name}' does not provide depth frames.")
                observation[f"{camera_name}_depth"] = read_latest_depth()

        return observation

    @check_if_not_connected
    def send_action(self, action: RobotAction) -> RobotAction:
        packet = JointPacket.from_action_dict(action)
        if self.config.command_mode == "packet_write":
            if self.config.transport == "pybricks_ble":
                if self.shared_transport is None or not self.shared_transport.is_connected:
                    raise RuntimeError("4-motor LEGO arm is not connected.")
                self.shared_transport.write_action(packet.to_action_dict())
            else:
                serial_connection = self.serial_connection
                if serial_connection is None or not serial_connection.is_open:
                    raise RuntimeError("4-motor LEGO arm is not connected.")

                payload = packet.to_bytes()
                bytes_written = serial_connection.write(payload)
                if bytes_written != len(payload):
                    raise RuntimeError(
                        f"Expected to write {len(payload)} bytes to the LEGO arm, wrote {bytes_written}."
                    )

        self._last_command = packet
        if not self._received_observation_packet and self._echo_action_as_observation:
            self._last_observation = packet

        return {str(key): value for key, value in packet.to_action_dict().items()}

    @check_if_not_connected
    def reset_to_default_position(self) -> RobotAction:
        """Command the arm back to the hub's startup pose (needs command_mode=packet_write)."""
        if self.config.command_mode != "packet_write":
            raise RuntimeError("reset_to_default_position requires command_mode=packet_write.")
        return self.send_action(dict(DEFAULT_POSE))

    @check_if_not_connected
    def disconnect(self) -> None:
        for camera in self.cameras.values():
            camera.disconnect()

        if self.shared_transport is not None:
            self.shared_transport.release()
            self.shared_transport = None
        if self.serial_connection is not None and self.serial_connection.is_open:
            self.serial_connection.close()
        self.serial_connection = None
        logger.info("%s disconnected.", self)