from __future__ import annotations

import logging
from functools import cached_property

from lerobot.cameras import make_cameras_from_configs
from lerobot.lerobot_types import RobotAction, RobotObservation
from lerobot.robots.robot import Robot
from lerobot.utils.decorators import check_if_already_connected, check_if_not_connected
from lerobot_teleoperator_lego.shared_transport import acquire_lego_hub_transport

from .config_four_motor_lego_arm import FourMotorLegoArmConfig
from .protocol import ACTION_KEYS, DEFAULT_POSE, JointPacket

logger = logging.getLogger(__name__)


class FourMotorLegoArm(Robot):
    config_class = FourMotorLegoArmConfig
    name = "4_motor_lego_arm"

    def __init__(self, config: FourMotorLegoArmConfig):
        super().__init__(config)
        self.config = config
        self.shared_transport = None
        self.cameras = make_cameras_from_configs(config.cameras)
        self._last_observation = JointPacket()
        self._warned_no_observation = False

    @property
    def _joint_features(self) -> dict[str, type]:
        return {key: float for key in ACTION_KEYS}

    @property
    def _camera_features(self) -> dict[str, tuple[int, int, int]]:
        features: dict[str, tuple[int, int, int]] = {}
        for camera_name, camera_config in self.config.cameras.items():
            if camera_config.width is None or camera_config.height is None:
                raise ValueError(f"Camera '{camera_name}' must define width and height.")
            features[camera_name] = (camera_config.height, camera_config.width, 3)
        return features

    @cached_property
    def observation_features(self) -> dict[str, type | tuple[int, int, int]]:
        return {**self._joint_features, **self._camera_features}

    @cached_property
    def action_features(self) -> dict[str, type]:
        return self._joint_features

    @property
    def is_connected(self) -> bool:
        transport_connected = self.shared_transport is not None and self.shared_transport.is_connected
        return transport_connected and all(camera.is_connected for camera in self.cameras.values())

    @check_if_already_connected
    def connect(self, calibrate: bool = True) -> None:
        self.shared_transport = acquire_lego_hub_transport(self.config)
        try:
            for camera in self.cameras.values():
                camera.connect()
        except Exception:
            self.shared_transport.release()
            self.shared_transport = None
            raise
        logger.info("%s connected.", self)

    @property
    def is_calibrated(self) -> bool:
        return True

    def calibrate(self) -> None:
        return None

    def configure(self) -> None:
        return None

    @check_if_not_connected
    def get_observation(self) -> RobotObservation:
        if self.shared_transport.has_observation():
            self._last_observation = JointPacket.from_action_dict(self.shared_transport.read_latest_observation())
        elif not self._warned_no_observation:
            # Keep the zero default instead of reporting it as a real reading.
            logger.warning("No observation packet received from the LEGO hub yet; reporting zeros.")
            self._warned_no_observation = True

        observation: RobotObservation = {str(k): v for k, v in self._last_observation.to_action_dict().items()}
        for camera_name, camera in self.cameras.items():
            observation[camera_name] = camera.read_latest()
        return observation

    @check_if_not_connected
    def send_action(self, action: RobotAction) -> RobotAction:
        packet = JointPacket.from_action_dict(action)
        if self.config.command_mode == "packet_write":
            self.shared_transport.write_action(packet.to_action_dict())
        return {str(k): v for k, v in packet.to_action_dict().items()}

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
        logger.info("%s disconnected.", self)
