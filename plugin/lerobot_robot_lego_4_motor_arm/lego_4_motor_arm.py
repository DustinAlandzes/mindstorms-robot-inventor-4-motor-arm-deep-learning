import logging
from functools import cached_property

from lerobot.cameras import make_cameras_from_configs
from lerobot.lerobot_types import RobotAction, RobotObservation
from lerobot.robots.robot import Robot
from lerobot.utils.decorators import check_if_already_connected, check_if_not_connected

from .config_lego_4_motor_arm import Lego4MotorArmConfig
from .hub import KEYS, Hub, clamp

logger = logging.getLogger(__name__)


class Lego4MotorArm(Robot):
    """Turntable (base_pan), shoulder (shoulder_tilt), wrist (wrist_roll) and claw (gripper).

    Joint values are motor degrees as the hub reports them. Actions are absolute joint targets,
    clamped to the travel range before they are sent.
    """

    config_class = Lego4MotorArmConfig
    name = "lego_4_motor_arm"

    def __init__(self, config: Lego4MotorArmConfig):
        super().__init__(config)
        self.config = config
        self.hub = Hub(name=config.hub_name)
        self._target: dict[str, float] = {}  # last commanded joints
        self.cameras = make_cameras_from_configs(config.cameras)

    @property
    def _motors_ft(self) -> dict[str, type]:
        return dict.fromkeys(KEYS, float)

    @property
    def _cameras_ft(self) -> dict[str, tuple]:
        return {name: (cam.height, cam.width, 3) for name, cam in self.cameras.items()}

    @cached_property
    def observation_features(self) -> dict[str, type | tuple]:
        return {**self._motors_ft, **self._cameras_ft}

    @cached_property
    def action_features(self) -> dict[str, type]:
        return self._motors_ft

    @property
    def is_connected(self) -> bool:
        return self.hub.connected and all(cam.is_connected for cam in self.cameras.values())

    @check_if_already_connected
    def connect(self, calibrate: bool = True) -> None:
        # The motors report absolute angles and the arm needs no calibration, so `calibrate` is unused.
        self.hub.connect(first_packet_timeout_s=self.config.first_packet_timeout_s)
        self._target = self.hub.joints()
        for cam in self.cameras.values():
            cam.connect()
        logger.info(f"{self} connected.")

    @property
    def is_calibrated(self) -> bool:
        return True

    def calibrate(self) -> None:
        pass

    def configure(self) -> None:
        pass

    @check_if_not_connected
    def get_observation(self) -> RobotObservation:
        obs: RobotObservation = dict(self.hub.joints())
        for name, cam in self.cameras.items():
            obs[name] = cam.read_latest()
        return obs

    @check_if_not_connected
    def send_action(self, action: RobotAction) -> RobotAction:
        """Send joint targets (joints you leave out keep their last target). Returns what was sent."""
        applied = clamp({**self._target, **action})
        self.hub.send(applied)
        self._target = applied
        return applied

    @check_if_not_connected
    def disconnect(self) -> None:
        self.hub.close()
        for cam in self.cameras.values():
            cam.disconnect()
        logger.info(f"{self} disconnected.")
