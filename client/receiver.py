from pybricks.hubs import PrimeHub  # type: ignore[import-not-found]
from pybricks.parameters import Button, Color, Direction, Port  # type: ignore[import-not-found]
from pybricks.pupdevices import Motor  # type: ignore[import-not-found]
from pybricks.tools import StopWatch, wait  # type: ignore[import-not-found]
import micropython  # type: ignore[import-not-found]
import ustruct  # type: ignore[import-not-found]
from usys import stdin, stdout  # type: ignore[import-not-found]

DEFAULT_SPEED = 1000
DEFAULT_ACCELERATION = 800
PACKET_SIZE = 16
# Travel limits in motor degrees.
# Out-of-range or NaN targets from the host are clamped so a bad packet cannot drive a joint into a stop.
BASE_LIMITS = (-270, 270)
SHOULDER_LIMITS = (-150, 60)
WRIST_LIMITS = (-180, 180)
# Claw (port F) measured travel: +21 fully closed (hard stop) to about -201 fully open.
# Stay above -180 because observations wrap at +/-180.
GRIPPER_LIMITS = (-170, 21)
OBSERVATION_PACKET_TYPE = b"O"


def clamp_target(value: float, limits: tuple) -> float:
    if value != value:  # NaN
        raise ValueError("NaN target")
    return max(limits[0], min(limits[1], value))


def set_motor_limits(motor: Motor) -> None:
    motor.control.limits(DEFAULT_SPEED, DEFAULT_ACCELERATION)


def set_target(motor: Motor, target: float, speed: int = DEFAULT_SPEED) -> None:
    motor.run_target(speed, target, wait=False)


def nearest_wrapped_target(motor: Motor, target: float) -> float:
    current = motor.angle()
    delta = ((target - current + 180) % 360) - 180
    return current + delta


def wrap_angle(angle: float) -> float:
    return ((angle + 180) % 360) - 180


def stop_all_motors() -> None:
    motor_a.stop()
    motor_b.stop()
    motor_d.stop()
    motor_f.stop()


HOST_CHECK_INTERVAL_MS = 250
host_was_connected = False
host_check_timer = StopWatch()


def host_connected() -> bool:
    return hub.system.info()["host_connected_ble"]


def host_lost() -> bool:
    # The hub only advertises when no program is running, so a program left
    # running after the PC disconnects makes the hub unreachable until the
    # button is pressed. Exit instead once the host that started us is gone.
    if not host_was_connected or host_check_timer.time() < HOST_CHECK_INTERVAL_MS:
        return False
    host_check_timer.reset()
    return not host_connected()


def stop_requested() -> bool:
    return Button.BLUETOOTH in hub.buttons.pressed() or host_lost()


def read_exactly(size: int) -> bytes | None:
    buffer = bytearray()
    while len(buffer) < size and not stop_requested():
        chunk = stdin.buffer.read(size - len(buffer))
        if not chunk:
            wait(10)
            continue
        buffer.extend(chunk)

    if len(buffer) != size:
        return None

    return bytes(buffer)


# Startup pose. The shoulder is raised first so the arm never sweeps low across
# the stands (shoulder 0 is the lowered position). Angles are not reset: the
# motors report absolute positions, and resetting after a short stop would shift
# the zero by a few degrees every session.
SAFE_SHOULDER = -95


def wait_done(*motors: Motor) -> bool:
    while not all(motor.done() for motor in motors):
        if stop_requested():
            return False
        wait(10)
    return True


def initialize_arm() -> bool:
    for motor in (motor_a, motor_b, motor_d, motor_f):
        set_motor_limits(motor)
    motor_a.run_target(DEFAULT_SPEED, SAFE_SHOULDER, wait=False)
    if not wait_done(motor_a):
        return False
    motor_b.run_target(DEFAULT_SPEED, 0, wait=False)
    motor_d.run_target(DEFAULT_SPEED, 0, wait=False)
    if not wait_done(motor_b, motor_d):
        return False
    motor_f.run_target(DEFAULT_SPEED, nearest_wrapped_target(motor_f, 310))
    return True


def apply_targets(base: float, shoulder: float, wrist: float, gripper: float) -> None:
    # Clamp everything before moving anything, so a NaN leaves all four targets unchanged.
    base = clamp_target(base, BASE_LIMITS)
    shoulder = clamp_target(shoulder, SHOULDER_LIMITS)
    wrist = clamp_target(wrist, WRIST_LIMITS)
    gripper = clamp_target(gripper, GRIPPER_LIMITS)
    set_target(motor_b, base)
    set_target(motor_a, shoulder)
    set_target(motor_d, wrist)
    set_target(motor_f, nearest_wrapped_target(motor_f, gripper))


def stream_observation() -> None:
    payload = ustruct.pack(
        "!ffff",
        motor_b.angle(),
        motor_a.angle(),
        motor_d.angle(),
        wrap_angle(motor_f.angle()),
    )
    stdout.buffer.write(OBSERVATION_PACKET_TYPE + payload)


hub = PrimeHub()
motor_a = Motor(Port.A, Direction.COUNTERCLOCKWISE)
motor_b = Motor(Port.B)
motor_d = Motor(Port.D)
motor_f = Motor(Port.F)


def main() -> None:
    global host_was_connected
    micropython.kbd_intr(-1)
    host_was_connected = host_connected()
    if not initialize_arm():
        print("aborted_during_startup")
        return
    hub.light.on(Color.GREEN)
    print("ready")
    print("stream_start")
    stream_observation()

    while not stop_requested():
        payload = read_exactly(PACKET_SIZE)
        if payload is None:
            break

        base, shoulder, wrist, gripper = ustruct.unpack("!ffff", payload)
        try:
            apply_targets(base, shoulder, wrist, gripper)
        except ValueError:
            print("bad_packet")  # NaN target: keep the previous targets
        stream_observation()
        wait(20)

    print("stopped")


try:
    main()
except Exception as error:
    hub.light.on(Color.ORANGE)
    print("fatal", type(error).__name__, error)
    raise
finally:
    stop_all_motors()