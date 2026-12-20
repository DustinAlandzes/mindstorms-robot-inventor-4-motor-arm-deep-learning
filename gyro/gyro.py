from pybricks.hubs import PrimeHub  # type: ignore[import-not-found]
from pybricks.parameters import Button, Color, Direction, Port  # type: ignore[import-not-found]
from pybricks.pupdevices import ColorSensor, Motor  # type: ignore[import-not-found]
from pybricks.tools import StopWatch, wait  # type: ignore[import-not-found]
import ustruct  # type: ignore[import-not-found]
from usys import stdout  # type: ignore[import-not-found]

DEFAULT_SPEED = 1000
DEFAULT_ACCELERATION = 800
# Loop period. Caps fresh samples at about 20 Hz, so LEGO_FPS in pipeline_config.zsh defaults to 20.
# If you change this, change LEGO_FPS to match.
UPDATE_INTERVAL_MS = 50
FLAT_TOLERANCE = 10
NOTE_FREQS = [16.35, 17.32, 18.35, 19.45, 20.60, 21.83, 23.12, 24.50, 25.96, 27.50, 29.14, 30.87]
ACTION_PACKET_TYPE = b"A"
OBSERVATION_PACKET_TYPE = b"O"


def clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))


def note_to_frequency(note: int) -> float:
    return NOTE_FREQS[note % 12] * (2 ** (note // 12))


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


def controller_is_flat() -> bool:
    pitch, roll = hub.imu.tilt(calibrated=False)
    return abs(pitch) <= FLAT_TOLERANCE and abs(roll) <= FLAT_TOLERANCE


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

hub = PrimeHub()
motor_a = Motor(Port.A, Direction.COUNTERCLOCKWISE)
motor_b = Motor(Port.B)
colorsensor_c = ColorSensor(Port.C)
motor_d = Motor(Port.D)
motor_f = Motor(Port.F)

def initialize_arm() -> bool:
    global host_was_connected
    host_was_connected = host_connected()
    print("boot", hub.system.info())

    for motor in (motor_a, motor_b, motor_d, motor_f):
        set_motor_limits(motor)

    motor_b.run_target(DEFAULT_SPEED, 0, wait=False)
    motor_a.run_target(DEFAULT_SPEED, 0, wait=False)
    motor_d.run_target(DEFAULT_SPEED, 0, wait=False)

    while not motor_a.done() or not motor_b.done() or not motor_d.done():
        wait(10)

    motor_b.reset_angle(0)
    motor_a.reset_angle(0)
    motor_d.reset_angle(0)

    motor_f.run_target(DEFAULT_SPEED, nearest_wrapped_target(motor_f, 310))

    hub.light.on(Color.RED)
    print("waiting_for_flat")
    while not hub.imu.ready() or not controller_is_flat():
        # Manual abort: Bluetooth button or host disconnect, no auto-continue.
        if stop_requested():
            print("aborted_during_startup")
            return False
        hub.speaker.beep(note_to_frequency(60), 200)
        wait(1000)

    wait(1000)
    hub.speaker.beep(note_to_frequency(67), 200)
    hub.imu.reset_heading(0)
    hub.light.on(Color.GREEN)
    hub.speaker.beep(note_to_frequency(72), 200)
    print("ready")
    print("stream_start")
    return True


def update_turntable(yaw: float) -> None:
    set_target(motor_b, yaw * -3)


def update_lift(pitch: float) -> None:
    set_target(motor_a, clamp(pitch, -20, 50) * -3)


def update_wrist(roll_angle: float) -> None:
    roll = clamp(roll_angle / 90, -1, 1)
    set_target(motor_d, roll * abs(roll) * 180)


def update_claw(reflection: int) -> None:
    claw_target = reflection * 0.7 - 50
    set_target(motor_f, nearest_wrapped_target(motor_f, claw_target))


def compute_target_packet() -> bytes:
    yaw = clamp(hub.imu.heading(), -90, 90)
    pitch, roll_angle = hub.imu.tilt()
    reflection = colorsensor_c.reflection()

    target_base = yaw * -3
    target_shoulder = clamp(pitch, -20, 50) * -3

    roll_fraction = clamp(roll_angle / 90, -1, 1)
    target_wrist = roll_fraction * abs(roll_fraction) * 180

    target_claw = reflection * 0.7 - 50
    return ustruct.pack("!ffff", target_base, target_shoulder, target_wrist, target_claw)


def stream_action_packet(payload: bytes) -> None:
    stdout.buffer.write(ACTION_PACKET_TYPE + payload)


def stream_observation_packet() -> None:
    payload = ustruct.pack(
        "!ffff",
        motor_b.angle(),
        motor_a.angle(),
        motor_d.angle(),
        wrap_angle(motor_f.angle()),
    )
    stdout.buffer.write(OBSERVATION_PACKET_TYPE + payload)


def apply_target_packet(payload: bytes) -> None:
    target_base, target_shoulder, target_wrist, target_claw = ustruct.unpack("!ffff", payload)
    set_target(motor_b, target_base)
    set_target(motor_a, target_shoulder)
    set_target(motor_d, target_wrist)
    set_target(motor_f, nearest_wrapped_target(motor_f, target_claw))


def main() -> None:
    if not initialize_arm():
        return
    while not stop_requested():
        stream_observation_packet()
        target_payload = compute_target_packet()
        stream_action_packet(target_payload)
        apply_target_packet(target_payload)
        wait(UPDATE_INTERVAL_MS)
    print("stopped")


try:
    main()
except Exception as error:
    hub.light.on(Color.ORANGE)
    print("fatal", type(error).__name__, error)
    raise
finally:
    stop_all_motors()