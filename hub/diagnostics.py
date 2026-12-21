from pybricks.hubs import PrimeHub
from pybricks.parameters import Port
from pybricks.pupdevices import ColorSensor, Motor
from pybricks.tools import wait


def read_motor_angle(label, motor):
    try:
        print(label, "angle", motor.angle())
    except Exception as error:
        print(label, "error", type(error).__name__, error)


hub = PrimeHub()
motor_a = Motor(Port.A)
motor_b = Motor(Port.B)
motor_d = Motor(Port.D)
motor_f = Motor(Port.F)
sensor_c = ColorSensor(Port.C)

print("system_info", hub.system.info())
print("imu_ready", hub.imu.ready())
print("imu_stationary", hub.imu.stationary())
print("heading", hub.imu.heading())
print("tilt", hub.imu.tilt())

read_motor_angle("A", motor_a)
read_motor_angle("B", motor_b)
read_motor_angle("D", motor_d)
read_motor_angle("F", motor_f)

try:
    print("C reflection", sensor_c.reflection())
except Exception as error:
    print("C error", type(error).__name__, error)

wait(1000)