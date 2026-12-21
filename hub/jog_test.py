from pybricks.hubs import PrimeHub
from pybricks.parameters import Direction, Port, Stop
from pybricks.pupdevices import Motor
from pybricks.tools import wait

hub = PrimeHub()
# Lift (A) is intentionally counterclockwise, matching teleop.py.
motors = [
    ("A", Motor(Port.A, Direction.COUNTERCLOCKWISE)),
    ("B", Motor(Port.B)),
    ("D", Motor(Port.D)),
    ("F", Motor(Port.F)),
]
JOG = 20
SPEED = 100

for label, motor in motors:
    start = motor.angle()
    results = []
    for delta in (JOG, -2 * JOG, JOG):
        before = motor.angle()
        try:
            motor.run_angle(SPEED, delta, then=Stop.HOLD, wait=True)
        except Exception as error:
            print(label, "error", type(error).__name__, error)
            break
        wait(200)
        results.append((delta, motor.angle() - before))
    motor.stop()
    print(label, "start", start, "end", motor.angle(), "moves(cmd, got)", results)
    wait(300)
print("done")
