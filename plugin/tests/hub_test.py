import pybricksdev.ble
import pybricksdev.connections.pybricks
import pytest

from lerobot_robot_lego_4_motor_arm import hub as bluetooth
from lerobot_robot_lego_4_motor_arm.hub import DEFAULT_POSE, KEYS, Hub, PacketParser, pack, unpack


def packet(kind: str, *values: float) -> bytes:
    return kind.encode() + pack(dict(zip(KEYS, values, strict=True)))


def test_pack_roundtrip():
    joints = dict(zip(KEYS, (1.5, -95.0, 0.0, 20.0), strict=True))
    assert unpack(pack(joints)) == joints


def test_ignores_text_before_stream_start():
    parser = PacketParser()
    parser.feed(b"boot {'reset_reason': 0}\nready\n" + packet("O", 9, 9, 9, 9))
    assert not parser.started and parser.latest is None
    parser.feed(b"stream_start\n" + packet("O", 1, 2, 3, 4))
    assert parser.latest == dict(zip(KEYS, (1, 2, 3, 4), strict=True))


def test_packet_split_across_reads():
    parser = PacketParser()
    first, second = packet("O", 1, 2, 3, 4), packet("O", 5, 6, 7, 8)
    parser.feed(b"stream_start\n" + first[:6])
    assert parser.started and parser.latest is None
    parser.feed(first[6:])
    assert parser.latest["base_pan.pos"] == 1
    parser.feed(second)
    assert parser.latest["base_pan.pos"] == 5


def test_resyncs_after_dropped_byte():
    parser = PacketParser()
    damaged = packet("O", 1, 2, 3, 4)
    damaged = damaged[:5] + damaged[6:]  # lost byte: the frame swallows the next type byte
    good = b"".join(packet("O", float(i), 2, 3, 4) for i in range(100, 104))
    parser.feed(b"stream_start\n" + damaged + good)
    assert parser.counts["resync"] >= 1
    assert parser.counts["packets"] == 4 and parser.latest["base_pan.pos"] == 103


def test_skips_type_byte_followed_by_garbage():
    parser = PacketParser()
    valid = packet("O", 7, 8, 9, 10)
    parser.feed(b"stream_start\n" + b"O" + b"\xff" * 16 + valid + valid)
    assert parser.counts["packets"] == 2 and parser.latest["base_pan.pos"] == 7


class FakeBLE:
    """pybricksdev's PybricksHubBLE: `run` starts a fake hub program that prints the stream."""

    instances: list = []
    fail_connects = 0
    output = b"ready\nstream_start\n"

    def __init__(self, device):
        self.writes, self.calls = [], []
        FakeBLE.instances.append(self)

    async def connect(self):
        if FakeBLE.fail_connects:
            FakeBLE.fail_connects -= 1
            raise OSError("disconnected")  # what macOS does on the first try
        self.calls.append("connect")

    @property
    def stdout_observable(self):
        fake = self

        class Observable:
            def subscribe(self, callback):
                fake.on_stdout = callback
        return Observable()

    async def run(self, program, **kwargs):
        self.calls.append(("run", program))
        self.on_stdout(FakeBLE.output)

    async def write(self, payload):
        self.writes.append(payload)

    async def stop_user_program(self):
        self.calls.append("stop")

    async def disconnect(self):
        self.calls.append("disconnect")


@pytest.fixture
def fake_ble(monkeypatch):
    async def find_device(name, timeout):
        return name
    monkeypatch.setattr(pybricksdev.ble, "find_device", find_device)
    monkeypatch.setattr(pybricksdev.connections.pybricks, "PybricksHubBLE", FakeBLE)
    monkeypatch.setattr(bluetooth.time, "sleep", lambda s: None)  # the 2 s pause before the retry
    FakeBLE.instances, FakeBLE.fail_connects = [], 0
    FakeBLE.output = b"ready\nstream_start\n" + b"O" + pack(DEFAULT_POSE)
    return FakeBLE


def test_hub_connects_sends_and_stops_the_program_on_close(fake_ble):
    hub = Hub()
    hub.connect()
    assert hub.joints() == DEFAULT_POSE
    hub.send({**DEFAULT_POSE, "base_pan.pos": 30.0})
    ble = fake_ble.instances[-1]
    assert unpack(ble.writes[-1])["base_pan.pos"] == 30.0
    assert ble.calls[1] == ("run", str(bluetooth.RECEIVER))
    hub.close()
    assert ble.calls[-2:] == ["stop", "disconnect"]  # a running program would hide the hub


def test_hub_retries_the_first_failed_connect_once(fake_ble):
    fake_ble.fail_connects = 1
    hub = Hub()
    hub.connect()
    assert len(fake_ble.instances) == 2 and hub.joints() == DEFAULT_POSE
    hub.close()
    fake_ble.fail_connects = 2
    with pytest.raises(OSError):
        Hub().connect()


def test_hub_gives_up_when_the_program_sends_nothing(fake_ble):
    fake_ble.output = b"ready\n"
    with pytest.raises(RuntimeError, match="sent no data"):
        Hub().connect(first_packet_timeout_s=0.1)
    assert fake_ble.instances[-1].calls[-2:] == ["stop", "disconnect"]
