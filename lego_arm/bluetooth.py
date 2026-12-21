"""Bluetooth connection to the hub and the packet format.

The hub runs `hub/receiver.py` (Pybricks). Packets:
- PC -> hub: 16 bytes, four big-endian float32 joint targets (base, shoulder, wrist, gripper).
- hub -> PC: after the line `stream_start`, 17-byte packets: `O` + measured angles
  (`hub/teleop.py` also sends `A` + its targets).
"""
from __future__ import annotations

import asyncio
import math
import struct
import threading
import time
from pathlib import Path

KEYS = ("base_pan.pos", "shoulder_tilt.pos", "wrist_roll.pos", "gripper.pos")
# hub/receiver.py's startup pose: shoulder raised first, then base and wrist to 0, claw at -50.
DEFAULT_POSE = {"base_pan.pos": 0.0, "shoulder_tilt.pos": -95.0, "wrist_roll.pos": 0.0, "gripper.pos": -50.0}
RECEIVER = Path(__file__).resolve().parents[1] / "hub" / "receiver.py"

FORMAT = "!ffff"
SIZE = struct.calcsize(FORMAT)  # 16
TYPES = (ord("A"), ord("O"))
MAX_PLAUSIBLE = 1.0e5  # joint values are at most a few thousand degrees


def pack(joints: dict[str, float]) -> bytes:
    return struct.pack(FORMAT, *(float(joints[k]) for k in KEYS))


def unpack(payload: bytes) -> dict[str, float]:
    return dict(zip(KEYS, struct.unpack(FORMAT, payload), strict=True))


class PacketParser:
    """Decodes the hub's stdout: skips text until `stream_start`, then reads typed packets,
    resynchronizing when a dropped byte shifts the stream."""

    def __init__(self) -> None:
        self.started = False
        self.latest: dict[str, dict[str, float]] = {}  # "A"/"O" -> joints
        self.counts = {"A": 0, "O": 0, "resync": 0}
        self._buf = bytearray()

    def feed(self, data: bytes) -> None:
        self._buf.extend(data)
        if not self.started:
            ends = [self._buf.rfind(m) + len(m) for m in (b"stream_start\r\n", b"stream_start\n") if m in self._buf]
            if not ends:
                del self._buf[:-128]  # keep only a tail that may hold a split marker
                return
            self.started = True
            del self._buf[:max(ends)]
        while self._buf:
            if self._buf[0] not in TYPES:
                del self._buf[0]
                continue
            if len(self._buf) < SIZE + 1:
                return
            payload = bytes(self._buf[1:SIZE + 1])
            if not self._plausible(payload):
                # A payload byte equal to b"A"/b"O" was read as a type byte: skip one and rescan.
                self.counts["resync"] += 1
                del self._buf[0]
                continue
            kind = chr(self._buf[0])
            del self._buf[:SIZE + 1]
            self.latest[kind] = unpack(payload)
            self.counts[kind] += 1

    def _plausible(self, payload: bytes) -> bool:
        values = struct.unpack(FORMAT, payload)
        if not all(math.isfinite(v) and abs(v) <= MAX_PLAUSIBLE for v in values):
            return False
        # If the next byte is already here it must start another packet.
        return len(self._buf) <= SIZE + 1 or self._buf[SIZE + 1] in TYPES


class Hub:
    """Starts `program` on the hub and exchanges packets with it.

    `joints()` is the latest measured pose (DEFAULT_POSE-shaped zeros until the first packet).
    On close the hub program is stopped first: the hub doesn't advertise while a program
    runs, so leaving it running would make the hub unreachable.
    """

    def __init__(self, name: str = "Pybricks Hub", program: str | Path = RECEIVER):
        self.name, self.program = name, str(Path(program).resolve())
        self._hub = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._parser = PacketParser()
        self._lock = threading.Lock()
        self._first_packet = threading.Event()

    def connect(self, first_packet_timeout_s: float = 30.0) -> None:
        try:
            self._connect_once()
        except Exception as error:  # noqa: BLE001
            # macOS CoreBluetooth often drops the first connection during service discovery.
            print(f"connect failed ({type(error).__name__}: {error}); retrying once", flush=True)
            self.close()
            time.sleep(2)
            self._connect_once()
        if not self._first_packet.wait(first_packet_timeout_s):
            self.close()
            raise RuntimeError("the hub program started but sent no data")

    def joints(self) -> dict[str, float]:
        with self._lock:
            return dict(self._parser.latest.get("O", dict.fromkeys(KEYS, 0.0)))

    def send(self, targets: dict[str, float]) -> None:
        payload = pack(targets)
        asyncio.run_coroutine_threadsafe(self._hub.write(payload), self._loop).result()

    def close(self) -> None:
        if self._loop is None:
            return
        if self._hub is not None:
            try:
                asyncio.run_coroutine_threadsafe(self._disconnect(), self._loop).result(timeout=10)
            except Exception as error:  # noqa: BLE001
                print(f"disconnect: {type(error).__name__}: {error}", flush=True)
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._loop = self._hub = None
        self._parser = PacketParser()
        self._first_packet.clear()

    # -- internals ------------------------------------------------------------
    def _connect_once(self) -> None:
        self._loop = asyncio.new_event_loop()
        threading.Thread(target=self._loop.run_forever, name="lego-hub", daemon=True).start()
        try:
            asyncio.run_coroutine_threadsafe(self._start(), self._loop).result()
        except TimeoutError as error:
            raise RuntimeError("the hub isn't advertising over Bluetooth. Turn it on with the center button "
                               "(if its light is green, a program is still running: press the Bluetooth button once)") from error

    async def _start(self) -> None:
        from pybricksdev.ble import find_device
        from pybricksdev.connections.pybricks import PybricksHubBLE

        hub = PybricksHubBLE(await find_device(self.name, timeout=10.0))
        await hub.connect()
        hub.stdout_observable.subscribe(self._on_stdout)
        self._hub = hub
        await hub.run(self.program, wait=False, print_output=False, line_handler=False)

    async def _disconnect(self) -> None:
        try:
            await asyncio.wait_for(self._hub.stop_user_program(), timeout=2.0)
        finally:
            await self._hub.disconnect()

    def _on_stdout(self, data: bytes) -> None:
        with self._lock:
            self._parser.feed(data)
            if "O" in self._parser.latest:
                self._first_packet.set()
