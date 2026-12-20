from __future__ import annotations

import asyncio
import logging
import math
import struct
import threading
from pathlib import Path
from typing import Protocol

from pybricksdev.ble import find_device
from pybricksdev.connections.pybricks import PybricksHubBLE

from .protocol import (
    ACTION_PACKET_TYPE,
    JointPacket,
    OBSERVATION_PACKET_TYPE,
    PACKET_FORMAT,
    PACKET_SIZE,
    STREAM_PACKET_SIZE,
    zero_action,
)

logger = logging.getLogger(__name__)

MAX_PLAUSIBLE_JOINT_VALUE = 1.0e5
SYNC_MARKERS: tuple[bytes, ...] = (
    b"stream_start\r\n",
    b"stream_start\n",
)


class HubTransportConfig(Protocol):
    hub_name: str
    program_path: str | None
    autostart_program: bool
    discover_timeout_s: float
    wait_for_first_packet_s: float


class PacketStreamParser:
    def __init__(self, sync_markers: tuple[bytes, ...] = SYNC_MARKERS):
        self.sync_markers = sync_markers
        self.stream_started = False
        self.latest_action_packet = JointPacket()
        self.latest_observation_packet = JointPacket()
        self.action_count = 0
        self.observation_count = 0
        self.resync_count = 0
        self._sync_buffer = bytearray()
        self._packet_buffer = bytearray()

    def feed(self, data: bytes) -> tuple[bool, bool]:
        if not data:
            return (False, False)

        if not self.stream_started:
            self._sync_buffer.extend(data)
            marker_end = self._find_latest_marker_end()
            if marker_end is None:
                if len(self._sync_buffer) > 4096:
                    del self._sync_buffer[:-128]
                return (False, False)

            self.stream_started = True
            trailing_bytes = bytes(self._sync_buffer[marker_end:])
            self._sync_buffer.clear()
            return self._consume_packet_bytes(trailing_bytes)

        return self._consume_packet_bytes(data)

    def latest_action(self) -> dict[str, float]:
        return self.latest_action_packet.to_action_dict()

    def latest_observation(self) -> dict[str, float]:
        return self.latest_observation_packet.to_action_dict()

    def _find_latest_marker_end(self) -> int | None:
        latest_end = None
        for marker in self.sync_markers:
            index = self._sync_buffer.rfind(marker)
            if index != -1:
                marker_end = index + len(marker)
                latest_end = marker_end if latest_end is None else max(latest_end, marker_end)
        return latest_end

    def _frame_is_plausible(self, payload: bytes) -> bool:
        """Check a candidate frame, resynchronizing after a dropped or corrupted byte.

        A frame is rejected when a joint value is non-finite or implausibly large (motor
        angles and targets are at most a few thousand degrees), or when the byte right
        after the frame is available and is not a packet type byte.
        """
        values = struct.unpack(PACKET_FORMAT, payload)
        if not all(math.isfinite(value) and abs(value) <= MAX_PLAUSIBLE_JOINT_VALUE for value in values):
            return False
        if len(self._packet_buffer) > STREAM_PACKET_SIZE:
            return self._packet_buffer[STREAM_PACKET_SIZE] in (ACTION_PACKET_TYPE, OBSERVATION_PACKET_TYPE)
        return True

    def _consume_packet_bytes(self, data: bytes) -> tuple[bool, bool]:
        self._packet_buffer.extend(data)
        action_updated = False
        observation_updated = False

        while self._packet_buffer:
            packet_type = self._packet_buffer[0]
            if packet_type not in (ACTION_PACKET_TYPE, OBSERVATION_PACKET_TYPE):
                del self._packet_buffer[0]
                continue

            if len(self._packet_buffer) < STREAM_PACKET_SIZE:
                break

            payload = bytes(self._packet_buffer[1:STREAM_PACKET_SIZE])
            if not self._frame_is_plausible(payload):
                # Likely a false start: a dropped byte shifted the stream so a payload byte
                # that equals b"A"/b"O" was read as a type byte. Skip one byte and rescan.
                self.resync_count += 1
                del self._packet_buffer[0]
                continue

            del self._packet_buffer[:STREAM_PACKET_SIZE]
            packet = JointPacket.from_bytes(payload)

            if packet_type == ACTION_PACKET_TYPE:
                self.latest_action_packet = packet
                self.action_count += 1
                action_updated = True
            else:
                self.latest_observation_packet = packet
                self.observation_count += 1
                observation_updated = True

        return (action_updated, observation_updated)


class SharedLegoHubTransport:
    def __init__(self, registry_key: tuple[str, str, str], config: HubTransportConfig):
        self._registry_key = registry_key
        self._hub_name = config.hub_name
        self._program_path = self._resolve_program_path(config.program_path)
        self._autostart_program = config.autostart_program
        self._discover_timeout_s = config.discover_timeout_s
        self._wait_for_first_packet_s = config.wait_for_first_packet_s

        self._parser = PacketStreamParser()
        self._latest_action = zero_action()
        self._latest_observation = zero_action()
        self._first_packet_ready = threading.Event()

        self._hub: PybricksHubBLE | None = None
        self._stdout_subscription = None
        self._connection_subscription = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._refcount = 0

        self._data_lock = threading.Lock()
        self._state_lock = threading.Lock()

    @property
    def is_connected(self) -> bool:
        hub = self._hub
        if hub is None:
            return False
        return getattr(hub.connection_state_observable.value, "name", "") == "CONNECTED"

    def retain(self) -> None:
        with self._state_lock:
            self._refcount += 1

    def ensure_connected(self) -> None:
        with self._state_lock:
            if self._hub is not None and self.is_connected:
                return

        self._start_loop_thread()
        try:
            self._run_async(self._connect_and_start())
        except Exception:
            self.release()
            raise

        if self._wait_for_first_packet_s > 0 and not self.wait_for_first_packet(self._wait_for_first_packet_s):
            self.release()
            raise RuntimeError(
                "Timed out waiting for the LEGO hub to start streaming packets. "
                "Keep the hub flat long enough for IMU calibration and confirm the Pybricks program started."
            )

    def wait_for_first_packet(self, timeout_s: float) -> bool:
        return self._first_packet_ready.wait(timeout_s)

    def has_observation(self) -> bool:
        return self._first_packet_ready.is_set()

    def read_latest_action(self) -> dict[str, float]:
        with self._data_lock:
            return dict(self._latest_action)

    def read_latest_observation(self) -> dict[str, float]:
        with self._data_lock:
            return dict(self._latest_observation)

    def write_action(self, action: dict[str, float]) -> dict[str, float]:
        packet = JointPacket.from_action_dict(action)
        self._run_async(self._write_packet(packet))
        return packet.to_action_dict()

    def release(self) -> None:
        should_disconnect = False
        with self._state_lock:
            if self._refcount == 0:
                return
            self._refcount -= 1
            should_disconnect = self._refcount == 0

        if not should_disconnect:
            return

        try:
            self._run_async(self._disconnect())
        finally:
            self._stop_loop_thread()
            with _REGISTRY_LOCK:
                if _TRANSPORTS.get(self._registry_key) is self:
                    _TRANSPORTS.pop(self._registry_key, None)

    async def _connect_and_start(self) -> None:
        device = await find_device(self._hub_name, timeout=self._discover_timeout_s)
        hub = PybricksHubBLE(device)
        await hub.connect()

        self._stdout_subscription = hub.stdout_observable.subscribe(self._handle_stdout_bytes)
        self._connection_subscription = hub.connection_state_observable.subscribe(
            self._handle_connection_state
        )

        if self._autostart_program:
            if self._program_path is None:
                raise RuntimeError("Autostart is enabled but no Pybricks program path was provided.")
            await hub.run(self._program_path, wait=False, print_output=False, line_handler=False)

        self._hub = hub

    async def _disconnect(self) -> None:
        hub = self._hub
        self._hub = None

        if self._stdout_subscription is not None:
            self._stdout_subscription.dispose()
            self._stdout_subscription = None
        if self._connection_subscription is not None:
            self._connection_subscription.dispose()
            self._connection_subscription = None

        if hub is not None:
            # Stop the program first: the hub does not advertise while a user
            # program runs, so leaving it running makes the hub unreachable.
            try:
                await asyncio.wait_for(hub.stop_user_program(), timeout=2.0)
            except Exception as error:  # noqa: BLE001 - best effort before disconnect
                logger.warning("Could not stop the hub program before disconnect: %s", error)
            await hub.disconnect()

        with self._data_lock:
            self._parser = PacketStreamParser()
            self._latest_action = zero_action()
            self._latest_observation = zero_action()
            self._first_packet_ready.clear()

    async def _write_packet(self, packet: JointPacket) -> None:
        hub = self._hub
        if hub is None:
            raise RuntimeError("The LEGO hub transport is not connected.")
        await hub.write(packet.to_bytes())

    def _handle_stdout_bytes(self, data: bytes) -> None:
        with self._data_lock:
            action_updated, observation_updated = self._parser.feed(data)
            if action_updated:
                self._latest_action = self._parser.latest_action()
            if observation_updated:
                self._latest_observation = self._parser.latest_observation()
                self._first_packet_ready.set()

    def _handle_connection_state(self, state) -> None:
        if getattr(state, "name", "") == "DISCONNECTED":
            logger.info("Pybricks hub disconnected: %s", self._hub_name)

    def _start_loop_thread(self) -> None:
        with self._state_lock:
            if self._loop is not None and self._thread is not None and self._thread.is_alive():
                return
            self._loop = asyncio.new_event_loop()
            self._thread = threading.Thread(
                target=self._run_loop,
                name=f"lego-hub-{self._hub_name}",
                daemon=True,
            )
            self._thread.start()

    def _stop_loop_thread(self) -> None:
        loop = self._loop
        thread = self._thread
        self._loop = None
        self._thread = None

        if loop is not None:
            loop.call_soon_threadsafe(loop.stop)
        if thread is not None and thread.is_alive():
            thread.join(timeout=5)

    def _run_loop(self) -> None:
        loop = self._loop
        if loop is None:
            return

        asyncio.set_event_loop(loop)
        try:
            loop.run_forever()
        finally:
            pending = asyncio.all_tasks(loop)
            for task in pending:
                task.cancel()
            if pending:
                loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
            loop.close()

    def _run_async(self, coroutine):
        loop = self._loop
        if loop is None:
            raise RuntimeError("The LEGO hub transport event loop is not running.")
        future = asyncio.run_coroutine_threadsafe(coroutine, loop)
        return future.result()

    @staticmethod
    def _resolve_program_path(program_path: str | None) -> str | None:
        if program_path is None:
            return None
        return str(Path(program_path).expanduser().resolve())


_TRANSPORTS: dict[tuple[str, str, str], SharedLegoHubTransport] = {}
_REGISTRY_LOCK = threading.Lock()


def acquire_lego_hub_transport(config: HubTransportConfig) -> SharedLegoHubTransport:
    registry_key = (
        config.hub_name,
        str(Path(config.program_path).expanduser().resolve()) if config.program_path else "",
        "pybricks_ble",
    )

    with _REGISTRY_LOCK:
        transport = _TRANSPORTS.get(registry_key)
        if transport is None:
            transport = SharedLegoHubTransport(registry_key, config)
            _TRANSPORTS[registry_key] = transport
        transport.retain()

    transport.ensure_connected()
    return transport