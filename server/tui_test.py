"""Headless test of the chat TUI in demo mode (no hardware)."""
import asyncio

import pytest

textual = pytest.importorskip("textual")

from server.tui import RobotApp


def test_demo_moves_block_to_left():
    async def run():
        app = RobotApp(True)
        async with app.run_test(size=(110, 24)) as pilot:
            await pilot.pause(1.5)
            await pilot.click("#prompt")
            await pilot.press(*"put it on the left please", "enter")
            for _ in range(60):
                await pilot.pause(0.25)
                if app.ready and not app.busy and app._state.block == "left":
                    break
            return app._state.block, [line.text for line in app.chat.lines]

    block, chat = asyncio.run(run())
    assert block == "left"
    assert any("done" in line for line in chat)


class RecordingSession:
    """Stands in for policy.Session and records what the chat app asks it to do."""

    def __init__(self):
        from server.policy import ArmState

        self.state, self.calls, self.stop_requested = ArmState(phase="idle"), [], False
        self.on_state = self.on_log = None

    def move_to(self, goal=None, seconds=30.0, task=None):
        self.calls.append((goal, task))
        return {"ok": True}

    def close(self):
        pass


def test_typed_text_goes_to_the_model_unchanged():
    session = RecordingSession()

    async def run():
        app = RobotApp(False, session)
        async with app.run_test(size=(110, 24)) as pilot:
            await pilot.click("#prompt")
            await pilot.press(*"Where is it? Put it LEFT", "enter")
            for _ in range(20):
                await pilot.pause(0.05)
                if session.calls:
                    break

    asyncio.run(run())
    assert session.calls == [(None, "Where is it? Put it LEFT")]  # no keyword commands, no lowercasing
