"""Headless test of the chat TUI in demo mode (no hardware)."""
import asyncio
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
textual = pytest.importorskip("textual")

from robot_tui import RobotApp  # noqa: E402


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
