"""Make a side-by-side video: the chat TUI on the left, the webcam on the right.

    # 1. drive the real robot through the TUI and record both sides
    .venv/bin/python scripts/demo_video.py capture outputs/sessions/demo1 \
        "put it on the left" "now the right one" "back to the middle please"
    # 2. stitch them into one mp4
    .venv/bin/python scripts/demo_video.py compose outputs/sessions/demo1

Capture saves TUI screenshots (SVG, timestamped) in DIR/tui/ and the webcam to
DIR/webcam.mp4 with per-frame wall-clock times. Compose renders the SVGs with
macOS qlmanage and lines both streams up by time.
"""
from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

TUI_SIZE = (100, 30)  # terminal columns, rows
SNAP_PERIOD = 0.2


def capture(out: Path, commands: list[str], policy: str) -> None:
    from robot_session import RobotSession
    from robot_tui import RobotApp

    tui_dir = out / "tui"
    tui_dir.mkdir(parents=True, exist_ok=True)
    session = RobotSession(policy, video_dir=str(out), on_log=lambda m: print(f"  {m}", flush=True))
    session.connect()

    async def drive() -> None:
        app = RobotApp(False, session)
        async with app.run_test(size=TUI_SIZE) as pilot:
            stop = False

            async def snapper() -> None:
                while not stop:
                    (tui_dir / f"{time.time():.3f}.svg").write_text(app.export_screenshot())
                    await asyncio.sleep(SNAP_PERIOD)

            task = asyncio.create_task(snapper())
            await pilot.pause(2.0)
            await pilot.click("#prompt")
            for command in commands:
                for ch in command:  # type it out so the video shows typing
                    await pilot.press(ch)
                    await asyncio.sleep(0.05)
                await pilot.pause(0.4)
                await pilot.press("enter")
                for _ in range(20):  # wait for the move to start
                    await pilot.pause(0.1)
                    if app.busy:
                        break
                for _ in range(900):  # and finish (max 90 s)
                    await pilot.pause(0.1)
                    if not app.busy:
                        break
                print(f"{command!r} -> block {app._state.block}", flush=True)
                await pilot.pause(2.0)
            stop = True
            await task

    try:
        asyncio.run(drive())
    finally:
        session.close()


def render_svgs(tui_dir: Path) -> list[tuple[float, Path]]:
    svgs = sorted(tui_dir.glob("*.svg"))
    pending = [p for p in svgs if not (tui_dir / (p.name + ".png")).exists()]
    for i in range(0, len(pending), 40):  # qlmanage renders SVG -> PNG thumbnails
        subprocess.run(["qlmanage", "-t", "-s", "1600", "-o", str(tui_dir), *map(str, pending[i:i + 40])],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
    return [(float(p.stem), tui_dir / (p.name + ".png")) for p in svgs if (tui_dir / (p.name + ".png")).exists()]


def crop_box(image):
    import numpy as np

    mask = (image < 245).any(axis=2)  # qlmanage pads with white
    ys, xs = np.nonzero(mask)
    return ys.min(), ys.max() + 1, xs.min(), xs.max() + 1


def time_map(out: Path, start: float, end: float, gap_s: float = 3.0):
    """Source times for the output: moves play in real time, idle/typing gaps are squeezed to gap_s."""
    events = [json.loads(line) for line in (out / "events.jsonl").read_text().splitlines()]
    starts = [e["t"] for e in events if e["log"].startswith("block is on")]
    dones = [e["t"] for e in events if e["log"].startswith("done") or e["log"].startswith("that didn't")]
    real = [(max(start, a - 0.5), min(end, b + 1.5)) for a, b in zip(starts, dones)]
    segments, cursor = [], start
    for a, b in real:
        if a > cursor:
            segments.append((cursor, a, min(gap_s, a - cursor)))  # squeezed
        segments.append((a, b, b - a))  # real time
        cursor = b
    if end > cursor:
        segments.append((cursor, end, min(gap_s, end - cursor)))
    return segments


def compose(out: Path, height: int = 720, fps: int = 30) -> Path:
    import bisect

    import cv2
    import numpy as np

    tui = render_svgs(out / "tui")
    times = json.loads((out / "webcam.mp4.times.json").read_text())
    cap = cv2.VideoCapture(str(out / "webcam.mp4"))
    first = cv2.imread(str(tui[0][1]))
    y0, y1, x0, x1 = crop_box(first)
    tui_w = int((x1 - x0) * height / (y1 - y0)) // 2 * 2
    cam_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) * height / cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) // 2 * 2
    gap = 16
    size = (tui_w + gap + cam_w, height)
    path = out / "side_by_side.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"avc1"), fps, size)
    bg = (28, 21, 21)  # BGR of the TUI background

    tui_times = [t for t, _ in tui]
    start, end = tui_times[0], min(tui_times[-1], times[-1])
    cam_index, cam_frame = -1, None
    tui_cache: dict[int, np.ndarray] = {}
    source_times = []
    for a, b, duration in time_map(out, start, end):
        n = max(1, int(round(duration * fps)))
        source_times += [a + (b - a) * i / n for i in range(n)]
    for t in source_times:
        while cam_index + 1 < len(times) and times[cam_index + 1] <= t:
            ok, frame = cap.read()
            if not ok:
                break
            cam_index += 1
            cam_frame = frame
        k = max(0, bisect.bisect_right(tui_times, t) - 1)
        if k not in tui_cache:
            tui_cache.clear()
            img = cv2.imread(str(tui[k][1]))[y0:y1, x0:x1]
            tui_cache[k] = cv2.resize(img, (tui_w, height), interpolation=cv2.INTER_AREA)
        canvas = np.full((height, size[0], 3), bg, dtype=np.uint8)
        canvas[:, :tui_w] = tui_cache[k]
        if cam_frame is not None:
            canvas[:, tui_w + gap:] = cv2.resize(cam_frame, (cam_w, height), interpolation=cv2.INTER_AREA)
        writer.write(canvas)
    writer.release()
    cap.release()
    print(f"wrote {path} ({len(source_times) / fps:.0f}s from {end - start:.0f}s of capture, {size[0]}x{size[1]})")
    return path


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("capture")
    c.add_argument("out")
    c.add_argument("commands", nargs="+")
    c.add_argument("--policy", default="outputs/smolvla_hf/checkpoints/v2_006000")
    m = sub.add_parser("compose")
    m.add_argument("out")
    args = parser.parse_args()
    if args.cmd == "capture":
        capture(Path(args.out), args.commands, args.policy)
    else:
        compose(Path(args.out))


if __name__ == "__main__":
    main()
