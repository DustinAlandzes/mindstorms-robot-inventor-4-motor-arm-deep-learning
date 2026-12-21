import numpy as np

from server.camera import find_block

YELLOW = (0, 255, 255)  # BGR


def frame_with_tile(x: int, y: int, half: tuple[int, int] = (30, 14)) -> np.ndarray:
    """A grey frame with the block's top: two yellow halves split by a grey stripe."""
    frame = np.full((720, 1280, 3), 90, np.uint8)
    w, h = half
    frame[y - h - 2:y - 2, x - w // 2:x + w // 2] = YELLOW
    frame[y + 2:y + h + 2, x - w // 2:x + w // 2] = YELLOW
    return frame


def test_finds_the_center_of_the_split_tile():
    found = find_block(frame_with_tile(500, 300))
    assert found is not None
    assert abs(found[0] - 500) < 2 and abs(found[1] - 300) < 2


def test_ignores_small_specks_and_missing_frames():
    assert find_block(frame_with_tile(500, 300, half=(6, 4))) is None
    assert find_block(np.full((720, 1280, 3), 90, np.uint8)) is None
    assert find_block(None) is None
