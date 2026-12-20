import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from async_chunks import AsyncChunker  # noqa: E402


def test_actions_stay_on_time_and_never_stall():
    fps = 100
    clock = {"k": 0}

    def predict(obs):
        time.sleep(0.15)  # 15 control steps of inference latency
        start = obs["step"]
        return np.arange(start, start + 50, dtype=np.float32)[:, None]  # action = absolute step it is for

    chunker = AsyncChunker(predict, fps=fps, blend=1)
    actions = []
    next_t = time.monotonic()
    for _ in range(400):
        actions.append(float(chunker.step(lambda: {"step": clock["k"]})[0]))
        clock["k"] += 1
        next_t += 1.0 / fps
        time.sleep(max(0.0, next_t - time.monotonic()))
    chunker.close()
    errors = np.abs(np.array(actions) - np.arange(400))
    assert chunker.stats["held_steps"] == 0  # next chunk always arrived in time
    assert chunker.stats["chunks"] >= 8
    assert errors[50:].max() <= 1.0  # each action is the one meant for that step
