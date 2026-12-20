"""Overlap policy inference with execution so the arm doesn't pause between action chunks.

Synchronous chunking runs a chunk (50 actions = 2.5 s at 20 fps), then stops while the
model predicts the next one (about 1.9 s for SmolVLA on an M1). Here the next chunk is
predicted in a background thread from the latest observation while the current chunk
is still playing:

- a prediction starts when the current chunk has `lead` steps left, where `lead` is the
  measured inference time in steps plus a margin;
- a chunk predicted from the observation at step k gives the action for step k + i at
  index i, so the steps that passed during inference are skipped;
- the switch to the new chunk is cross-faded over `blend` steps.

Usage (one call per control step):

    chunker = AsyncChunker(predict, fps=20)
    action = chunker.step(make_obs)   # make_obs() -> observation dict for the policy
"""
from __future__ import annotations

import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from collections.abc import Callable

import numpy as np


class AsyncChunker:
    def __init__(self, predict: Callable[[dict], np.ndarray], fps: int, margin_steps: int = 4, blend: int = 5):
        """`predict(obs)` returns an action chunk, shape (T, action_dim), in robot units."""
        self.predict = predict
        self.period = 1.0 / fps
        self.margin = margin_steps
        self.blend = blend
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="policy")
        self.lock = threading.Lock()
        self.reset()

    def reset(self) -> None:
        self.k = 0  # control step index
        self.chunk: np.ndarray | None = None
        self.chunk_start = 0  # step index of chunk[0]
        self.prev: tuple[np.ndarray, int] | None = None  # previous chunk, for blending
        self.switch_step = 0
        self.pending: Future | None = None
        self.pending_step = 0
        self.latency_steps = 0.0
        self.stats = {"chunks": 0, "held_steps": 0, "inference_s": []}

    def _run(self, obs: dict) -> tuple[np.ndarray, float]:
        t = time.monotonic()
        chunk = np.asarray(self.predict(obs), dtype=np.float32)
        return chunk, time.monotonic() - t

    def _lead(self) -> int:
        return int(np.ceil(self.latency_steps)) + self.margin

    def step(self, make_obs: Callable[[], dict]) -> np.ndarray:
        k = self.k
        if self.chunk is None:  # first chunk: nothing to overlap with yet
            chunk, dt = self._run(make_obs())
            self._accept(chunk, k, dt)
        else:
            if self.pending is not None and self.pending.done():
                chunk, dt = self.pending.result()
                self.pending = None
                self._accept(chunk, self.pending_step, dt)
            remaining = self.chunk_start + len(self.chunk) - k
            if self.pending is None and remaining <= self._lead():
                self.pending_step = k
                self.pending = self.pool.submit(self._run, make_obs())
        action = self._action_at(k)
        self.k += 1
        return action

    def _accept(self, chunk: np.ndarray, obs_step: int, dt: float) -> None:
        if self.chunk is not None:
            self.prev = (self.chunk, self.chunk_start)
            self.switch_step = self.k
        self.chunk, self.chunk_start = chunk, obs_step
        steps = dt / self.period
        self.latency_steps = steps if self.stats["chunks"] == 0 else 0.7 * self.latency_steps + 0.3 * steps
        self.stats["chunks"] += 1
        self.stats["inference_s"].append(round(dt, 2))

    def _action_at(self, k: int) -> np.ndarray:
        i = k - self.chunk_start
        if i >= len(self.chunk):
            self.stats["held_steps"] += 1  # inference was slower than the chunk: hold the last action
            i = len(self.chunk) - 1
        action = self.chunk[i]
        if self.prev is not None and k < self.switch_step + self.blend:
            old, old_start = self.prev
            j = min(k - old_start, len(old) - 1)
            w = (k - self.switch_step + 1) / (self.blend + 1)
            action = (1 - w) * old[j] + w * action
        return action

    def close(self) -> None:
        if self.pending is not None:
            self.pending.cancel()
        self.pool.shutdown(wait=False, cancel_futures=True)
