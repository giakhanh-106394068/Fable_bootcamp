"""Receding-horizon chunk execution: query a chunk, execute up to ``execution_horizon`` actions,
re-query. Each action carries the time it is scheduled for (observation time + i * dt), so a
consumer can reject stale ones. The queue is dropped on reset or after a safety rejection."""
from __future__ import annotations

import time
from collections import deque
from typing import Callable

import numpy as np

from fable_robot.types import Observation


class ActionQueue:
    def __init__(self, policy, action_dim: int, chunk_size: int, execution_horizon: int, dt: float):
        if not 1 <= execution_horizon <= chunk_size:
            raise ValueError("require 1 <= execution_horizon <= chunk_size")
        self.policy, self.action_dim, self.dt = policy, action_dim, dt
        self.chunk_size, self.horizon = chunk_size, execution_horizon
        self.queue: deque[tuple[float, np.ndarray]] = deque()
        self.latencies_s: list[float] = []

    def reset(self) -> None:
        self.queue.clear()
        self.policy.reset()

    def drop(self) -> None:
        self.queue.clear()

    def next_action(self, observe: Callable[[], Observation]) -> tuple[np.ndarray, float]:
        """(action, scheduled_time). Queries the policy when the queue is empty."""
        if not self.queue:
            obs = observe()
            t0 = time.perf_counter()
            chunk = np.asarray(self.policy.predict_action_chunk(obs), dtype=np.float32)
            self.latencies_s.append(time.perf_counter() - t0)
            if chunk.ndim != 2 or chunk.shape[1] != self.action_dim or not 1 <= len(chunk) <= self.chunk_size:
                raise ValueError(f"policy returned chunk {chunk.shape}; "
                                 f"expected (1..{self.chunk_size}, {self.action_dim})")
            self.queue.extend((obs.timestamp + i * self.dt, a) for i, a in enumerate(chunk[: self.horizon]))
        t, a = self.queue.popleft()
        return a, t
