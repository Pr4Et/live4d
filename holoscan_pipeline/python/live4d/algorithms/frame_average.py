"""Rolling detector-frame mean over a recent time window, independent of Holoscan and transport."""
from __future__ import annotations

from collections import deque


class FrameAverageWindow:
    """Mean detector frame over about the last `window_seconds`.

    The caller reduces each batch once and adds its per-pixel float64 sum (NumPy or CuPy); the
    window keeps that array and may add later batches to it in place. Batches pool into time
    buckets `window_seconds / buckets` long, so the memory held does not grow with the frame rate
    or the window, and the window's edge moves one bucket at a time. Integer counts add and
    expire exactly in float64."""

    def __init__(self, window_seconds: float, buckets: int = 32):
        if window_seconds <= 0:
            raise ValueError("frame-average window must be positive")
        if buckets < 1:
            raise ValueError("frame-average window needs at least one bucket")
        self.window_seconds = float(window_seconds)
        self.bucket_seconds = self.window_seconds / buckets
        self._buckets = deque()                 # [start time, sum, frames]
        self._sum = None
        self.frame_count = 0

    def add(self, batch_sum, count: int, timestamp: float) -> None:
        if count <= 0:
            return
        if self._sum is None:
            self._sum = batch_sum.copy()
        else:
            self._sum += batch_sum
        self.frame_count += count
        if self._buckets and timestamp - self._buckets[-1][0] < self.bucket_seconds:
            bucket = self._buckets[-1]
            bucket[1] += batch_sum
            bucket[2] += count
        else:
            self._buckets.append([timestamp, batch_sum, count])
        cutoff = timestamp - self.window_seconds
        while self._buckets[0][0] < cutoff:     # never the newest bucket
            _, expired, expired_count = self._buckets.popleft()
            self._sum -= expired
            self.frame_count -= expired_count

    def average(self):
        """The mean frame over the window, or None before the first batch."""
        return None if self._sum is None else self._sum / self.frame_count
