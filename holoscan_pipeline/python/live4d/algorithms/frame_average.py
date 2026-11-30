"""Batch-granularity rolling averages, independent of Holoscan and transport."""
from __future__ import annotations

from collections import deque
import time

import numpy as np


class FrameAverageWindow:
    """Rolling detector-frame mean over a recent time window."""

    def __init__(self, window_seconds: float):
        if window_seconds <= 0:
            raise ValueError("frame-average window must be positive")
        self.window_seconds = float(window_seconds)
        self._batches = deque()
        self._sum = None
        self.frame_count = 0
        self._seen_frames = 0
        self._probe_sum = None
        self.probe_sample_count = 0

    def add(self, frames, *, timestamp: float | None = None) -> None:
        count = int(frames.shape[0])
        if count == 0:
            return
        sample_indices = np.flatnonzero(
            (self._seen_frames + np.arange(count)) % 10 == 0
        )
        module = type(frames).__module__.split(".", 1)[0]
        if isinstance(frames, np.ndarray):
            batch_sum = frames.sum(axis=0, dtype=np.float32)
            probe_batch_sum = None
            if len(sample_indices):
                sampled = frames[sample_indices].astype(np.float64)
                sampled = np.nan_to_num(sampled, nan=0.0, posinf=0.0, neginf=0.0)
                sampled = np.where(sampled > 60000, 0.0, sampled)
                probe_batch_sum = sampled.sum(axis=0, dtype=np.float64)
        elif module == "cupy":
            import cupy as cp

            if not isinstance(frames, cp.ndarray):
                raise TypeError("frame-average input must be a NumPy, CuPy, or PyTorch array")
            batch_sum = frames.sum(axis=0, dtype=cp.float32)
            probe_batch_sum = None
            if len(sample_indices):
                indices = cp.asarray(sample_indices, dtype=cp.int64)
                sampled = frames[indices].astype(cp.float64)
                sampled = cp.nan_to_num(sampled, nan=0.0, posinf=0.0, neginf=0.0)
                sampled = cp.where(sampled > 60000, 0.0, sampled)
                probe_batch_sum = sampled.sum(axis=0)
        elif module == "torch":
            import torch

            if not isinstance(frames, torch.Tensor):
                raise TypeError("frame-average input must be a NumPy, CuPy, or PyTorch array")
            batch_sum = frames.sum(dim=0, dtype=torch.float32)
            probe_batch_sum = None
            if len(sample_indices):
                indices = torch.as_tensor(sample_indices, dtype=torch.long, device=frames.device)
                sampled = frames.index_select(0, indices).to(dtype=torch.float64)
                sampled = torch.nan_to_num(sampled, nan=0.0, posinf=0.0, neginf=0.0)
                sampled = torch.where(sampled > 60000, 0.0, sampled)
                probe_batch_sum = sampled.sum(dim=0)
        else:
            raise TypeError("frame-average input must be a NumPy, CuPy, or PyTorch array")

        now = time.perf_counter() if timestamp is None else float(timestamp)
        self._batches.append((now, batch_sum, count, probe_batch_sum, len(sample_indices)))
        self._seen_frames += count
        if self._sum is None:
            self._sum = batch_sum.clone() if hasattr(batch_sum, "clone") else batch_sum.copy()
        elif hasattr(self._sum, "add_"):
            self._sum.add_(batch_sum)
        else:
            self._sum += batch_sum
        self.frame_count += count
        if probe_batch_sum is not None:
            if self._probe_sum is None:
                self._probe_sum = (probe_batch_sum.clone() if hasattr(probe_batch_sum, "clone")
                                   else probe_batch_sum.copy())
            elif hasattr(self._probe_sum, "add_"):
                self._probe_sum.add_(probe_batch_sum)
            else:
                self._probe_sum += probe_batch_sum
            self.probe_sample_count += len(sample_indices)

        cutoff = now - self.window_seconds
        while self._batches and self._batches[0][0] < cutoff:
            _, expired_sum, expired_count, expired_probe_sum, expired_probe_count = (
                self._batches.popleft()
            )
            if hasattr(self._sum, "sub_"):
                self._sum.sub_(expired_sum)
            else:
                self._sum -= expired_sum
            self.frame_count -= expired_count
            if expired_probe_sum is not None:
                if hasattr(self._probe_sum, "sub_"):
                    self._probe_sum.sub_(expired_probe_sum)
                else:
                    self._probe_sum -= expired_probe_sum
                self.probe_sample_count -= expired_probe_count
        if not self._batches:
            self._sum = None
            self._probe_sum = None
            self.probe_sample_count = 0
        elif not self.probe_sample_count:
            self._probe_sum = None

    def average(self):
        if self._sum is None:
            return None
        return self._sum / self.frame_count

    def probe(self):
        """Return the rolling sum of every tenth frame with saturated pixels removed."""
        return self._probe_sum
