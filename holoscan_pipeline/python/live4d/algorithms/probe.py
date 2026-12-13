"""Numerical helpers for estimating a bright-field disk from detector images."""
from __future__ import annotations

import math

import numpy as np


def estimate_bf_disk(
    probe: np.ndarray, *, top: float = np.inf
) -> tuple[float, tuple[float, float], np.ndarray]:
    """Diameter and (row, column) centre of the bright-field disk on a mean detector image, and
    the mask of the pixels left out.

    The disk is the pixels above halfway between the background and the disk's level, and its
    diameter is the diameter of a circle of that area. Both levels are medians, and pixels at the
    frames' dtype maximum `top` (flagged by the detector) or above 5× the disk's level (hot) are
    left out, so that a few bright pixels cannot stand in for the disk."""
    image = np.asarray(probe, dtype=np.float64)
    if image.ndim != 2:
        raise ValueError(f"Expected a 2D probe image, got shape {image.shape}")
    usable = np.isfinite(image) & (image < top - 0.5)
    if not usable.any():
        raise ValueError("Could not determine the bright-field disk.")
    low, high = np.percentile(image[usable], (1, 99))
    bright = usable & (image > 0.5 * (low + high))
    dark = usable & ~bright
    if high <= low or not bright.any() or not dark.any():
        raise ValueError("Could not determine the bright-field disk.")
    level, background = float(np.median(image[bright])), float(np.median(image[dark]))
    bad = ~usable | (image > 5 * level)
    disk = ~bad & (image > 0.5 * (background + level))
    area = int(disk.sum())
    if not area or level <= background:
        raise ValueError("Could not determine the bright-field disk.")
    rows, cols = np.nonzero(disk)
    return 2.0 * math.sqrt(area / math.pi), (float(rows.mean()), float(cols.mean())), bad
