"""Numerical helpers for estimating a bright-field disk from detector images."""
from __future__ import annotations

import numpy as np


def estimate_bf_disk(
    probe: np.ndarray, *, clip_saturated: bool = True
) -> tuple[float, tuple[float, float]]:
    """Return threshold-area diameter and intensity-weighted center as (row, column) px."""
    image = np.asarray(probe, dtype=np.float64)
    if image.ndim != 2:
        raise ValueError(f"Expected a 2D probe image, got shape {image.shape}")
    image = np.nan_to_num(image, nan=0.0, posinf=0.0, neginf=0.0)
    if clip_saturated:
        image = np.where(image > 60000, 0.0, image)

    midpoint = 0.5 * (float(image.max()) + float(image.min()))
    mask = image > midpoint
    area = int(mask.sum())
    if area == 0:
        raise ValueError("Could not determine the bright-field disk.")
    diameter = 2.0 * np.sqrt(area / np.pi)

    weighted = image * mask
    total = float(weighted.sum())
    if total <= 0:
        raise ValueError("Could not determine the bright-field disk center.")
    row_axis = np.arange(image.shape[0], dtype=np.float64) - (image.shape[0] - 1) / 2.0
    col_axis = np.arange(image.shape[1], dtype=np.float64) - (image.shape[1] - 1) / 2.0
    row_grid, col_grid = np.meshgrid(row_axis, col_axis, indexing="ij")
    center_row = float((row_grid * weighted).sum() / total + (image.shape[0] - 1) / 2.0)
    center_col = float((col_grid * weighted).sum() / total + (image.shape[1] - 1) / 2.0)
    return float(diameter), (center_row, center_col)
