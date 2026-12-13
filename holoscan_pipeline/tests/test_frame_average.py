import json

import numpy as np
import pytest

from live4d.algorithms.frame_average import FrameAverageWindow
from live4d.algorithms.probe import estimate_bf_disk
from live4d.config import PipelineConfig
from live4d.frame_average import FrameAverageRuntime


def add(window, value, count, timestamp):
    """A batch of `count` frames of `value`, reduced as the runtime reduces it."""
    frames = np.full((count, 2, 2), value, dtype=np.uint16)
    window.add(frames.sum(axis=0, dtype=np.float64), count, timestamp)


def test_window_averages_batches_and_expires_at_batch_granularity():
    window = FrameAverageWindow(1.0)
    add(window, 4, 2, 0.005)
    add(window, 9, 1, 0.505)

    np.testing.assert_array_equal(window.average(), np.full((2, 2), 17 / 3))
    assert window.frame_count == 3

    add(window, 5, 1, 1.006)
    np.testing.assert_array_equal(window.average(), np.full((2, 2), 7.0))
    assert window.frame_count == 2

    add(window, 7, 1, 1.506)
    np.testing.assert_array_equal(window.average(), np.full((2, 2), 6.0))


def test_window_pools_batches_into_buckets_that_expire_together():
    window = FrameAverageWindow(1.0, buckets=4)                 # 0.25 s buckets
    for value, t in ((1, 0.0), (2, 0.1), (3, 0.2), (8, 0.3)):  # the first three share a bucket
        add(window, value, 1, t)
    np.testing.assert_array_equal(window.average(), np.full((2, 2), 3.5))

    add(window, 10, 1, 1.05)                                    # the first bucket leaves whole
    np.testing.assert_array_equal(window.average(), np.full((2, 2), 9.0))
    assert window.frame_count == 2


def test_window_memory_does_not_grow_with_the_batch_rate():
    window = FrameAverageWindow(0.1, buckets=32)
    values = np.arange(10_000) % 7
    for i, value in enumerate(values):                          # 10 kHz of batches for 1 s
        add(window, value, 1, i * 1e-4)
    assert len(window._buckets) <= 33
    kept = window.frame_count                                   # the window less up to a bucket
    assert 1000 - 0.1 / 32 / 1e-4 - 1 <= kept <= 1001
    np.testing.assert_allclose(window.average(), np.full((2, 2), values[-kept:].mean()))


def test_estimate_bf_disk_returns_diameter_and_row_column_center():
    image = np.zeros((32, 32), dtype=np.float64)
    image[12:20, 10:18] = 100

    diameter, center, bad = estimate_bf_disk(image)

    assert diameter == pytest.approx(2 * np.sqrt(64 / np.pi))
    assert center == pytest.approx((15.5, 13.5))
    assert not bad.any()


def disk_fraction(n, center, radius, oversample=8):
    """Each pixel's covered fraction of a disk, by oversampling (independent of the estimate)."""
    sub = (np.arange(n * oversample) + 0.5) / oversample - 0.5
    rows, cols = np.meshgrid(sub, sub, indexing="ij")
    inside = np.hypot(rows - center[0], cols - center[1]) <= radius
    return inside.reshape(n, oversample, n, oversample).mean(axis=(1, 3))


@pytest.mark.parametrize("n", [96, 192])
def test_estimate_bf_disk_leaves_out_hot_and_flagged_pixels(n):
    """The Gd2O3 recordings' hot pixels made the threshold-at-mid-range estimate a 1 px disk."""
    scale = n / 96
    center, radius = (47.3 * scale, 52.7 * scale), 29.9 * scale
    image = 0.05 + 3.0 * disk_fraction(n, center, radius)
    hot = [(round(61 * scale), round(90 * scale)), (round(75 * scale), round(88 * scale))]
    for pixel in hot:
        image[pixel] = 40.0                                     # bright but not saturated
    image[5, 5] = 65535.0                                       # flagged

    diameter, found, bad = estimate_bf_disk(image, top=65535)

    assert diameter / 2 == pytest.approx(radius, abs=0.1)
    assert found == pytest.approx(center, abs=0.1)
    assert sorted(map(tuple, np.argwhere(bad).tolist())) == sorted([(5, 5), *hot])


def test_estimate_bf_disk_rejects_an_empty_threshold_mask():
    with pytest.raises(ValueError, match="bright-field disk"):
        estimate_bf_disk(np.zeros((8, 8), dtype=np.float32))


def test_runtime_measures_the_series_and_hides_bad_pixels_in_the_live_view(tmp_path):
    class Publisher:
        def publish(self, image, **metadata):
            self.image, self.metadata = image, metadata

    center, radius = (40.2, 50.6), 25.4
    # Integer frames whose mean is the reference image to within 1/64 (no shot-noise bias).
    target = 0.05 + 4.0 * disk_fraction(96, center, radius)
    frames = np.diff(np.floor(target * np.arange(65)[:, None, None]), axis=0).astype(np.uint16)
    frames[:, 61, 90] = 60                                     # hot
    frames[:, 5, 5] = 65535                                    # flagged

    runtime = FrameAverageRuntime(PipelineConfig(frame_average=dict(
        enabled=True, window_s=10.0, viewer_port=0, out_dir=str(tmp_path))))
    runtime.publisher = Publisher()
    runtime.start_series((96, 96))
    runtime.feed(frames[:40])
    runtime.feed(frames[40:])
    runtime.finish_series()

    np.testing.assert_allclose(np.load(tmp_path / "frame_average_scan001.npy"),
                               frames.mean(axis=0), rtol=1e-6)
    result = json.loads((tmp_path / "bf_disk_scan001.json").read_text())
    assert result["frame_count"] == 64
    assert (result["bf_center_row_px"], result["bf_center_col_px"]) == pytest.approx(center, abs=0.1)
    assert result["bf_radius_px"] == pytest.approx(radius, abs=0.1)
    assert result["bad_pixels"] == [[5, 5], [61, 90]]

    shown = runtime.publisher.image[0]
    meta = runtime.publisher.metadata
    assert meta["channels"] == ["frame_average"] and meta["final"] is True
    assert meta["meta"]["frame_count"] == 64 and meta["meta"]["bad_pixels"] == 2
    assert meta["meta"]["bf_radius_px"] == pytest.approx(radius, abs=0.1)
    assert shown[61, 90] == shown[5, 5] == np.float32(np.median(frames.mean(axis=0)))
