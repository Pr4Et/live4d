import numpy as np
import pytest

from live4d.algorithms.frame_average import FrameAverageWindow
from live4d.algorithms.probe import estimate_bf_disk
from live4d.config import PipelineConfig
from live4d.frame_average import FrameAverageRuntime


def test_window_averages_batches_and_expires_at_batch_granularity():
    window = FrameAverageWindow(1.0)
    window.add(np.full((2, 2, 2), 4, dtype=np.uint16), timestamp=0.005)
    window.add(np.full((1, 2, 2), 9, dtype=np.uint16), timestamp=0.505)

    np.testing.assert_array_equal(window.average(), np.full((2, 2), 17 / 3, dtype=np.float32))
    np.testing.assert_array_equal(window.probe(), np.full((2, 2), 4.0))
    assert window.frame_count == 3

    window.add(np.full((1, 2, 2), 5, dtype=np.uint16), timestamp=1.006)
    np.testing.assert_array_equal(window.average(), np.full((2, 2), 7.0))
    assert window.frame_count == 2
    assert window.probe() is None

    window.add(np.full((1, 2, 2), 7, dtype=np.uint16), timestamp=1.506)
    np.testing.assert_array_equal(window.average(), np.full((2, 2), 6.0))


def test_estimate_bf_disk_returns_diameter_and_row_column_center():
    image = np.zeros((32, 32), dtype=np.float64)
    image[12:20, 10:18] = 100

    diameter, center = estimate_bf_disk(image)

    assert diameter == pytest.approx(2 * np.sqrt(64 / np.pi))
    assert center == pytest.approx((15.5, 13.5))


def test_estimate_bf_disk_rejects_an_empty_threshold_mask():
    with pytest.raises(ValueError, match="bright-field disk"):
        estimate_bf_disk(np.zeros((8, 8), dtype=np.float32))


def test_runtime_publishes_rolling_detector_image_and_probe_metadata():
    class Publisher:
        def publish(self, image, **metadata):
            self.image = image
            self.metadata = metadata

    runtime = FrameAverageRuntime(PipelineConfig())
    runtime.publisher = Publisher()
    runtime.start_series((32, 32))
    probe = np.zeros((32, 32), dtype=np.float64)
    probe[12:20, 10:18] = 100
    runtime.window.add(np.stack((probe, probe)), timestamp=10.0)

    runtime.publish_view(final=True)

    np.testing.assert_array_equal(runtime.publisher.image, probe[None].astype(np.float32))
    assert runtime.publisher.metadata["channels"] == ["frame_average"]
    assert runtime.publisher.metadata["final"] is True
    assert runtime.publisher.metadata["meta"]["frame_count"] == 2
    assert "bf_diameter_px" in runtime.publisher.metadata["meta"]
