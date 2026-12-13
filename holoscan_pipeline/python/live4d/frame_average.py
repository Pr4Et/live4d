"""Lifecycle, viewer and file output for the independent detector frame-average branch."""
from pathlib import Path
import json
import time

import numpy as np

from .algorithms.frame_average import FrameAverageWindow
from .algorithms.probe import estimate_bf_disk


class FrameAverageRuntime:
    def __init__(self, config):
        self.config = config
        self.settings = config.frame_average
        self.publisher = self.viewer = None
        self.active = False
        self.rounds = 0
        self.last_publish = 0.0

    def open(self):
        try:
            from .parallax.streaming.live_stream import Fanout, LivePublisher
            if self.settings["live_endpoint"]:
                self.publisher = LivePublisher(self.settings["live_endpoint"])
            if self.settings["viewer_port"]:
                from .parallax.streaming.web.server import FrameStore, StorePublisher, serve
                store = FrameStore()
                self.publisher = Fanout(self.publisher, StorePublisher(store))
                self.viewer = serve(store, self.settings["viewer_host"],
                                    self.settings["viewer_port"],
                                    endpoint="live4d detector frame average")
                print(f"[frame-average] viewer on http://{self.settings['viewer_host']}:"
                      f"{self.viewer.server_address[1]}/", flush=True)
        except BaseException:
            self.close()
            raise

    def start_series(self, shape):
        if self.active:
            raise ValueError("Frame-average START arrived before END")
        self.shape = tuple(shape)
        self.window = FrameAverageWindow(self.settings["window_s"])
        self.total = None
        self.probe_total = None
        self.count = self.sample_count = self.seen = 0
        self.rounds += 1
        self.active = True
        self.last_publish = 0.0

    def feed(self, frames):
        import cupy as cp

        if not self.active:
            raise ValueError("Frame-average frames without START")
        if tuple(frames.shape[1:]) != self.shape:
            raise ValueError("Frame-average image geometry does not match START")
        count = int(frames.shape[0])
        if not count:
            return

        now = time.perf_counter()
        self.window.add(frames, timestamp=now)
        batch_sum = frames.sum(axis=0, dtype=cp.float64)
        if self.total is None:
            self.total = batch_sum.copy()
        else:
            self.total += batch_sum
        indices = np.arange(count, dtype=np.int64) + self.seen
        chosen = np.flatnonzero(indices % 10 == 0)
        probe_sum = None
        if chosen.size:
            sample = frames[chosen]
            sample = cp.where(sample > 60000, 0, sample)
            probe_sum = sample.sum(axis=0, dtype=cp.float64)
            if self.probe_total is None:
                self.probe_total = probe_sum.copy()
            else:
                self.probe_total += probe_sum
            self.sample_count += int(chosen.size)

        self.count += count
        self.seen += count
        if now - self.last_publish >= self.settings["live_every"]:
            self.publish_view()
            self.last_publish = now

    @staticmethod
    def _host(array):
        return array.get() if hasattr(array, "get") else np.asarray(array)

    def publish_view(self, *, final=False):
        if self.publisher is None:
            return
        average = self.window.average()
        if average is None:
            return
        image = np.asarray(self._host(average), dtype=np.float32)[None, ...]
        meta = {"frame_count": self.window.frame_count,
                "frame_average_window_s": self.window.window_seconds}
        probe = self.window.probe()
        if probe is not None:
            try:
                diameter, center, _ = estimate_bf_disk(self._host(probe))
                meta.update(bf_diameter_px=diameter, bf_radius_px=diameter / 2,
                            bf_center_px=list(center))
            except ValueError as exc:
                meta["bf_disk_error"] = str(exc)
        self.publisher.publish(image, final=final, channels=["frame_average"], meta=meta)

    def finish_series(self, *, interrupted=False):
        if not self.active:
            return
        self.active = False
        if not self.count:
            return

        out = Path(self.settings["out_dir"])
        out.mkdir(parents=True, exist_ok=True)
        image = np.asarray(self._host(self.total / self.count), dtype=np.float32)
        np.save(out / "frame_average.npy", image)
        np.save(out / f"frame_average_scan{self.rounds:03d}.npy", image)
        result = {"frame_count": self.count, "detector_shape": list(self.shape),
                  "probe_sample_count": self.sample_count,
                  "measurement_method": "half-level area diameter and centroid; hot pixels "
                                        "left out",
                  "saturation_threshold": 60000, "sample_stride": 10,
                  "interrupted": bool(interrupted)}
        if self.probe_total is not None:
            try:
                diameter, (row, col), _ = estimate_bf_disk(
                    self._host(self.probe_total / self.sample_count))
                result.update(bf_diameter_px=diameter, bf_radius_px=diameter / 2,
                              bf_center_row_px=row, bf_center_col_px=col)
                print(f"[frame-average] measured BF diameter={diameter:.2f} px "
                      f"center(row,col)=({row:.2f},{col:.2f})", flush=True)
            except ValueError as exc:
                result["bf_disk_error"] = str(exc)
        (out / "bf_disk.json").write_text(json.dumps(result, indent=2) + "\n")
        (out / f"bf_disk_scan{self.rounds:03d}.json").write_text(
            json.dumps(result, indent=2) + "\n")
        print(f"[frame-average] saved average and BF calibration to {out}", flush=True)
        self.publish_view(final=True)

    def close(self):
        try:
            if self.active:
                import cupy as cp

                with cp.cuda.Device(self.config.device):
                    cp.cuda.runtime.deviceSynchronize()
                    self.finish_series(interrupted=True)
        finally:
            try:
                if self.viewer is not None:
                    viewer, self.viewer = self.viewer, None
                    try:
                        viewer.shutdown()
                    finally:
                        viewer.server_close()
            finally:
                if self.publisher is not None:
                    publisher, self.publisher = self.publisher, None
                    publisher.close()
