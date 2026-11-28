"""The live aberration fit (`live4d.parallax.autotune`) on simulated scans whose geometry is
known: measure reports it, follow applies it (directly, and through the viewer's queued path),
an invalid fit is never applied, it steps only inside its owners' calls within its budget and
share (beside OBF), and the viewer's switches move it between off, measure and follow.

The simulations are quadratic (C10, C12/φ12) with a column-flipped detector; the YAML starts
detuned (C10 −800 Å for −1000 Å, rotation −12° for −15°, no C12 for 120 Å at 25°)."""

from __future__ import annotations

import math
import threading
import time

import numpy as np
import pytest

from live4d.algorithms.parallax.engine import ParallaxAccumulator, preprocess_geometry
from live4d.parallax.autotune import AutotuneTracker
from live4d.parallax.ingest.sink import ACC_LOCK, OBF_STEP_S, BatchSink
from live4d.parallax.tools.simulate_4dstem import SimParams, Simulation

C10, C12, PHI12, ROT = -1000.0, 120.0, 25.0, -15.0
SCAN = (48, 48)


def _sim(det=96, **kw):
    p = SimParams(**{**dict(scan=SCAN, detector=(det, det), semiangle=10,
                            angular_sampling=10 / (0.3 * det), scan_step=2.0,
                            aberrations={"C10": C10, "C12": C12, "phi12": math.radians(PHI12)},
                            rotation_deg=ROT, detector_layout="rows,-cols", dose=20000,
                            n_particles=8, seed=11), **kw})
    s = Simulation(p, device="cpu")
    return p, s.grid, np.concatenate([f for _, f in s.batches(512)])


@pytest.fixture(scope="module")
def sim96():
    return _sim(96)


def _geometry(p, g, c10=-800.0, rotation=-12.0):
    return preprocess_geometry(
        p.detector, p.scan, (g.scan_step, g.scan_step), p.energy, p.semiangle,
        angular_sampling=(p.angular_sampling, p.angular_sampling),
        aberration_coefs={"C10": c10}, rotation_angle=math.radians(rotation), flip_cols=True)


def _until(fn, cond, timeout=60.0):
    deadline = time.monotonic() + timeout
    while not cond() and time.monotonic() < deadline:
        fn()
    return cond()


def _close(result):
    """The fit against the simulation (C12 as the sliders' components), within 3σ of its
    bootstrap errors (and a floor for the noiseless parts of the model)."""
    a, b = C12 * math.cos(2 * math.radians(PHI12)), C12 * math.sin(2 * math.radians(PHI12))
    sig = result["sigma"]
    assert abs(result["c10"] - C10) < max(3 * sig["c10"], 5.0)
    assert abs(result["rotation"] - ROT) < max(3 * sig["rotation"], 0.1)
    assert abs(result["c12a"] - a) < max(3 * sig["c12a"], 2.0)
    assert abs(result["c12b"] - b) < max(3 * sig["c12b"], 2.0)
    assert sig["c10"] < 15 and sig["rotation"] < 0.5 and sig["c12a"] < 10


@pytest.mark.parametrize("det", [96, 192])
def test_measure_reports_the_simulated_geometry(det, sim96):
    """From a detuned geometry, measure mode reports the simulation's C10, rotation and C12/φ12
    within tolerance and its bootstrap errors; a step does a unit at least and stops once past
    its budget; no thread is started; the snapshot carries the fit."""
    p, g, frames = sim96 if det == 96 else _sim(det)
    acc = ParallaxAccumulator(_geometry(p, g), device="cpu", accumulate="latest", wrap_ids=True)
    threads = threading.active_count()
    tracker = AutotuneTracker(acc, mode="measure", every_s=0.0, bootstrap=40)
    acc.process(frames, np.arange(len(frames)))
    durations = []

    def step():
        t0 = time.perf_counter()
        with ACC_LOCK:
            tracker.step(0.002)
        durations.append(time.perf_counter() - t0)

    assert _until(step, lambda: tracker.result is not None)
    assert threading.active_count() == threads
    assert len(durations) > 3 and max(durations) < 1.0            # a unit at a time
    r = tracker.result
    _close(r)
    assert tracker.last["valid"] and tracker.last["rms_px"] < 0.35
    assert tracker.plan.size >= 4                   # groups grown for the dose (≥ 1e6 counts)
    _, _, meta = acc.snapshot()
    assert meta["autotune_state"] == "live"
    fit = meta["autotune"]["fit"]
    assert fit["c10"]["value"] == pytest.approx(r["c10"], abs=1e-3)
    assert meta["autotune"]["rows"] == [0, SCAN[0]] and meta["autotune_follow_state"] == "off"
    acc.close()


def _applied(args, tracker):
    """The geometry `args` now hold, with the errors of the fit that set it (the first fit may
    have come from the first rows held, while frames were still arriving)."""
    a, b = (args.c12 * math.cos(2 * math.radians(args.phi12)),
            args.c12 * math.sin(2 * math.radians(args.phi12)))
    return {"c10": args.defocus, "rotation": args.rotation, "c12a": a, "c12b": b,
            "sigma": tracker.result["sigma"]}


def _runtime(tmp_path, p, g, **settings):
    from live4d.config import PipelineConfig
    from live4d.parallax.runtime import ParallaxRuntime

    cfg = PipelineConfig(batch_size=64, scan=dict(width=SCAN[1], height=SCAN[0]), parallax=dict(
        enabled=True, energy=float(p.energy), semiangle=float(p.semiangle),
        angular_sampling=float(p.angular_sampling), scan_sampling=float(g.scan_step), defocus=-800.0, rotation=-12.0, flip_cols=True,
        accumulate="latest", autotune_every=0.0, out_dir=str(tmp_path), **settings))
    return ParallaxRuntime(cfg, device="cpu")


def _feed(runtime, frames, det):
    runtime.start_series((det, det), SCAN)
    for lo in range(0, len(frames), 64):
        runtime.sink.feed(frames[lo:lo + 64], np.arange(lo, min(lo + 64, len(frames))))


def test_follow_converges_through_the_runtime(tmp_path, sim96):
    """follow: the runtime's idle steps fit and apply the geometry (no viewer: straight to the
    algorithm), the arguments and the accumulator's geometry move to the simulation's, and the
    next fits, already there, apply nothing more."""
    p, g, frames = sim96
    runtime = _runtime(tmp_path, p, g, autotune="follow")
    _feed(runtime, frames, 96)
    tracker = runtime.acc.autotune
    assert tracker is not None and tracker.mode == "follow"
    assert _until(lambda: runtime.idle(0.2), lambda: tracker.applied >= 1)
    args = runtime.args
    _close(_applied(args, tracker))
    geo = runtime.acc.geometry
    assert geo.aberration_coefs["C10"] == pytest.approx(args.defocus)
    applied, fits = tracker.applied, tracker.fits
    assert _until(lambda: runtime.idle(0.2), lambda: tracker.fits >= fits + 2)
    assert tracker.applied == applied                              # converged: nothing to apply
    runtime.finish_series()
    runtime.close()


def test_follow_through_the_queued_viewer_path_and_a_hand_set_value(tmp_path, sim96):
    """With the viewer's queued control: a fit is queued like a slider request and applied by the
    next callback (`idle`); then a value set by hand drops follow back to measure."""
    from live4d.parallax.control import LiveControl, QueuedLiveControl

    p, g, frames = sim96
    runtime = _runtime(tmp_path, p, g, autotune="follow")
    runtime.control = LiveControl(runtime.algorithm, runtime.args)
    runtime.queued_control = QueuedLiveControl(runtime.control)
    _feed(runtime, frames, 96)
    runtime.control.attach(runtime.acc, lambda: runtime.sink)
    tracker = runtime.acc.autotune
    assert _until(lambda: runtime.idle(0.2), lambda: tracker.applied >= 1)
    if not runtime.queued_control.pending.empty():
        assert "Tuning queued" in runtime.queued_control.state()["note"]
    runtime.idle(0.0)                                              # the next callback applies it
    _close(_applied(runtime.args, tracker))
    assert "fit applied" in runtime.control.note
    state = runtime.queued_control.update({"c10": -950.0})         # by hand
    runtime.idle(0.0)
    state = runtime.control.state()
    assert runtime.args.autotune == "measure" and tracker.mode == "measure"
    switches = {s["name"]: s["value"] for s in state["switches"]}
    assert switches["autotune"] and not switches["autotune_follow"]
    assert "set by hand" in state["note"]
    runtime.finish_series()
    runtime.close()


def test_an_invalid_fit_is_never_applied(tmp_path):
    """Shot noise only: the fit is invalid, reported as such, and follow applies nothing."""
    p, g, frames = _sim(96, n_particles=0, dose=200)
    runtime = _runtime(tmp_path, p, g, autotune="follow")
    _feed(runtime, frames, 96)
    tracker = runtime.acc.autotune
    assert _until(lambda: runtime.idle(0.2), lambda: tracker.fits >= 2)
    assert tracker.applied == 0 and tracker.state == "invalid" and tracker.result is None
    assert runtime.args.defocus == -800.0 and runtime.args.rotation == -12.0
    meta = runtime.acc.snapshot()[2]
    assert meta["autotune_state"] == "invalid" and meta["autotune"]["reasons"]
    runtime.finish_series()
    runtime.close()


def test_the_sink_steps_autotune_then_obf_one_per_batch(sim96):
    """Each follower saves up its own share of the intervals into steps of OBF_STEP_S, at most
    one steps per batch (autotune first), and the load scale applies to both."""
    from live4d.parallax.obf import ObfTracker

    p, g, frames = sim96
    acc = ParallaxAccumulator(_geometry(p, g), device="cpu", accumulate="latest", wrap_ids=True)
    fit = AutotuneTracker(acc, mode="measure")
    obf = ObfTracker(acc, enabled=False)
    calls = []
    fit.step = lambda budget: calls.append(("autotune", budget)) or False
    obf.step = lambda budget: calls.append(("obf", budget)) or False
    sink = BatchSink(acc, obf_share=0.4, autotune_share=0.4)
    try:
        assert sink._budget(0.25, 0.01, 0.0, False) == pytest.approx(0.0025)
        for k in range(4):                                         # 4 ms each per batch
            sink.feed(frames[k * 16:(k + 1) * 16], np.arange(k * 16, (k + 1) * 16),
                      interval_s=0.01, queued_s=0.0)
        # batch 2: both reach 8 ms, autotune steps; batch 3: OBF (12 ms saved up); batch 4:
        # autotune again
        assert [c[0] for c in calls] == ["autotune", "obf", "autotune"]
        assert [c[1] for c in calls] == [pytest.approx(0.008), pytest.approx(0.012),
                                         pytest.approx(0.008)]
        assert OBF_STEP_S == pytest.approx(0.008)
        sink.obf_scale = 0.0                                       # a busy branch: neither
        sink.feed(frames[64:80], np.arange(64, 80), interval_s=0.01, queued_s=0.0)
        assert fit.share_scale == 0 and obf.share_scale == 0 and len(calls) == 3
    finally:
        acc.close()


def test_idle_gives_each_follower_its_share(tmp_path, sim96):
    p, g, frames = sim96
    runtime = _runtime(tmp_path, p, g, autotune="measure", autotune_share=0.25,
                       compute_obf=True, obf_share=0.5)
    runtime.start_series((96, 96), SCAN)
    calls = []
    runtime.acc.autotune.step = lambda b: calls.append(("autotune", b)) or False
    runtime.acc.obf.step = lambda b: calls.append(("obf", b)) or False
    runtime.idle(0.1)
    runtime.idle(0.0)                                              # tuning only
    assert calls == [("autotune", pytest.approx(0.025)), ("obf", pytest.approx(0.05))]
    runtime.finish_series()
    runtime.close()


def test_the_viewer_switches_move_the_fit_between_modes(tmp_path, sim96):
    from live4d.parallax.control import LiveControl

    p, g, frames = sim96
    runtime = _runtime(tmp_path, p, g)                             # autotune off
    runtime.start_series((96, 96), SCAN)
    control = LiveControl(runtime.algorithm, runtime.args)
    control.attach(runtime.acc, lambda: runtime.sink)
    assert runtime.acc.autotune is None
    control.update({"autotune": True})
    tracker = runtime.acc.autotune
    assert tracker is not None and tracker.mode == "measure" and runtime.args.autotune == "measure"
    control.update({"autotune_follow": True})
    assert tracker.mode == "follow"
    control.update({"c10": -900.0, "applied_by": "autotune"})     # the fit's own: stays
    assert tracker.mode == "follow"
    control.update({"autotune_follow": False})
    assert tracker.mode == "measure"
    control.update({"autotune": False})
    assert tracker.mode == "off" and runtime.args.autotune == "off"
    control.update({"autotune_follow": True})                      # follow implies the fit
    assert tracker.mode == "follow"
    control.update({"reset": True})
    assert tracker.mode == "off"
    runtime.finish_series()
    runtime.close()


def test_scan_mode_refuses_autotune(tmp_path, sim96):
    from live4d.parallax.settings import validate

    p, g, _ = sim96
    with pytest.raises(ValueError, match="accumulate: latest"):
        validate(dict(enabled=True, energy=p.energy, semiangle=10.0, angular_sampling=0.3,
                      scan_sampling=2.0, defocus=-1.0, rotation=0.0, autotune="measure"))
    acc = ParallaxAccumulator(_geometry(p, g), device="cpu")
    with pytest.raises(ValueError, match="latest"):
        AutotuneTracker(acc)


def test_the_region_of_the_most_recent_rows(sim96):
    """`rows` N: [r1 − N, r1) ending at the cursor's row; the previous pass's last N rows while
    the cursor is above row N (never a block of two passes); the rows held on the first pass;
    nothing while too few rows are held."""
    p, g, _ = sim96
    acc = ParallaxAccumulator(_geometry(p, g), device="cpu", accumulate="latest", wrap_ids=True)
    tracker = AutotuneTracker(acc, mode="measure", rows=30)
    ny, nx = SCAN
    n = ny * nx
    tracker.mark(np.arange(20 * nx))                               # 20 rows: too few
    assert tracker._region() is None
    tracker.mark(np.arange(20 * nx, 40 * nx))
    assert tracker._region() == (10, 40, 1)
    tracker.mark(np.arange(40 * nx, n + 10 * nx))                  # a pass and 10 rows
    assert tracker._region() == (18, 48, 1)
    tracker.mark(np.arange(n + 10 * nx, n + 45 * nx))
    assert tracker._region() == (15, 45, 1)
    tracker.rows = 0
    assert tracker._region() == (0, ny, 1)
    tracker.max_positions = 600                                    # binned to fit
    assert tracker._region() == (0, ny, 2)
    acc.close()


@pytest.mark.parametrize("frames_kind", ["zeros", "in_focus"])
def test_blank_or_in_focus_fields_are_not_valid(tmp_path, frames_kind):
    """daqsim's test images (all zeros) hold no contrast, and an in-focus scan has no shifts to
    tell the geometry from: both fits are invalid, and follow applies nothing (it would otherwise
    set C10 ≈ 0)."""
    if frames_kind == "zeros":
        p, g, frames = _sim(96, n_particles=0)
        frames = np.zeros_like(frames)
    else:
        p, g, frames = _sim(96, aberrations={"C10": 0.0})
    runtime = _runtime(tmp_path, p, g, autotune="follow")
    _feed(runtime, frames, 96)
    tracker = runtime.acc.autotune
    assert _until(lambda: runtime.idle(0.2), lambda: tracker.fits >= 2)
    assert tracker.applied == 0 and tracker.result is None and not tracker.last["valid"]
    if frames_kind == "zeros":
        assert "no contrast" in tracker.last["reasons"][-1]
    assert runtime.args.defocus == -800.0
    runtime.finish_series()
    runtime.close()
