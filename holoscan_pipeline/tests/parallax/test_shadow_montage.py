"""The shadow-montage options of parallax (`sync`, the phase-flip polarity and amplitude
crossover, `render_bin`) and fractional upsampling, against independent references:

- a deposit oracle (numpy, scan position i → round(i·U), plus each pixel's rounded shift, on the
  round(N·U) torus) for whole and fractional U: the raw sum and the coverage, exactly;
- a port of Seifer et al.'s `process_one` (shadow_montage_tiltseries_gui_2d_3d.py, elbaum-lab/
  shadow-package): tiles placed at their rounded centres on a padded canvas, averaged by count.
  With `sync` = Ns, `normalize` and no DC correction, live4d's image is that montage in the
  interior, for the four scan/detector orientation cases and both detector sizes;
- his CTF correction (`apply_ctf_correction`) on his own frequency grid, against the
  `bright_field` polarity with the amplitude crossover at his q_bf in physical units;
- and AGENTS.md's geometry checks through the runtime: both image sizes, a size change between
  series, empty and partial batches, and frames that disagree with START.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from live4d.algorithms.parallax.config import sync_geometry
from live4d.algorithms.parallax.engine import (
    ParallaxAccumulator,
    _electron_wavelength,
    preprocess_geometry,
    scan_offsets,
)
from live4d.algorithms.parallax.readout import ReadoutConfig, amplitude_crossover, fourier_filters

ENERGY = 300e3
STEP = 2.0                     # Å
DALPHA = 0.5                   # mrad / detector px


def _geometry(det, scan, u, c10, *, rotation=0.0, flip=False, semiangle=5.15, center=None):
    return preprocess_geometry(
        det_shape=(det, det), scan_shape=scan, scan_sampling=(STEP, STEP), energy=ENERGY,
        semiangle_cutoff=semiangle, angular_sampling=(DALPHA, DALPHA),
        aberration_coefs={"C10": c10}, rotation_angle=math.radians(rotation), upsampling_factor=u,
        probe_center=center, flip_cols=flip)


def _frames(scan, det, seed=0):
    return np.random.default_rng(seed).integers(0, 50, size=(scan[0] * scan[1], det, det),
                                                dtype=np.uint16)


def deposit_oracle(frames, geo):
    """The shift-and-sum and its deposit count, from scratch: position (iy, ix) at
    (round(iy·U), round(ix·U)), each bright-field pixel at its shift, wrapped on the torus."""
    ny, nx = geo.scan_shape
    nyu, nxu = geo.upsampled_scan_gpts
    u = float(geo.upsampling_factor)
    out = np.zeros((nyu, nxu))
    count = np.zeros((nyu, nxu))
    vals = frames.reshape(len(frames), -1)[:, geo.bf_flat_inds].astype(np.float64)
    for i in range(len(frames)):
        iy, ix = divmod(i, nx)
        y = (math.floor(iy * u + 0.5) + geo.shifts[:, 0]) % nyu
        x = (math.floor(ix * u + 0.5) + geo.shifts[:, 1]) % nxu
        np.add.at(out, (y, x), vals[i])
        np.add.at(count, (y, x), 1)
    return out, count


# ── fractional upsampling ──────────────────────────────────────────────────────

def test_scan_offsets_round_half_up_and_whole_u():
    np.testing.assert_array_equal(scan_offsets(5, 2), [0, 2, 4, 6, 8])
    np.testing.assert_array_equal(scan_offsets(5, 2.5), [0, 3, 5, 8, 10])   # 2.5, 7.5 round up
    geo = _geometry(32, (10, 7), 2.4, -300.0)
    assert geo.upsampled_scan_gpts == (24, 17)                                # 24.0, 16.8
    assert geo.upsampled_scan_sampling == pytest.approx((STEP / 2.4, STEP / 2.4))
    assert geo.scan_sampling == (STEP, STEP)
    assert isinstance(_geometry(32, (10, 7), 3.0, -300.0).upsampling_factor, int)


@pytest.mark.parametrize("det", [96, 192])
@pytest.mark.parametrize("u", [1, 2, 2.4, 3.3])
def test_deposits_match_the_oracle(det, u):
    """The raw sum and the coverage channel equal the oracle exactly (integer counts), for whole
    and fractional U, a full and a partial scan, at both detector sizes."""
    scan = (9, 11)
    geo = _geometry(det, scan, u, -2500.0, rotation=17.0, center=(det / 2 - 1.2, det / 2 + 0.7))
    frames = _frames(scan, det, seed=det)
    acc = ParallaxAccumulator(geo, device="cpu", readout=ReadoutConfig(
        phase_flip=False, dc_correct=False, coverage_channel=True))
    for n in (40, len(frames)):                         # mid-scan, then complete
        acc.process(frames[acc._n_total:n], np.arange(acc._n_total, n))
        out, count = deposit_oracle(frames[:n], geo)
        np.testing.assert_array_equal(acc.result(), out)
        np.testing.assert_array_equal(acc.channels()["coverage"].numpy(), count)


def test_dc_correction_is_exact_with_fractional_u():
    """The DC correction subtracts each bright-field pixel's scan mean once per deposit: the
    image equals the oracle's shift-and-sum of the mean-removed values."""
    scan, det, u = (8, 10), 96, 2.4
    geo = _geometry(det, scan, u, -2500.0, rotation=-7.0)
    frames = _frames(scan, det, seed=3)
    acc = ParallaxAccumulator(geo, device="cpu", readout=ReadoutConfig(
        phase_flip=False, suppress_nyquist=False))
    acc.process(frames, np.arange(len(frames)))
    vals = frames.reshape(len(frames), -1)[:, geo.bf_flat_inds].astype(np.float64)
    centred = frames.astype(np.float64).reshape(len(frames), -1)
    centred[:, geo.bf_flat_inds] = vals - vals.mean(0)
    out, _ = deposit_oracle(centred.reshape(frames.shape), geo)
    np.testing.assert_allclose(acc.channels()["parallax"].numpy(), out, atol=2e-3)


def test_swap_row_sources_with_fractional_u():
    """The output rows each scan row deposits on (for "swap" and `complete_rows`), against the
    deposits themselves."""
    geo = _geometry(96, (12, 9), 2.4, -2500.0, rotation=31.0)
    acc = ParallaxAccumulator(geo, device="cpu", accumulate="swap", wrap_ids=True)
    nyu = geo.upsampled_scan_gpts[0]
    expect = np.zeros((nyu, 12), bool)
    for iy, y0 in enumerate(scan_offsets(12, 2.4)):
        expect[(y0 + geo.shifts[:, 0]) % nyu, iy] = True
    np.testing.assert_array_equal(acc._sources, expect)
    last = np.where(expect.any(1), 11 - np.argmax(expect[:, ::-1], axis=1), -1)
    np.testing.assert_array_equal(acc._row_source, last)


# ── the shadow montage (Seifer et al.) ─────────────────────────────────────────

def seifer_montage(frames, keep, ns, case, centre):
    """`process_one` without its CTF, crop and resize, in (row, col) order: each frame's
    bright-field pixels (`keep`), unflipped, as a tile centred at the rounded scan position
    (±Ns per position along each axis by `case`) on a padded canvas, averaged by count. Returns
    the canvas and, per axis, (A, s) with canvas index = A + s · (live4d's output index)."""
    n_img, h, w = frames.shape
    ny = nx = int(round(math.sqrt(n_img)))
    dy = ns if case in (1, 3) else -ns          # his yshift_dy: rows
    dx = ns if case <= 2 else -ns               # his xshift_dx: columns

    def mround(v):                              # matlab_round_positive
        return int(math.floor(v + 0.5))

    cy, cx = mround(2 * h + abs(ns) * ny), mround(2 * w + abs(ns) * nx)
    y0, x0 = int(math.floor((1 + cy) / 2.0)) - 1, int(math.floor((1 + cx) / 2.0)) - 1
    tile = np.zeros((cy, cx))
    count = np.zeros((cy, cx))
    half_lo_y, half_lo_x = h // 2 - 1, w // 2 - 1
    for ind0 in range(n_img):
        xp, yp = 1 + ind0 % nx, 1 + ind0 // nx
        xc = mround(x0 + 1 + (xp - nx / 2.0) * dx) - 1
        yc = mround(y0 + 1 + (yp - ny / 2.0) * dy) - 1
        ys, xs = yc - half_lo_y, xc - half_lo_x
        tile[ys:ys + h, xs:xs + w] += frames[ind0] * keep
        count[ys:ys + h, xs:xs + w] += keep
    image = tile / np.maximum(count, 1)
    # canvas index of live4d's output pixel, per axis: the tile centre is y0 + (1 − N/2)·d +
    # round(i·Ns) (d > 0) or y0 − (1 − N/2)·Ns − round(i·Ns) (d < 0), and a detector pixel at
    # offset u from the disk centre c lands at centre − (H//2 − 1) + c + u
    maps = []
    for d, n, origin, c, half in ((dy, ny, y0, centre[0], half_lo_y),
                                  (dx, nx, x0, centre[1], half_lo_x)):
        k = (1 - n / 2) * abs(ns)
        assert float(k).is_integer()            # no rounding phase between the two
        a = origin + (k if d > 0 else -k) - half + c
        maps.append((int(a), 1 if d > 0 else -1))
    return image, maps


# Seifer's case → live4d's (sign of C10, column flip): the shift of the pixel at detector offset
# (u, v) is sign(C10)·(u, ±v), and his tile adds (u, v) with the scan reversed where d < 0
CASES = {1: (+1, False), 2: (-1, True), 3: (+1, True), 4: (-1, False)}


@pytest.mark.parametrize("det", [96, 192])
@pytest.mark.parametrize("case", [1, 2, 3, 4])
def test_sync_reproduces_the_shadow_montage(det, case):
    """`sync` = 2.4 (fractional), `normalize`, no DC correction: in the interior (no deposit
    wraps) live4d's image is the montage, for every orientation case and both sizes."""
    ns, scan = 2.4, (32, 32)                    # (1 − 32/2)·2.4 = −36: no rounding phase
    sign, flip = CASES[case]
    u, c10 = sync_geometry(ns, sign * 100.0, STEP, DALPHA)
    assert u == ns and abs(c10) == pytest.approx(STEP / (ns * DALPHA * 1e-3))
    centre = (det // 2 - 3, det // 2 + 2)
    geo = _geometry(det, scan, u, c10, flip=flip, center=centre)
    rows, cols = np.divmod(geo.bf_flat_inds, det)
    off = np.stack([rows - centre[0], cols - centre[1]], 1)
    # one output pixel per detector pixel: the shift is the offset, signed
    np.testing.assert_array_equal(geo.shifts, sign * off * np.array([1, -1 if flip else 1]))
    keep = np.zeros((det, det))
    keep.flat[geo.bf_flat_inds] = 1                          # radius 10.3 px: no ties
    rr, cc = np.indices((det, det))
    np.testing.assert_array_equal(keep, np.hypot(rr - centre[0], cc - centre[1]) <= 10.3)

    frames = _frames(scan, det, seed=case)
    acc = ParallaxAccumulator(geo, device="cpu", readout=ReadoutConfig(
        phase_flip=False, dc_correct=False, normalize=True, suppress_nyquist=False))
    acc.process(frames, np.arange(len(frames)))
    ours = acc.channels()["parallax"].numpy()

    theirs, ((ay, sy), (ax, sx)) = seifer_montage(frames.astype(np.float64), keep, ns, case,
                                                  centre)
    nyu, nxu = geo.upsampled_scan_gpts
    margin = 13                                               # > the 10.3 px reach: no wraps
    y = np.arange(margin, nyu - margin)
    x = np.arange(margin, nxu - margin)
    np.testing.assert_allclose(ours[np.ix_(y, x)], theirs[np.ix_(ay + sy * y, ax + sx * x)],
                               rtol=1e-5)


def seifer_ctf(n, step_nm, ns, bf, energy_kev, alpha_rad, sign):
    """His `apply_ctf_correction` multiplier, on his fftshifted grid (odd n: centred)."""
    gv = np.arange(1, n + 1) - (1 + n) / 2.0
    q_y, q_x = np.meshgrid(gv, gv, indexing="xy")
    q2 = (q_x / (n * step_nm / ns)) ** 2 + (q_y / (n * step_nm / ns)) ** 2
    q2_bf = (bf / n) ** 2
    calc_defocus_nm = bf * step_nm / (ns * 2 * alpha_rad)
    wavelength_nm = 1.2398 / math.sqrt(energy_kev * (2 * 511 + energy_kev))
    transfer = np.sin(-sign * math.pi * calc_defocus_nm * wavelength_nm * q2)
    inv = np.where(transfer >= 0, 1.0, -1.0)
    if sign > 0:
        modulation = -np.cos((math.pi / 2.0) * (q2 / q2_bf))
        modulation[q2 > 2 * q2_bf] = 1.0
        inv = inv * modulation
    return inv, transfer, wavelength_nm, calc_defocus_nm


@pytest.mark.parametrize("sign", [-1, +1])
def test_bright_field_polarity_matches_the_shadow_montage_ctf(sign):
    """His CTF correction is the `bright_field` flip, with (overfocus) the amplitude crossover
    at his q_bf: (bf/n) in his units of 1/nm, bf/(10 n) 1/Å. Equal wherever his transfer is
    not exactly zero (there he takes +1, the sign function 0)."""
    n, ns, bf, energy_kev, alpha = 151, 2.4, 41.0, 300.0, 0.0205
    step_nm = STEP / 10
    inv, transfer, wl_nm, c_nm = seifer_ctf(n, step_nm, ns, bf, energy_kev, alpha, sign)
    keep_q = bf / (10 * n) if sign > 0 else None
    _, flip = fourier_filters((n, n), (10 * step_nm / ns,) * 2, 10 * wl_nm,
                              {"C10": sign * 10 * c_nm}, polarity="bright_field",
                              keep_amplitude_q=bf / (10 * n))
    theirs = np.fft.ifftshift(inv)
    live = np.fft.ifftshift(transfer) != 0
    np.testing.assert_allclose(flip[live], theirs[live], atol=1e-12)
    if keep_q is None:                         # underfocus: a plain flip, no crossover
        assert set(np.unique(flip[live])) == {-1.0, 1.0}


def test_polarity_and_crossover():
    """`bright_field` is the negative of `phase`; the crossover applies only where the first
    lobe is −1 (phase: underfocus; bright_field: overfocus), is −cos(πq²/2q_c²) times the flip
    up to q² = 2q_c² (0 at q_c, unflipped at low q, continuous at √2 q_c), and "auto" puts q_c
    where χ = π/4."""
    lam = _electron_wavelength(ENERGY)
    gpts, sampling = (64, 64), (0.8, 0.8)
    for c10 in (-400.0, 400.0):
        _, phase = fourier_filters(gpts, sampling, lam, {"C10": c10})
        _, bright = fourier_filters(gpts, sampling, lam, {"C10": c10}, polarity="bright_field")
        np.testing.assert_array_equal(bright, -phase)
    q = np.hypot(*np.meshgrid(np.fft.fftfreq(64, 0.8), np.fft.fftfreq(64, 0.8), indexing="ij"))
    qc = amplitude_crossover(lam, {"C10": -400.0}, "auto")
    assert math.pi * lam * 400.0 * qc**2 == pytest.approx(math.pi / 4)
    for c10, polarity, applied in ((-400.0, "phase", True), (400.0, "phase", False),
                                   (400.0, "bright_field", True), (-400.0, "bright_field", False)):
        _, plain = fourier_filters(gpts, sampling, lam, {"C10": c10}, polarity=polarity)
        _, kept = fourier_filters(gpts, sampling, lam, {"C10": c10}, polarity=polarity,
                                  keep_amplitude_q=qc)
        inside = (q > 0) & (q**2 <= 2 * qc**2)
        if not applied:
            np.testing.assert_array_equal(kept, plain)
            continue
        np.testing.assert_allclose(kept[inside], plain[inside] * -np.cos(np.pi / 2 * q[inside]**2
                                                                         / qc**2))
        np.testing.assert_array_equal(kept[~inside], plain[~inside])
        low = (q > 0) & (q < 0.5 * qc)
        assert (kept[low] > 0).all()                      # the raw contrast's sign kept


def test_render_bin_averages_blocks_and_scales_the_metadata():
    scan, det, u = (12, 10), 96, 2.4                        # 29 x 24 output pixels
    geo = _geometry(det, scan, 2, -2500.0, rotation=9.0)    # 24 x 20
    frames = _frames(scan, det, seed=5)
    plain = ParallaxAccumulator(geo, device="cpu")
    binned = ParallaxAccumulator(geo, device="cpu", render_bin=4)
    for acc in (plain, binned):
        acc.process(frames[:70], np.arange(70))
    s1, names, m1 = plain.snapshot()
    s4, _, m4 = binned.snapshot()
    assert s4.shape == (len(names), 6, 5)
    np.testing.assert_allclose(s4, s1.reshape(len(names), 6, 4, 5, 4).mean((2, 4)), rtol=1e-5,
                               atol=1e-4)
    np.testing.assert_allclose(s4.mean(axis=(1, 2)), s1.mean(axis=(1, 2)), rtol=1e-4, atol=1e-4)
    assert m4["sampling_A"] == pytest.approx([4 * v for v in m1["sampling_A"]])
    assert m4["render_bin"] == 4
    r0, r1 = m1["complete_rows"]
    assert m4["complete_rows"] == [-(-r0 // 4), max(-(-r0 // 4), r1 // 4)]
    assert all(v.shape == (6, 5) for v in binned.images().values())
    with pytest.raises(ValueError, match="render_bin"):
        ParallaxAccumulator(_geometry(det, scan, u, -2500.0), device="cpu", render_bin=2)


# ── the runtime: both sizes, size changes, empty/partial batches, mismatches ───

def _config(tmp_path, **settings):
    from live4d.config import PipelineConfig
    return PipelineConfig(batch_size=7, scan=dict(width=9, height=6), parallax=dict(
        enabled=True, energy=ENERGY, semiangle=5.15, angular_sampling=DALPHA, scan_sampling=STEP,
        defocus=-100.0, rotation=0.0, out_dir=str(tmp_path), **settings))


def test_runtime_sync_render_bin_both_sizes_and_batches(tmp_path):
    """A shadow-montage configuration (sync 2.4, the bright-field polarity and the crossover)
    through the runtime: series of 96², 192², 96² frames, with an empty and partial batches,
    give the accumulator's own result, and frames that disagree with START are refused."""
    from live4d.parallax.runtime import ParallaxRuntime

    runtime = ParallaxRuntime(_config(tmp_path, sync=2.4, phase_flip_polarity="bright_field",
                                      phase_flip_keep_amplitude="auto", normalize=True),
                              device="cpu")
    for k, det in enumerate((96, 192, 96)):
        frames = _frames((6, 9), det, seed=k)
        runtime.start_series((det, det), (6, 9))
        acc = runtime.acc
        assert acc.geometry.upsampling_factor == 2.4
        assert acc.geometry.upsampled_scan_gpts == (14, 22)              # 14.4, 21.6
        assert acc.geometry.aberration_coefs["C10"] == pytest.approx(-STEP / (2.4 * DALPHA * 1e-3))
        reference = ParallaxAccumulator(acc.geometry, device="cpu", readout=acc.readout_config)
        reference.process(frames, np.arange(54))
        runtime.sink.feed(frames[:0], np.arange(0))                      # empty
        for start in (0, 7, 14, 30):                                     # partial batches
            stop = {0: 7, 7: 14, 14: 30, 30: 54}[start]
            runtime.sink.feed(frames[start:stop], np.arange(start, stop))
        with pytest.raises(ValueError, match="detector shape"):
            runtime.sink.feed(np.zeros((2, det + 1, det), np.uint16), np.arange(2))
        np.testing.assert_allclose(acc.result(), reference.result(), rtol=1e-6)
        runtime.finish_series()
        img = np.load(tmp_path / "parallax_phase_flipped.npy")
        np.testing.assert_allclose(img, reference.channels()["phase_flipped"].numpy(), rtol=1e-5,
                                   atol=1e-5)
    assert runtime.rounds == 3
    runtime.close()


def test_runtime_render_bin_must_divide_the_grid(tmp_path):
    from live4d.parallax.runtime import ParallaxRuntime

    runtime = ParallaxRuntime(_config(tmp_path, upsampling=2, render_bin=3), device="cpu")
    runtime.start_series((96, 96), (6, 9))                   # 12 x 18: 3 divides both
    assert runtime.acc.snapshot()[0].shape[1:] == (4, 6)
    runtime.finish_series()
    assert np.load(tmp_path / "parallax_corrected.npy").shape == (4, 6)
    runtime.close()
    bad = ParallaxRuntime(_config(tmp_path, upsampling=2.4, render_bin=3), device="cpu")
    with pytest.raises(ValueError, match="render_bin 3 must divide"):
        bad.start_series((96, 96), (6, 9))                   # 14 x 22
    bad.close()


def test_settings_validate_the_new_keys():
    from live4d.parallax.settings import validate

    base = dict(enabled=True, energy=ENERGY, semiangle=5.0, angular_sampling=DALPHA,
                scan_sampling=STEP, defocus=-100.0, rotation=0.0)
    assert validate({**base, "upsampling": 2.4, "sync": 3.3, "render_bin": 2,
                     "phase_flip_polarity": "bright_field",
                     "phase_flip_keep_amplitude": "auto"})["sync"] == 3.3
    assert validate({**base, "phase_flip_keep_amplitude": 0.05})["phase_flip_keep_amplitude"] == 0.05
    for bad in ({"upsampling": 0.5}, {"sync": 70}, {"render_bin": 0},
                {"phase_flip_polarity": "dark"}, {"phase_flip_keep_amplitude": -1},
                {"sync": 2.0, "defocus": 0.0}):
        with pytest.raises(ValueError):
            validate({**base, **bad})
