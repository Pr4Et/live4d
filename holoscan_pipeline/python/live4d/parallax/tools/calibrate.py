"""Calibrate the parallax geometry from one recorded scan and write it as live4d settings.

    python -m live4d.parallax.tools.calibrate scan.dstream --energy 200000 --semiangle 30 \\
        --scan-sampling 1.976 --out session/calibration [--template pipeline.yaml]

Run it once per microscope configuration (camera length, detector binning, scan rotation), on a
scan recorded with `tools/record_dstream.py` at a defocus of a few hundred Å over an aperiodic
area. From the frames alone it measures:

- the bright-field disk: centre, radius and, without `--angular-sampling`, the angular sampling
  (the nominal semiangle over the fitted radius), plus flagged and hot pixels;
- the descan: the disk's drift over the scan, which the live reconstruction assumes is none;
- the parallax geometry from the shifts of virtual bright-field images: the column flip, the
  scan/detector rotation, C10 and (when significant) C12/φ12, with bootstrap errors and the
  variance-loss check;
- a verdict: whether the fit can be used, and if not why and what to record instead.

`live4d.algorithms.parallax.calibration` holds the method. Only the energy, the semiangle and the
scan step must be given: the data cannot tell them. The scan size comes from `--scan`, else
START's header_appendix, else a square raster of the frames recorded.

Writes into `--out`:

    calibration.yaml   `scan:` and `parallax:` blocks to merge into the pipeline YAML
    calibration.json   everything measured, with the START metadata
    calibration.png    diagnostics (needs matplotlib)
    pipeline.yaml      with --template: the template with both blocks merged in (valid fits only)

The YAML's values are the *targets* the live reconstruction is built for. At the microscope the
operator tunes the defocus and astigmatism to them, watching the live image and its FFT. The
rotation, the flip and the centre stay fixed for that configuration. Exit status 2: the fit is
not valid (its `enabled` is then false).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

from live4d.algorithms.parallax.calibration import (
    Batches,
    Calibration,
    _freqs,
    _ramp,
    _rot,
    _wrap_deg,
    array_batches,
    calibrate,
    model_shifts,
)
from live4d.parallax.tools.dstream import describe_start, recording_start, start_scan


# ── frames from a recording ────────────────────────────────────────────────────

def file_batches(path: Path, batch: int = 4096) -> Batches:
    """A re-iterable source of `(ids, frames)` batches from a `.dstream` or a `.npy` of frames.
    Calling it with `every=k` yields only every k-th frame (and decodes only those)."""
    path = Path(path)
    if path.suffix == ".npy":
        data = np.load(path, mmap_mode="r")
        return array_batches(data.reshape(-1, *data.shape[-2:]), batch)

    def gen(every: int = 1):
        from live4d.parallax.ingest.codec import decode_message
        from live4d.parallax.ingest.dstream import iter_records

        ids, frames = [], []
        for i, raw in enumerate(iter_records(path)):
            if every > 1 and i % every:
                continue                      # skipped records are never parsed
            mtype, image_id, frame = decode_message(raw)
            if mtype != "image":
                if mtype == "end":
                    break
                continue
            ids.append(image_id)
            frames.append(frame)
            if len(ids) == batch:
                yield np.asarray(ids), np.stack(frames)
                ids, frames = [], []
        if ids:
            yield np.asarray(ids), np.stack(frames)
    return gen


def recording_metadata(path: Path) -> dict:
    """START's acquisition fields for a `.dstream`; the frame shape and count for a `.npy`."""
    path = Path(path)
    if path.suffix == ".npy":
        data = np.load(path, mmap_mode="r")
        n = int(np.prod(data.shape[:-2]))
        return {"image_size_y": int(data.shape[-2]), "image_size_x": int(data.shape[-1]),
                "image_dtype": str(data.dtype), "number_of_images": n,
                **({"header_appendix": {"scan_height": int(data.shape[-4]),
                                        "scan_width": int(data.shape[-3])}}
                   if data.ndim == 4 else {})}
    return recording_start(path)


def resolve_scan(given, meta: dict) -> tuple[tuple[int, int], str]:
    """The scan size and where it came from: `--scan`, START's header_appendix, or a square
    raster of number_of_images."""
    if given:
        return (int(given[0]), int(given[1])), "--scan"
    scan = start_scan(meta)
    if scan:
        return scan, "header_appendix"
    n = int(meta.get("number_of_images") or 0)
    side = math.isqrt(n)
    if n and side * side == n:
        return (side, side), f"square raster of {n} images"
    raise ValueError(f"no scan size: give --scan (START has {n} images and no header_appendix)")


# ── report ─────────────────────────────────────────────────────────────────────

def report(cal: Calibration) -> list[str]:
    d, g, ho, sig = cal.disk, cal.geometry, cal.higher_orders, cal.sigma
    radius_mrad = d.radius * cal.angular_sampling
    edge_c30 = abs(ho["c30"]) * (cal.semiangle * 1e-3) ** 3              # Å at the disk edge
    if cal.angular_sampling_derived:
        sampling = (f"angular sampling {cal.angular_sampling:.4f} mrad/px derived from the "
                    f"nominal semiangle {cal.semiangle:g} mrad")
    else:
        sampling = (f"{radius_mrad:.2f} mrad at {cal.angular_sampling:g} mrad/px (semiangle "
                    f"{cal.semiangle:g}: {100 * (radius_mrad / cal.semiangle - 1):+.1f}%)")
    lines = [
        f"[calibrate] {cal.frames} frames, detector {d.shape[0]}x{d.shape[1]}, scan "
        f"{cal.scan[0]}x{cal.scan[1]}",
        f"[calibrate] disk: centre ({d.center[0]:.2f}, {d.center[1]:.2f}) px, radius "
        f"{d.radius:.2f} px, {sampling}",
    ]
    for name, pixels in (("flagged (dtype maximum)", d.flagged), ("hot", d.hot)):
        if pixels:
            where = ", ".join(f"({q[0]},{q[1]}) {'IN the disk' if d.inside(q) else 'outside'}"
                              for q in pixels[:8])
            lines.append(f"[calibrate] {len(pixels)} {name} pixel(s): {where}"
                         + (" …" if len(pixels) > 8 else ""))
    dsc = cal.descan
    if dsc.get("valid"):
        lines.append(
            f"[calibrate] descan: the disk drifts {dsc['drift_px']:.2f} px "
            f"({dsc['drift_mrad']:.2f} mrad, {100 * dsc['fraction_of_radius']:.1f}% of the radius) "
            f"over the scan (quadratic fit of {dsc['grid'][0]}x{dsc['grid'][1]} block means; "
            f"linear part {dsc['linear']['drift_px']:.2f} px; block scatter "
            f"{dsc['resid_px']:.2f} px)")
    lines += [
        f"[calibrate] shifts of {cal.n_groups} groups of {cal.group_size}x{cal.group_size} px at "
        f"least {cal.margin_px:.1f} px inside the edge, below {cal.lowpass:.3f} 1/Å "
        f"({1 / cal.lowpass:.1f} Å), {cal.iterations} iterations, {cal.outliers} outliers left "
        f"out; rms residual {cal.shift_rms_px:.3f} scan px",
        f"[calibrate] parallax geometry: C10 {g['c10']:.1f} ± {sig.get('c10', 0):.1f} Å, C12 "
        f"{g['c12']:.1f} ± {sig.get('c12', 0):.1f} Å at {g['phi12_deg']:.1f}°, rotation "
        f"{g['rotation_deg']:.2f} ± {sig.get('rotation_deg', 0):.2f}°, columns "
        f"{'flipped' if g['flip_cols'] else 'not flipped'} (depth of field λ/α² = "
        f"{cal.depth_of_field:.0f} Å)",
        f"[calibrate] the twin (C10 {-g['c10']:.1f} Å, rotation "
        f"{_wrap_deg(g['rotation_deg'] + 180):.2f}°) gives the same shifts",
        f"[calibrate] beyond quadratic (diagnostic; parallax corrects quadratic aberrations "
        f"only): with C30 {ho['c30'] / 1e4:.2f} ± {sig.get('c30', 0) / 1e4:.2f} µm "
        f"({edge_c30 / cal.scan_sampling:.2f} scan px of shift at {cal.semiangle:g} mrad), C21 "
        f"{ho['c21']:.0f} Å at {ho['phi21_deg']:.0f}°, C23 {ho['c23']:.0f} Å at "
        f"{ho['phi23_deg']:.0f}° and C10 {ho['c10']:.1f} Å the rms residual drops to "
        f"{cal.higher_order_rms_px:.3f} px (probe aberrations, or radial distortion of the "
        f"pattern on the detector)",
    ]
    if cal.loss:
        lo = cal.loss
        lines.append(
            f"[calibrate] variance loss of the groups: geometry {lo['geometry']:.4f}, no shifts "
            f"{lo['no_shift']:.4f}, other handedness at best {lo['best_other_handedness']:.4f}, "
            f"with the higher orders {lo['with_higher_orders']:.4f}; minimum along C10 at "
            f"{lo['best_c10']:.0f} Å, along θ at {lo['best_rotation']:.2f}°")
    if cal.refine:
        rf = cal.refine
        where = (f"C10 {rf['best_c10']:.0f} Å, {rf['gain']:.2f}× the lattice prominence at the "
                 f"shift fit's {rf['fit_c10']:.0f} Å")
        if rf["used"]:
            used = "the defocus uses it"
            if abs(rf["best_c10"] - rf["fit_c10"]) > 2 * cal.depth_of_field:
                used += (" (the low-frequency contrast the shifts measure, e.g. a support film, "
                         "focuses elsewhere)")
        elif rf["at_edge"]:
            used = "at the end of the range: the defocus keeps the shift fit; widen the span"
        else:
            used = ("no C10 stands out (no lattice above the diffuse background): the defocus "
                    "keeps the shift fit")
        lines.append(
            f"[calibrate] focus on the lattice ({rf['band'][0]:.3f}–{rf['band'][1]:.3f} 1/Å, "
            f"×{rf['upsampling']} over {rf['region'][0]}x{rf['region'][1]} positions): {where}; "
            f"{used}")
    v = cal.verdict
    if v:
        lines.append(f"[calibrate] verdict: {'VALID' if v['valid'] else 'NOT VALID'}")
        lines += [f"[calibrate]   ✗ {r}" for r in v["reasons"]]
        lines += [f"[calibrate]   ! {w}" for w in v["warnings"]]
        lines += [f"[calibrate]   → {a}" for a in v["advice"]]
    return lines


def plot(cal: Calibration, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import torch

    fig, ax = plt.subplots(2, 5, figsize=(25, 9.5))
    d, g, ho = cal.disk, cal.geometry, cal.higher_orders
    ax[0, 0].imshow(np.log1p(np.clip(cal._mean, 0, None)), cmap="gray")
    ax[0, 0].add_patch(plt.Circle(d.center[::-1], d.radius, fill=False, color="tab:orange"))
    ax[0, 0].add_patch(plt.Circle(d.center[::-1], d.radius - cal.margin_px, fill=False,
                                  color="tab:orange", ls="--"))
    ax[0, 0].plot(d.center[1], d.center[0], "+", color="tab:orange")
    for q in d.flagged + d.hot:
        ax[0, 0].plot(q[1], q[0], "x", color="tab:red")
    ax[0, 0].set_title(f"mean frame (log); r = {d.radius:.2f} px, groups inside the dashed circle")

    keep = cal._keep
    kap = cal._kappa[keep]
    s = cal._shifts[keep] - cal._t                                    # without the translation
    fit = model_shifts(g, kap)
    off = kap / (cal.angular_sampling * 1e-3)
    ax[0, 1].quiver(off[:, 1], off[:, 0], s[:, 1], s[:, 0], color="k", angles="xy",
                    label="measured")
    ax[0, 1].quiver(off[:, 1], off[:, 0], fit[:, 1], fit[:, 0], color="tab:blue", angles="xy",
                    alpha=0.6, label="geometry")
    ax[0, 1].legend(loc="upper right")
    ax[0, 1].set_title("vBF shifts (Å) per group (raw-frame px)")

    r = (s - fit) / cal.scan_sampling
    sc = ax[0, 2].scatter(off[:, 1], off[:, 0], c=np.hypot(r[:, 0], r[:, 1]), cmap="viridis")
    fig.colorbar(sc, ax=ax[0, 2], label="scan px")
    ax[0, 2].set_title(f"residual of the geometry (rms {cal.shift_rms_px:.3f} px)")
    for a in (ax[0, 1], ax[0, 2]):
        a.invert_yaxis()
        a.set_aspect("equal")

    # radial shift per radian of tilt, s·a / |a|²: flat for a quadratic surface
    b = _rot(g["rotation_deg"]) @ np.diag([1.0, -1.0 if g["flip_cols"] else 1.0])
    a = kap @ b.T
    a2 = (a ** 2).sum(1)
    ok = a2 > (2 * cal.angular_sampling * 1e-3) ** 2
    ax[0, 3].plot(np.sqrt(a2[ok]) * 1e3, (s[ok] * a[ok]).sum(1) / a2[ok], ".", ms=3, color="k",
                  label="measured")
    al = np.linspace(0, cal.semiangle, 50)
    ax[0, 3].axhline(g["c10"], color="tab:blue", ls="--", label="geometry C10")
    ax[0, 3].plot(al, ho["c10"] + ho["c30"] * (al * 1e-3) ** 2, color="tab:orange",
                  label="C10 + C30 α² (diagnostic)")
    ax[0, 3].set_xlabel("tilt α (mrad)")
    ax[0, 3].set_ylabel("s·α / α² (Å)")
    ax[0, 3].legend()
    ax[0, 3].set_title("radial shift per tilt")

    dsc = cal.descan
    if dsc.get("valid"):
        m = np.asarray(dsc["map"]) - np.asarray(dsc["mean_center"])
        im = ax[0, 4].imshow(np.hypot(m[..., 0], m[..., 1]), cmap="magma")
        yy, xx = np.indices(m.shape[:2])
        ax[0, 4].quiver(xx, yy, m[..., 1], -m[..., 0], color="w", angles="xy")
        fig.colorbar(im, ax=ax[0, 4], label="detector px")
        ax[0, 4].set_title(f"descan per {dsc['block']}² block: "
                           f"drift {dsc['drift_px']:.2f} px")
    else:
        ax[0, 4].set_axis_off()

    if cal.loss:
        lo = cal.loss
        ax[1, 0].plot(lo["c10"], lo["loss_c10"], ".-")
        ax[1, 0].axvline(g["c10"], color="tab:blue", ls="--")
        ax[1, 0].set_xlabel("C10 (Å)")
        ax[1, 0].set_ylabel("variance loss (groups)")
        ax[1, 0].set_title("along C10")
        ax[1, 1].plot(lo["rotation"], lo["loss_rotation"], ".-")
        ax[1, 1].axvline(g["rotation_deg"], color="tab:blue", ls="--")
        ax[1, 1].set_xlabel("rotation (°)")
        ax[1, 1].set_title("along θ")
        ax[1, 2].plot(lo["other_rotation"], lo["loss_other_handedness"], ".-", color="gray")
        ax[1, 2].axhline(lo["geometry"], color="tab:blue", ls="--", label="this handedness")
        ax[1, 2].legend()
        ax[1, 2].set_xlabel("rotation (°)")
        ax[1, 2].set_title("the other handedness, all rotations")
    if cal.refine:
        rf = cal.refine
        a = ax[1, 0].twinx() if cal.loss else ax[1, 0]
        a.plot(rf["c10"], rf["prominence"], ".-", color="tab:orange")
        a.axvline(rf["best_c10"], color="tab:orange", ls="--")
        a.set_ylabel(f"lattice prominence {rf['band'][0]:.2f}–{rf['band'][1]:.2f} 1/Å",
                     color="tab:orange")
        ax[1, 0].set_xlabel("C10 (Å)")
        ax[1, 0].set_title("along C10: loss (blue) and lattice prominence (orange)")

    images = cal._images
    qy, qx = _freqs(images.shape[1:], images.device)
    sh = torch.as_tensor(-model_shifts(g, cal._kappa) / cal.scan_sampling, device=images.device)
    aligned = torch.fft.ifft2(torch.fft.fft2(images) * _ramp(sh, qy, qx)).real.mean(0)
    both = np.concatenate([images.mean(0).cpu().numpy(), aligned.cpu().numpy()], axis=1)
    lo_, hi_ = np.percentile(both, [0.5, 99.5])
    ax[1, 3].imshow(both, cmap="gray", vmin=lo_, vmax=hi_)
    ax[1, 3].set_title("vBF sum: unshifted | geometry shifts")
    for a in (ax[0, 0], ax[1, 3], ax[0, 4]):
        a.set_xticks([])
        a.set_yticks([])

    v = cal.verdict or {"valid": True, "reasons": [], "warnings": []}
    text = ["VALID" if v["valid"] else "NOT VALID"] + [f"✗ {x}" for x in v["reasons"]] + \
        [f"! {x}" for x in v["warnings"]]
    import textwrap
    ax[1, 4].text(0, 1, "\n".join(textwrap.fill(t, 60) for t in text), va="top", ha="left",
                  fontsize=9, transform=ax[1, 4].transAxes,
                  color="k" if v["valid"] else "tab:red")
    ax[1, 4].set_axis_off()
    fig.suptitle(f"C10 {g['c10']:.0f} Å (shift fit; settings' defocus {cal.c10:.0f} Å), "
                 f"θ {g['rotation_deg']:.2f}°, "
                 f"{'flipped' if g['flip_cols'] else 'unflipped'} columns, C12 {g['c12']:.0f} Å  "
                 f"|  diagnostic: C30 {ho['c30'] / 1e4:.2f} µm")
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


# ── outputs ────────────────────────────────────────────────────────────────────

def settings_blocks(cal: Calibration) -> dict:
    """The `scan:` and `parallax:` blocks of the pipeline YAML; `enabled` only for a valid fit."""
    par = cal.settings()
    par["enabled"] = bool(cal.verdict.get("valid", True))
    return {"scan": {"height": int(cal.scan[0]), "width": int(cal.scan[1])}, "parallax": par}


def _yaml_header(cal: Calibration, recording: Path) -> str:
    v = cal.verdict
    g, sig = cal.geometry, cal.sigma
    lines = [f"Parallax calibration of {recording.name} (live4d.parallax.tools.calibrate).",
             f"Verdict: {'VALID' if v.get('valid', True) else 'NOT VALID (enabled: false)'}"]
    lines += [f"  x {r}" for r in v.get("reasons", [])]
    lines += [f"  ! {w}" for w in v.get("warnings", [])]
    lines += [f"Measured: C10 {g['c10']:.1f} ± {sig.get('c10', 0):.1f} A, rotation "
              f"{g['rotation_deg']:.3f} ± {sig.get('rotation_deg', 0):.3f} deg, C12 "
              f"{g['c12']:.1f} ± {sig.get('c12', 0):.1f} A at {g['phi12_deg']:.1f} deg, rms "
              f"{cal.shift_rms_px:.3f} scan px.",
              "defocus/c12/phi12 are targets: tune the microscope to them with the live image.",
              "rotation, flip_cols and center hold for this camera length, binning and scan "
              "rotation."]
    return "".join(f"# {x}\n" for x in lines)


def merge_template(template: Path, blocks: dict) -> dict:
    """The template pipeline YAML with `scan` replaced and the `parallax` keys measured set (its
    other parallax keys kept)."""
    import yaml

    base = yaml.safe_load(template.read_text()) or {}
    base["scan"] = {**(base.get("scan") or {}), **blocks["scan"]}
    base["parallax"] = {**(base.get("parallax") or {}), **blocks["parallax"]}
    return base


def write_outputs(cal: Calibration, out: Path, recording: Path, meta: dict,
                  template: Path | None = None, scan_source: str = "") -> list[Path]:
    import yaml

    from live4d.config import load_config

    out.mkdir(parents=True, exist_ok=True)
    blocks = settings_blocks(cal)
    written = []
    path = out / "calibration.yaml"
    path.write_text(_yaml_header(cal, recording) + yaml.safe_dump(blocks, sort_keys=False))
    load_config(path)                                       # the block validates as settings
    written.append(path)
    data = asdict(cal)
    data.update(recording=str(recording), start=meta, scan_source=scan_source,
                depth_of_field=cal.depth_of_field, settings=blocks)
    path = out / "calibration.json"
    path.write_text(json.dumps(data, indent=2, default=str))
    written.append(path)
    try:
        plot(cal, out / "calibration.png")
        written.append(out / "calibration.png")
    except ImportError:
        print("[calibrate] matplotlib not installed: no plot", flush=True)
    if template is not None:
        if blocks["parallax"]["enabled"]:
            path = out / "pipeline.yaml"
            path.write_text(_yaml_header(cal, recording) + f"# Merged into {template}.\n"
                            + yaml.safe_dump(merge_template(template, blocks), sort_keys=False))
            load_config(path)
            written.append(path)
        else:
            print("[calibrate] not valid: no pipeline.yaml written", flush=True)
    return written


# ── command line ───────────────────────────────────────────────────────────────

def add_calibration_args(p: argparse.ArgumentParser) -> None:
    """The acquisition values and calibration options (shared with `tools/commission.py`)."""
    req = p.add_argument_group("acquisition values (required: the data cannot tell them)")
    req.add_argument("--energy", type=float, required=True, metavar="EV", help="Beam energy (eV).")
    req.add_argument("--semiangle", type=float, required=True, metavar="MRAD",
                     help="Probe convergence semiangle (mrad).")
    req.add_argument("--scan-sampling", type=float, required=True, metavar="ANG",
                     help="Scan step (Å).")
    opt = p.add_argument_group("optional acquisition values")
    opt.add_argument("--angular-sampling", type=float, default=None, metavar="MRAD_PX",
                     help="Detector angular sampling of the recorded mode (mrad/px). Default: the "
                          "semiangle over the fitted disk radius. C10 and C12 scale with it.")
    opt.add_argument("--scan", type=int, nargs=2, default=None, metavar=("NY", "NX"),
                     help="Scan grid. Default: START's header_appendix, else a square raster of "
                          "the frames.")
    opt.add_argument("--rotation-prior", type=float, default=None, metavar="DEG",
                     help="Report the twin solution whose rotation is nearest this. Default: the "
                          "twin with |rotation| <= 90°.")
    opt.add_argument("--flip-cols", choices=("measure", "on", "off"), default="measure",
                     help="The detector's handedness: measured from the shifts, or fixed.")
    fit = p.add_argument_group("fit options")
    fit.add_argument("--group", type=int, default=None, metavar="PX",
                     help="Edge of the square groups of bright-field pixels (default: about 256 "
                          "groups).")
    fit.add_argument("--mean-every", type=int, default=8, metavar="K",
                     help="Average every K-th frame for the mean diffraction pattern.")
    fit.add_argument("--lowpass", type=float, default=None, metavar="Q",
                     help="Highest spatial frequency (1/Å) the shifts are measured from. Default: "
                          "15%% of the disk radius in 1/Å, at most the scan's Nyquist frequency.")
    fit.add_argument("--max-iterations", type=int, default=30, help="Shift iterations, at most.")
    fit.add_argument("--bootstrap", type=int, default=200, metavar="N",
                     help="Resamples for the standard errors.")
    fit.add_argument("--no-loss", dest="loss", action="store_false",
                     help="Skip the variance-loss check (and its verdict test).")
    fit.add_argument("--descan-block", type=int, default=None, metavar="N",
                     help="Scan positions per block edge for the descan map (default: 1/16 of "
                          "the scan).")
    fit.add_argument("--refine-lattice", action="store_true",
                     help="Also refine C10 on the lattice beyond the scan's Nyquist frequency "
                          "(opt-in: on a dynamical or busy specimen it can lock onto a narrow "
                          "spike; check the plot).")
    fit.add_argument("--refine-band", type=float, nargs=2, default=None, metavar=("QMIN", "QMAX"),
                     help="With --refine-lattice: the band (1/Å) searched for lattice spots.")
    fit.add_argument("--refine-span", type=float, default=None, metavar="ANG",
                     help="With --refine-lattice: search C10 within ± this of the shift fit.")
    fit.add_argument("--device", default=None,
                     help="Torch device (default: cuda when available, else cpu).")


def build_parser() -> argparse.ArgumentParser:
    """The command-line interface (also rendered into docs/CLI.md)."""
    p = argparse.ArgumentParser(
        prog="python -m live4d.parallax.tools.calibrate", description=__doc__.splitlines()[0],
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("recording", type=Path,
                   help="A recorded scan: .dstream (tools/record_dstream.py) or a .npy of frames "
                        "(..., H, W) in raster order.")
    add_calibration_args(p)
    p.add_argument("--out", type=Path, default=None, metavar="DIR",
                   help="Output folder. Default: <recording>_calibration next to the recording.")
    p.add_argument("--template", type=Path, default=None, metavar="YAML",
                   help="A pipeline YAML to merge the result into (written as pipeline.yaml).")
    return p


def _device(name: str | None) -> str:
    if name:
        return name
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def run(recording: Path, args: argparse.Namespace, out: Path, log=print) -> Calibration:
    """Calibrate `recording` with the parsed `add_calibration_args` options; write into `out`."""
    import yaml
    meta = recording_metadata(recording)
    for line in describe_start(meta):
        log(f"[calibrate] START: {line}")
    energy = meta.get("incident_energy")
    if energy and abs(energy - args.energy) > 0.01 * args.energy:
        log(f"[calibrate] WARNING: --energy {args.energy:g} eV, but the detector was set to "
            f"{energy:g} eV (START incident_energy; the detector's own setting, not the beam's)")
    scan, scan_source = resolve_scan(args.scan, meta)
    log(f"[calibrate] scan {scan[0]}x{scan[1]} from {scan_source}")
    if args.refine_lattice:
        log("[calibrate] --refine-lattice: check its curve in calibration.png before trusting it")
    flip = {"measure": None, "on": True, "off": False}[args.flip_cols]
    rotation_prior = args.rotation_prior
    if rotation_prior is None and args.template is not None:
        template = yaml.safe_load(args.template.read_text()) or {}
        rotation_prior = (template.get("parallax") or {}).get("rotation_prior")
    cal = calibrate(file_batches(recording), scan, args.energy, args.semiangle,
                    args.angular_sampling, args.scan_sampling,
                    rotation_prior=rotation_prior, flip_cols=flip, group=args.group,
                    mean_every=args.mean_every, lowpass=args.lowpass,
                    max_iterations=args.max_iterations, loss=args.loss, bootstrap=args.bootstrap,
                    refine=args.refine_lattice,
                    refine_band=tuple(args.refine_band) if args.refine_band else None,
                    refine_span=args.refine_span, descan_block=args.descan_block,
                    device=_device(args.device), log=log)
    for line in report(cal):
        log(line)
    written = write_outputs(cal, out, recording, meta, args.template, scan_source)
    log(f"[calibrate] wrote {', '.join(str(p) for p in written)}")
    return cal


def main(argv: list[str] | None = None) -> Calibration:
    from live4d.algorithms.parallax.config import join_negative_floats

    args = build_parser().parse_args(join_negative_floats(sys.argv[1:] if argv is None else argv))
    out = args.out or args.recording.with_name(args.recording.stem + "_calibration")
    return run(args.recording, args, out, log=lambda s: print(s, flush=True))


if __name__ == "__main__":
    sys.exit(0 if main().verdict["valid"] else 2)
