"""Measure the parallax geometry of a recorded scan, written out as legacy `run.py` flags (the
compatibility CLI; `live4d.parallax.tools.calibrate` writes the YAML settings instead).

    python -m live4d.parallax.tools.calibrate_parallax scan.dstream --scan 256 256 --energy 200000 \
        --semiangle 30 --angular-sampling 1.066 --scan-sampling 1.9766 --rotation-prior 3.75 \
        --out out/scan_cal

The numerics live in `live4d.algorithms.parallax.calibration` (its docstring describes the
method). This tool keeps its earlier behaviour: the angular sampling is required, and C10 is
refined on the lattice unless `--no-refine` (that refinement can lock onto narrow spikes; the new
tool makes it opt-in).
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from live4d.algorithms.parallax.calibration import (  # noqa: F401  (re-exported)
    Batches,
    Calibration,
    Disk,
    Groups,
    _disk_mask,
    _freqs,
    _ramp,
    _rot,
    _wrap_deg,
    array_batches,
    bf_groups,
    bootstrap_sigma,
    bright_field_values,
    calibrate,
    decompose,
    descan,
    engine_geometry,
    fit_disk,
    fit_geometry,
    fit_shifts,
    higher_orders,
    inliers,
    loss_scan,
    mean_pattern,
    measure_shifts,
    model_shifts,
    normalized,
    refine_c10,
    scan_images,
    shift_matrix,
    variance_loss,
    vbf_stack,
    verdict,
)


# The recording reader, the report and the plot are the new tool's.
from live4d.parallax.tools.calibrate import file_batches, plot, report  # noqa: E402,F401


def build_parser() -> argparse.ArgumentParser:
    """The command-line interface (also rendered into docs/CLI.md)."""
    p = argparse.ArgumentParser(
        prog="python -m live4d.parallax.tools.calibrate_parallax", description=__doc__.splitlines()[0],
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("recording", type=Path,
                   help="A recorded scan: .dstream (tools/record_stream.py) or a .npy of frames "
                        "(..., H, W) in raster order.")
    req = p.add_argument_group("acquisition values (required, no defaults)")
    req.add_argument("--scan", type=int, nargs=2, required=True, metavar=("NY", "NX"),
                     help="Scan grid.")
    req.add_argument("--energy", type=float, required=True, metavar="EV", help="Beam energy (eV).")
    req.add_argument("--semiangle", type=float, required=True, metavar="MRAD",
                     help="Probe convergence semiangle (mrad).")
    req.add_argument("--angular-sampling", type=float, required=True, metavar="MRAD_PX",
                     help="Detector angular sampling of the recorded mode (mrad/px); scales the "
                          "measured C10 and C12.")
    req.add_argument("--scan-sampling", type=float, required=True, metavar="ANG",
                     help="Scan step (Å).")
    p.add_argument("--rotation-prior", type=float, default=None, metavar="DEG",
                   help="Report the twin solution whose rotation is nearest this (e.g. the "
                        "rotation used live). Default: the twin with |rotation| <= 90°.")
    p.add_argument("--group", type=int, default=None, metavar="PX",
                   help="Edge of the square groups of bright-field pixels whose vBF images are "
                        "aligned (default: about 256 groups).")
    p.add_argument("--mean-every", type=int, default=8, metavar="K",
                   help="Average every K-th frame for the mean diffraction pattern.")
    p.add_argument("--lowpass", type=float, default=None, metavar="Q",
                   help="Highest spatial frequency (1/Å) the shifts are measured from; pixels "
                        "within lowpass / Δk of the disk edge are not fitted. Default: 15%% of the "
                        "disk radius in 1/Å, at most the scan's Nyquist frequency.")
    p.add_argument("--tol", type=float, default=0.01, metavar="PX",
                   help="Stop the shift iterations when no shift changes by more than this.")
    p.add_argument("--max-iterations", type=int, default=30,
                   help="At most this many shift iterations.")
    p.add_argument("--no-loss", dest="loss", action="store_false",
                   help="Skip the variance-loss check along C10, rotation and handedness.")
    p.add_argument("--no-refine", dest="refine", action="store_false",
                   help="Keep the shift fit's C10 in --defocus: skip the refinement on the "
                        "lattice (the C10 that sharpens a particle's lattice rather than its "
                        "support film).")
    p.add_argument("--refine-band", type=float, nargs=2, default=None, metavar=("QMIN", "QMAX"),
                   help="Spatial frequencies (1/Å) where the refinement looks for lattice spots. "
                        "Default: "
                        "from the scan's Nyquist frequency to 0.95× the scan frequency (what only "
                        "upsampling recovers); e.g. a band about a lattice's reflections.")
    p.add_argument("--refine-span", type=float, default=None, metavar="ANG",
                   help="The refinement searches C10 within ± this of the shift fit (Å). "
                        "Default: half the fitted |C10|, at least 10 depths of field.")
    p.add_argument("--device", default="cpu",
                   help="Torch device for the cross-correlations, the loss and the refinement.")
    p.add_argument("--out", type=Path, default=None, metavar="PREFIX",
                   help="Write <prefix>.flags (run.py flags), <prefix>.json (all results) and "
                        "<prefix>.png (diagnostics, needs matplotlib).")
    return p


def main(argv: list[str] | None = None) -> Calibration:
    from live4d.algorithms.parallax.config import join_negative_floats

    args = build_parser().parse_args(join_negative_floats(sys.argv[1:] if argv is None else argv))
    batches = file_batches(args.recording)
    cal = calibrate(batches, tuple(args.scan), args.energy, args.semiangle,
                    args.angular_sampling, args.scan_sampling,
                    rotation_prior=args.rotation_prior, group=args.group,
                    mean_every=args.mean_every, lowpass=args.lowpass, tol=args.tol,
                    max_iterations=args.max_iterations, loss=args.loss, refine=args.refine,
                    refine_band=tuple(args.refine_band) if args.refine_band else None,
                    refine_span=args.refine_span, device=args.device)
    for line in report(cal):
        print(line, flush=True)
    flags = " ".join(cal.flags())
    print(f"[calibrate] run.py flags: {flags}", flush=True)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.with_suffix(".flags").write_text(flags + "\n")
        out = asdict(cal)
        out.update(recording=str(args.recording), flags=cal.flags(),
                   depth_of_field=cal.depth_of_field)
        args.out.with_suffix(".json").write_text(json.dumps(out, indent=2))
        try:
            plot(cal, args.out.with_suffix(".png"))
        except ImportError:
            print("[calibrate] matplotlib not installed: no plot", flush=True)
        print(f"[calibrate] wrote {args.out}.flags / .json / .png", flush=True)
    return cal


if __name__ == "__main__":
    main()
