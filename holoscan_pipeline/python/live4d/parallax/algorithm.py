"""ParallaxAlgorithm — wire parallax / tcBF into the generic runner.

This is the whole "how to add a method" story in one file: declare the CLI flags that shape the
geometry, build the accumulator from them, and save the result. The runner (`live4d.parallax.offline`) and the
ingest graph never mention parallax — they see only the `Algorithm` / `Accumulator` contracts.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np

from live4d.algorithms.base import Accumulator, Algorithm
from live4d.algorithms.parallax.config import (
    add_readout_args,
    add_tuning_args,
    config_from_args,
    join_negative_floats,
    missing_acquisition_args,
    readout_from_args,
    resolve_sync,
)
from live4d.algorithms.parallax.engine import (
    ParallaxAccumulator,
    preprocess_geometry,
)


class ParallaxAlgorithm(Algorithm):
    name = "parallax"

    def add_cli_args(self, parser: argparse.ArgumentParser) -> None:
        # Geometry presets first, then the shared physics/tuning knobs.
        g = parser.add_argument_group("parallax geometry and target aberrations")
        g.add_argument(
            "--detector", type=int, nargs=2, default=None, metavar=("HY", "HX"),
            help="Detector geometry (default: config, 192x192; --binned preset: 96x96). Changing "
                 "the detector changes the BF disk — set --angular-sampling to match the mode.")
        g.add_argument(
            "--binned", action="store_true",
            help="ARINA 2×2-binned preset: 96×96 detector (give --angular-sampling of the "
                 "binned mode).")
        add_tuning_args(g)        # --defocus/--rotation/--upsampling/physics/--scan/--center
        f = parser.add_argument_group("parallax frame processing (per frame, as frames arrive)")
        f.add_argument(
            "--subtract-frame-mean", action="store_true",
            help="Subtract each frame's mean over its bright-field pixels before it is added in "
                 "(as the reference implementation does). This removes the amplitude contrast "
                 "(mass-thickness, diffraction) over regions larger than about the probe, and the "
                 "frame-to-frame changes in beam intensity. Default: off, the mean is kept.")
        add_readout_args(parser)  # --no-phase-flip/--no-dc-correct/--normalize/filters
        o = parser.add_argument_group(
            "optimum bright field (OBF direct ptychography, beside parallax; --accumulate latest)")
        o.add_argument(
            "--precompute-obf-weights", action="store_true",
            help="Build OBF's weights (its Gram: they depend on the probe, the bright-field "
                 "pixels, the rotation and the output grid, not on the data) from the start and "
                 "again after every retune, a step at a time beside the frames, so that choosing "
                 "OBF in the viewer's channel list needs only a sweep of the frames held. The "
                 "viewer's 'OBF weights' checkbox.")
        o.add_argument(
            "--compute-obf", action="store_true",
            help="Reconstruct OBF from the start, as choosing it in the viewer's channel list "
                 "does: the live channel `obf` and parallax_obf.npy, on the parallax output "
                 "grid, for a run without a viewer. It follows the frames the store holds within "
                 "--obf-share of the branch's time; slower than the frames, it lags and shows "
                 "each position's newest frame.")
        o.add_argument(
            "--obf-share", type=float, default=0.4, metavar="F",
            help="The share of the parallax branch's time OBF may take, on its stream: after each "
                 "batch, this fraction of the time since the previous one (0.5-50 ms), saved up "
                 "into steps of 8 ms, and of the live tick's period once no batch comes. Live, the "
                 "share shrinks while the branch is busy. OBF keeps up with the frames when its "
                 "rate times this share exceeds the frame rate.")

        a = parser.add_argument_group(
            "live aberration fitting (autotune, beside parallax; --accumulate latest)")
        a.add_argument(
            "--autotune", choices=("off", "measure", "follow"), default="off",
            help="Fit C10, C12/phi12 and the rotation to the shifts between the virtual bright-"
                 "field images of the frames held, every --autotune-every seconds. measure: show "
                 "the fit (± its error) beside the viewer's sliders; follow: also apply a valid "
                 "fit that moved past a threshold, as moving the sliders would (moving one by "
                 "hand drops back to measure). The viewer's 'fit aberrations' and 'apply fit' "
                 "switches.")
        a.add_argument(
            "--autotune-params", nargs="+", choices=("c10", "c12", "rotation"),
            default=["c10", "c12", "rotation"], metavar="P",
            help="What follow mode applies: c10, c12 (C12 with phi12) and/or rotation.")
        a.add_argument(
            "--autotune-share", type=float, default=0.25, metavar="F",
            help="The share of the parallax branch's time the fit may take, as --obf-share.")
        a.add_argument(
            "--autotune-every", type=float, default=2.0, metavar="S",
            help="Seconds between the starts of two fits.")
        a.add_argument(
            "--autotune-rows", type=int, default=0, metavar="N",
            help="Fit the N most recently written scan rows (0: the whole field); fewer rows "
                 "follow the microscope faster.")

    def preprocess_argv(self, argv: list[str]) -> list[str]:
        # `--defocus -1.5e4` etc.: scientific-notation negatives read as flags otherwise.
        return join_negative_floats(argv)

    def check_args(self, args: argparse.Namespace) -> list[str]:
        problems = missing_acquisition_args(args)
        for flag in ("compute_obf", "precompute_obf_weights"):
            if getattr(args, flag, False) and getattr(args, "accumulate", "scan") != "latest":
                problems.append(f"--{flag.replace('_', '-')} needs --accumulate latest (OBF "
                                f"follows the frames its store holds)")
        if getattr(args, "autotune", "off") != "off" and \
                getattr(args, "accumulate", "scan") != "latest":
            problems.append("--autotune needs --accumulate latest (it fits the frames its store "
                            "holds)")
        return problems

    @staticmethod
    def _geometry(args: argparse.Namespace):
        cfg = config_from_args(args)   # incl. --detector / --binned / --detector-layout
        return cfg, preprocess_geometry(
            det_shape=cfg.detector_shape, scan_shape=cfg.scan_shape,
            scan_sampling=cfg.scan_sampling, energy=cfg.energy,
            semiangle_cutoff=cfg.semiangle_cutoff, angular_sampling=cfg.angular_sampling,
            aberration_coefs=cfg.aberration_coefs, rotation_angle=cfg.rotation_angle,
            upsampling_factor=cfg.upsampling_factor, probe_center=cfg.probe_center,
            flip_cols=cfg.flip_cols,
        )

    def build(self, args: argparse.Namespace) -> Accumulator:
        resolve_sync(args)
        cfg, geo = self._geometry(args)

        rot_deg = 0.0 if cfg.rotation_angle is None else float(np.rad2deg(cfg.rotation_angle))
        center_str = ("frame center" if cfg.probe_center is None
                      else f"({cfg.probe_center[0]:.4g}, {cfg.probe_center[1]:.4g})")
        print(f"[parallax] BF pixels = {geo.n_bf}, "
              f"C10 = {cfg.aberration_coefs.get('C10', 0.0):.4g} Å, rotation = {rot_deg:.4g}°, "
              f"max |shift| = {int(np.abs(geo.shifts).max())} px, upsampling = {geo.upsampling_factor:g} "
              f"({geo.upsampled_scan_gpts[0]}x{geo.upsampled_scan_gpts[1]}), "
              f"angular sampling = {cfg.angular_sampling[0]:.4g} mrad/px, disk center = {center_str}"
              f"{', columns flipped' if cfg.flip_cols else ''}, frame mean "
              f"{'subtracted' if getattr(args, 'subtract_frame_mean', False) else 'kept'}",
              flush=True)
        radius = cfg.semiangle_cutoff / cfg.angular_sampling[0]
        print(f"[parallax] BF disk radius = {radius:.3g} px (semiangle {cfg.semiangle_cutoff:g} mrad"
              f" / {cfg.angular_sampling[0]:g} mrad/px): compare with the disk on a frame",
              flush=True)
        if geo.n_clipped:
            print(f"[parallax] WARNING: {geo.n_clipped} of {geo.n_clipped + geo.n_bf} BF-disk "
                  f"pixels fall outside the {cfg.detector_shape[0]}x{cfg.detector_shape[1]} frame "
                  f"and are left out. Check --center, --semiangle and --angular-sampling.",
                  flush=True)

        mode = getattr(args, "accumulate", "scan")
        acc = ParallaxAccumulator(geo, device=getattr(args, "device", None),
                                  readout=readout_from_args(args),
                                  accumulate="all" if mode == "scan" else mode,
                                  wrap_ids=mode != "scan",
                                  subtract_frame_mean=getattr(args, "subtract_frame_mean", False),
                                  track_passes=bool(getattr(args, "save_passes", False)),
                                  pass_average=getattr(args, "pass_average", 1.0),
                                  render_bin=getattr(args, "render_bin", 1))
        if mode == "latest":
            itemsize = 4 if getattr(args, "dtype", "uint16") == "uint32" else 2
            print(f"[parallax] accumulate=latest: keeping the newest frame per scan position "
                  f"(~{acc.store_bytes(itemsize) / 1e6:,.0f} MB on {acc.device}; the Python "
                  f"ingest stores 32-bit)", flush=True)
            if getattr(args, "autotune", "off") != "off":
                self._attach_autotune(acc, args)
            if getattr(args, "compute_obf", False) or \
                    getattr(args, "precompute_obf_weights", False):
                self._attach_obf(acc, args, itemsize=itemsize)
        elif mode in ("reset", "swap"):
            avg = getattr(args, "pass_average", 1.0)
            print(f"[parallax] accumulate={mode}: a fresh image per pass, the last completed pass "
                  f"kept" + (f", blended with weight {avg:g}" if mode == "swap" and avg < 1 else "")
                  + f" (~{2 * acc.out.numel() * 4 / 1e6:,.0f} MB on {acc.device})", flush=True)
        return acc

    @staticmethod
    def _attach_obf(acc, args, itemsize: int = 2):
        """Attach OBF's tracker to a `latest` accumulator (`acc.obf`); the sink steps it."""
        from live4d.parallax.obf import ObfTracker     # torch-heavy, on demand
        on = bool(getattr(args, "compute_obf", False))
        tracker = ObfTracker(acc, enabled=on,
                             precompute=bool(getattr(args, "precompute_obf_weights", False)),
                             live_every=getattr(args, "live_every", 0.2))
        print("[parallax] OBF: " + ("reconstructed beside parallax from the frames the store "
                                    f"holds (with its own copy of them, "
                                    f"~{acc.store_bytes(itemsize) / 1e6:,.0f} MB more)" if on
                                    else "its weights are built beside parallax"), flush=True)
        return tracker

    #: the runtime's way of applying a fit like the viewer's requests (`ParallaxRuntime._apply_fit`)
    apply_fit = None

    def _attach_autotune(self, acc, args):
        """Attach the live fit to a `latest` accumulator (`acc.autotune`); the sink steps it."""
        from live4d.parallax.autotune import AutotuneTracker
        geo = acc.geometry
        offset = float(args.rotation) - math.degrees(geo.rotation_angle or 0.0)
        apply = self.apply_fit or (lambda changes: self.retune(
            acc, args, {**changes, "applied_by": "autotune"}))
        tracker = AutotuneTracker(acc, mode=args.autotune, params=tuple(args.autotune_params),
                                  every_s=args.autotune_every, rows=args.autotune_rows,
                                  apply=apply, rotation_offset_deg=offset)
        print(f"[parallax] autotune: {args.autotune}, fitting {tracker.plan.n_groups} groups of "
              f"{tracker.plan.size}x{tracker.plan.size} bright-field px every "
              f"{args.autotune_every:g} s" + (f" over the last {args.autotune_rows} rows"
                                               if args.autotune_rows else ""), flush=True)
        return tracker

    def _update_autotune(self, acc, args) -> None:
        """Bring the running accumulator's live fit in line with `args.autotune`."""
        if acc is None or getattr(acc, "accumulate", None) != "latest":
            return
        tracker = getattr(acc, "autotune", None)
        if tracker is None:
            if args.autotune != "off":
                self._attach_autotune(acc, args)
            return
        tracker.set_mode(args.autotune)

    def _update_obf(self, acc, args) -> None:
        """Bring the running accumulator's OBF in line with `args` (the switch and the channel)."""
        if acc is None or getattr(acc, "accumulate", None) != "latest":
            return
        on = bool(getattr(args, "compute_obf", False))
        weights = bool(getattr(args, "precompute_obf_weights", False))
        tracker = getattr(acc, "obf", None)
        if tracker is None:
            if on or weights:
                self._attach_obf(acc, args)
            return
        tracker.set_precompute(weights)
        tracker.set_enabled(on)

    def live_switches(self, args: argparse.Namespace, acc: Accumulator | None) -> list[dict]:
        latest = args.accumulate == "latest"
        mode = getattr(args, "autotune", "off")
        return [{"name": "obf_weights", "label": "OBF weights",
                 "value": bool(getattr(args, "precompute_obf_weights", False)),
                 "available": latest,
                 "title": "build OBF's weights (its Gram) beside parallax, and again after a "
                          "retune, so that choosing OBF in the channel list needs only a sweep "
                          "of the frames held (parallax.precompute_obf_weights)"},
                {"name": "autotune", "label": "fit aberrations", "value": mode != "off",
                 "available": latest,
                 "title": "fit C10, C12 and the rotation to the frames held every few seconds; "
                          "the fit (± its error) shows beside the sliders (parallax.autotune: "
                          "measure)"},
                {"name": "autotune_follow", "label": "apply fit", "value": mode == "follow",
                 "available": latest,
                 "title": "also apply a valid fit that moved past its threshold, as moving the "
                          "sliders would; moving a slider by hand turns this off "
                          "(parallax.autotune: follow)"}]

    def live_channels(self, args: argparse.Namespace, acc: Accumulator | None) -> list[dict]:
        return [{"name": "obf", "label": "OBF", "active": bool(getattr(args, "compute_obf", False)),
                 "available": args.accumulate == "latest"}]

    # ── live tuning: C10, the rotation, and C12 as Cartesian components (like stigmators) ──

    @staticmethod
    def _c12_ab(args) -> tuple[float, float]:
        c12, phi = float(args.c12 or 0.0), math.radians(float(args.phi12 or 0.0))
        return c12 * math.cos(2 * phi), c12 * math.sin(2 * phi)

    def live_params(self, args: argparse.Namespace) -> list[dict]:
        c10 = float(args.defocus)
        a, b = self._c12_ab(args)
        c12_span = max(100.0, 3 * math.hypot(a, b))
        return [
            {"name": "c10", "label": "C10", "unit": "Å", "value": c10, "step": 1,
             "span": max(300.0, 0.5 * abs(c10))},
            {"name": "rotation", "label": "rotation", "unit": "°", "value": float(args.rotation),
             "step": 0.05, "span": 10.0},
            {"name": "c12a", "label": "C12 a", "unit": "Å", "value": round(a, 3), "step": 1,
             "span": c12_span},
            {"name": "c12b", "label": "C12 b", "unit": "Å", "value": round(b, 3), "step": 1,
             "span": c12_span},
        ]

    def retune(self, acc: Accumulator, args: argparse.Namespace, values: dict) -> str:
        """C10 → --defocus, rotation → --rotation, (C12 a, C12 b) = C12 (cos 2φ12, sin 2φ12) →
        --c12 / --phi12; then re-shift the running accumulator (`set_geometry`, after which OBF's
        next steps rebuild its weights). "obf" starts or stops the OBF reconstruction
        (the channel), "obf_weights" its weights' precomputation (the switch). "autotune" and
        "autotune_follow" switch the live fit between off, measure and follow; values marked
        `applied_by: autotune` are the fit's own, any other geometry change drops follow back
        to measure."""
        unknown = set(values) - {"c10", "rotation", "c12a", "c12b", "obf", "obf_weights",
                                 "autotune", "autotune_follow", "applied_by"}
        if unknown:
            raise ValueError(f"not tunable: {', '.join(sorted(unknown))}")
        values = dict(values)
        notes = []
        by_fit = values.pop("applied_by", None) == "autotune"
        obf, weights = values.pop("obf", None), values.pop("obf_weights", None)
        fit, follow = values.pop("autotune", None), values.pop("autotune_follow", None)
        if (obf or weights) and args.accumulate != "latest":
            raise ValueError("OBF needs accumulate latest: it follows the frames the store holds")
        if (fit or follow) and args.accumulate != "latest":
            raise ValueError("autotune needs accumulate latest: it fits the frames the store holds")
        if obf is not None:
            args.compute_obf = bool(obf)
        if weights is not None:
            args.precompute_obf_weights = bool(weights)
        autotune = getattr(args, "autotune", "off")
        if fit is not None:
            autotune = ("follow" if autotune == "follow" else "measure") if fit else "off"
        if follow is not None:
            autotune = "follow" if follow else ("measure" if autotune != "off" else "off")
        if values and not by_fit and autotune == "follow" and follow is None:
            autotune = "measure"                       # a hand-set value: stop following
            notes.append("set by hand: autotune back to measure")
        changed = autotune != getattr(args, "autotune", "off")
        args.autotune = autotune
        if values:
            notes.append(("fit applied: " if by_fit else "")
                         + self._retune_geometry(acc, args, values))
        if changed:
            self._update_autotune(acc, args)
        if obf is not None or weights is not None:
            self._update_obf(acc, args)
        return "; ".join(notes)

    def _retune_geometry(self, acc: Accumulator, args: argparse.Namespace, values: dict) -> str:
        if "c10" in values:
            args.defocus = float(values["c10"])
        if "rotation" in values:
            args.rotation = float(values["rotation"])
        if "c12a" in values or "c12b" in values:
            a0, b0 = self._c12_ab(args)
            a, b = float(values.get("c12a", a0)), float(values.get("c12b", b0))
            args.c12 = math.hypot(a, b)
            args.phi12 = math.degrees(math.atan2(b, a)) / 2
        _, geo = self._geometry(args)
        return acc.set_geometry(geo) if acc is not None else "from the first frame"

    def tuned_flags(self, args: argparse.Namespace) -> list[str]:
        flags = [f"--defocus={float(args.defocus):.1f}", f"--rotation={float(args.rotation):.2f}"]
        if args.c12:
            flags += [f"--c12={float(args.c12):.1f}", f"--phi12={float(args.phi12 or 0.0):.1f}"]
        if getattr(args, "precompute_obf_weights", False):
            flags.append("--precompute-obf-weights")
        return flags

    # readout channel → saved file (the raw sum keeps its historical name)
    _FILES = {"raw": "parallax_recon.npy", "parallax": "parallax_corrected.npy",
              "phase_flipped": "parallax_phase_flipped.npy", "coverage": "parallax_coverage.npy",
              "obf": "parallax_obf.npy"}

    def save(self, acc: Accumulator, out_dir: Path, tag: str = "") -> None:
        """Save every readout channel; with a `tag` (continuous mode) also a numbered copy of each,
        so a session keeps all its scans while the plain names always hold the latest one.
        OBF's latest image is saved as it is (the runtime finishes it first at the end of a
        finite acquisition, `ObfTracker.finalize`)."""
        out_dir.mkdir(parents=True, exist_ok=True)
        tracker = getattr(acc, "obf", None)
        if tracker is not None and tracker.enabled:
            print(f"[obf] saving its latest image ({tracker.state}, "
                  f"{100 * tracker.coverage:.0f}% of the frames held covered)", flush=True)
        images = acc.images() if hasattr(acc, "images") else {"raw": acc.result()}
        names = []
        for channel, image in images.items():
            name = self._FILES.get(channel, f"parallax_{channel}.npy")
            np.save(out_dir / name, image)
            names.append(name)
            if tag:
                tagged = name.replace(".npy", f"_{tag}.npy")
                np.save(out_dir / tagged, image)
                names.append(tagged)
        np.save(out_dir / "parallax_shifts.npy", acc.geometry.shifts)   # parallax-specific extra
        print(f"[parallax] saved {' + '.join(names)} + parallax_shifts.npy to {out_dir}",
              flush=True)

    def save_pass(self, acc: Accumulator, out_dir: Path, k: int, dtype: str = "float32",
                  executor=None) -> None:
        """The readout channels of completed pass `k` → `<out_dir>/passes/parallax_<channel>_
        passNNNN.npy` (`parallax_corrected_…`, `parallax_phase_flipped_…`): a movie of the
        session, one frame per pass. The arrays are copied to the host here; the files are
        written by `executor` when given, off the hot path."""
        images = {k_: v.astype(dtype) for k_, v in acc.images().items() if k_ != "raw"}
        folder = out_dir / "passes"

        def write():
            folder.mkdir(parents=True, exist_ok=True)
            for channel, image in images.items():
                name = self._FILES.get(channel, f"parallax_{channel}.npy")
                np.save(folder / name.replace(".npy", f"_pass{k:04d}.npy"), image)
            print(f"[parallax] pass {k} saved to {folder}", flush=True)

        if executor is None:
            write()
        else:
            executor.submit(write)
