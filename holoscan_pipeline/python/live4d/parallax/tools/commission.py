"""Commission a microscope configuration: record one scan (or take a recording) and calibrate it.

    # record from the DCU (start this, then arm the detector and start the scan), then calibrate
    python -m live4d.parallax.tools.commission --session sessions/2026-12-01 \\
        --endpoint tcp://<DCU_IP>:31001 --energy 300000 --semiangle 25 --scan-sampling 1.5 \\
        --template holoscan_pipeline/config/basic_ingest.yaml

    # calibrate a recording made earlier
    python -m live4d.parallax.tools.commission --session sessions/2026-12-01 \\
        --source scan.dstream --energy 300000 --semiangle 25 --scan-sampling 1.5

`tools/record_dstream.py` followed by `tools/calibrate.py`, into one session folder:

    <session>/recordings/<name>.dstream    the scan, as the DCU sent it (with --endpoint)
    <session>/<name>/calibration.yaml      `scan:` and `parallax:` blocks for the pipeline YAML
    <session>/<name>/calibration.json/.png everything measured, and the diagnostics
    <session>/<name>/pipeline.yaml         with --template, for a valid fit
    <session>/<name>/commission.log        what was printed

Record at a defocus of a few hundred Å, over an aperiodic area (amorphous support, particles on a
film, a specimen edge), with the scan size, camera length and binning of the live runs to come.
Exit status 2: the fit is not valid (the log says why and what to record instead).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from live4d.parallax.tools import calibrate as calibrate_tool


def build_parser() -> argparse.ArgumentParser:
    """The command-line interface (also rendered into docs/CLI.md)."""
    p = argparse.ArgumentParser(
        prog="python -m live4d.parallax.tools.commission", description=__doc__.splitlines()[0],
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--session", type=Path, required=True, metavar="DIR",
                   help="Session folder (created if missing).")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--endpoint", default=None,
                     help="Record one series from this ZMQ endpoint (DCU: tcp://<dcu-ip>:31001). "
                          "Nothing else may read the stream meanwhile.")
    src.add_argument("--source", type=Path, default=None,
                     help="Calibrate this recording (.dstream or .npy) instead of recording.")
    p.add_argument("--name", default=None,
                   help="Name of this calibration. Default: the source's stem, or cal-<time>.")
    rec = p.add_argument_group("recording (with --endpoint)")
    rec.add_argument("--max-frames", type=int, default=None,
                     help="Stop after this many images (default: at the series' end).")
    rec.add_argument("--timeout", type=float, default=300.0, metavar="S",
                     help="Give up if no message arrives within this many seconds.")
    rec.add_argument("--idle-timeout", type=float, default=10.0, metavar="S",
                     help="Stop when the stream pauses this long after it started.")
    calibrate_tool.add_calibration_args(p)
    p.add_argument("--template", type=Path, default=None, metavar="YAML",
                   help="A pipeline YAML to merge the result into (written as pipeline.yaml).")
    return p


def main(argv: list[str] | None = None):
    from live4d.algorithms.parallax.config import join_negative_floats

    args = build_parser().parse_args(join_negative_floats(sys.argv[1:] if argv is None else argv))
    if args.template is not None:
        from live4d.config import load_config
        from live4d.parallax.settings import nearest_rotation_twin

        parallax = load_config(args.template).parallax
        commercial = parallax["ARINA_commercial"]
        if commercial is not None:
            expected_flip = "off" if commercial else "on"
            if args.flip_cols in ("on", "off") and args.flip_cols != expected_flip:
                raise ValueError("--flip-cols conflicts with template parallax.ARINA_commercial")
            args.flip_cols = expected_flip
        direction = parallax["ARINA_direction"]
        if direction is not None:
            target = 0.0 if direction == "left_to_column" else 180.0
            if args.rotation_prior is None:
                args.rotation_prior = target
            else:
                _, opposite_twin = nearest_rotation_twin(args.rotation_prior, target)
                if opposite_twin:
                    raise ValueError("--rotation-prior selects the twin opposite to template "
                                     "parallax.ARINA_direction")

    name = args.name or (args.source.stem if args.source else time.strftime("cal-%Y%m%d-%H%M%S"))
    out = args.session / name
    out.mkdir(parents=True, exist_ok=True)
    log_file = (out / "commission.log").open("a", encoding="utf-8")

    def log(line: str) -> None:
        print(line, flush=True)
        log_file.write(line + "\n")
        log_file.flush()

    try:
        source = args.source
        if source is None:
            from live4d.parallax.tools.record_dstream import record

            source = args.session / "recordings" / f"{name}.dstream"
            log(f"[commission] recording from {args.endpoint} into {source}: arm the detector and "
                f"start the scan (waiting up to {args.timeout:g} s)")
            n = record(args.endpoint, source, args.max_frames, idle_timeout_s=args.idle_timeout,
                       first_timeout_s=args.timeout, log=log)
            log(f"[commission] recorded {n} images")
            if n == 0:
                raise SystemExit("[commission] no images recorded")
        cal = calibrate_tool.run(source, args, out, log=log)
        if cal.verdict["valid"]:
            cfg = out / ("pipeline.yaml" if args.template else "calibration.yaml")
            log(f"[commission] done: {cfg} holds the settings. Replay offline with "
                f"`python -m live4d.parallax.offline --config <yaml> --source {source}`, or run "
                f"live with `python -m live4d --config <yaml>`.")
        else:
            log("[commission] the fit is not valid: see the reasons above")
        return cal
    finally:
        log_file.close()


if __name__ == "__main__":
    sys.exit(0 if main().verdict["valid"] else 2)
