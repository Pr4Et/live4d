"""The `.dstream` capture-file format: a raw DECTRIS ZMQ stream recorded verbatim to disk.

Layout: 8-byte magic `DSTREAM1`, then a sequence of length-prefixed records
`[uint32 little-endian length][raw message bytes]`. The first record is the `start` message and
the last is `end`; the image records in between are the raw CBOR messages the DCU sent (their
bslz4 pixel payload is never touched here). Streaming on both write (constant memory) and read
(`iter_records`), so a multi-GB capture is no problem.

This is deliberately small and dependency-light: the byte-level helpers need nothing, and only the
envelope peek needs `cbor2`. `tools/replay_to_zmq.py` reads captures with it; `tools/make_dstream.py`
writes them.

    python -m live4d.parallax.tools.dstream info examples/data/sample.dstream
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


# The record format itself lives in the package (the pure-Python ingest reads captures directly);
# re-exported here so `tools.*` and existing imports keep working.
from live4d.parallax.ingest.dstream import (  # noqa: E402,F401
    MAGIC,
    is_dstream,
    iter_records,
    write_magic,
    write_record,
)


def scan_index(path):
    """Return `(n_records, first_raw, last_raw)`, seeking past the payloads in between so this
    stays cheap even on a multi-GB file."""
    with open(path, "rb") as fh:
        if fh.read(len(MAGIC)) != MAGIC:
            raise ValueError(f"{path}: not a DSTREAM capture (bad magic).")
        n = 0
        first = None
        last_pos = last_len = None
        while True:
            header = fh.read(4)
            if len(header) < 4:
                break
            length = int.from_bytes(header, "little")
            pos = fh.tell()
            if n == 0:
                first = fh.read(length)
            else:
                last_pos, last_len = pos, length
                fh.seek(length, 1)  # skip the payload; we only need first + last
            n += 1
        if last_pos is not None:
            fh.seek(last_pos)
            last = fh.read(last_len)
        else:
            last = first  # only one record
        return n, first, last


def envelope_type(raw: bytes):
    """The message 'type' ('start'/'image'/'end') without decompressing the image payload.

    Decoding with no tag_hook leaves the bslz4 blob (CBOR tag 56500) as an inert `CBORTag`, so the
    small envelope fields are read for free. Requires `cbor2`.
    """
    import cbor2
    try:
        msg = cbor2.loads(raw)
    except Exception:
        return None
    return msg.get("type") if hasattr(msg, "get") else None


# START fields that describe the acquisition (the pixel mask and lookup tables are left out)
START_FIELDS = ("series_id", "series_unique_id", "arm_date", "detector_description",
                "detector_serial_number", "image_size_y", "image_size_x", "image_dtype",
                "number_of_images", "frame_time", "count_time", "incident_energy",
                "saturation_value", "countrate_correction_enabled", "flatfield_enabled",
                "pixel_mask_enabled", "virtual_pixel_interpolation_enabled", "header_appendix")


def start_metadata(raw: bytes) -> dict:
    """The acquisition fields (`START_FIELDS`) of a Stream2 START message, JSON-ready. A
    `header_appendix` is kept as sent: Live4D reads only a map (docs/header_appendix.md)."""
    import datetime

    import cbor2

    msg = cbor2.loads(raw)
    if isinstance(msg, cbor2.CBORTag):
        msg = msg.value
    if not hasattr(msg, "get") or msg.get("type") != "start":
        raise ValueError("not a START message")
    out = {}
    for key in START_FIELDS:
        if key not in msg:
            continue
        v = msg[key]
        if isinstance(v, datetime.datetime):
            v = v.isoformat()
        elif isinstance(v, tuple):
            v = list(v)
        elif isinstance(v, bytes):
            v = v.decode(errors="replace")
        out[key] = v
    return out


def recording_start(path) -> dict:
    """`start_metadata` of a capture's first record."""
    for raw in iter_records(path):
        return start_metadata(raw)
    raise ValueError(f"{path}: empty capture")


def start_scan(meta: dict) -> tuple[int, int] | None:
    """(rows, cols) of the scan from START's header_appendix (`scan_height`, `scan_width`), as
    the live ingest reads it; None without one."""
    app = meta.get("header_appendix")
    if isinstance(app, dict) and "scan_height" in app and "scan_width" in app:
        return int(app["scan_height"]), int(app["scan_width"])
    return None


def describe_start(meta: dict) -> list[str]:
    """A readable summary of `start_metadata`."""
    ny, nx = meta.get("image_size_y"), meta.get("image_size_x")
    det = meta.get("detector_description", "detector")
    binned = " (2×2 binned)" if "ARINA" in str(det).upper() and (ny, nx) == (96, 96) else ""
    lines = [f"{det} {meta.get('detector_serial_number', '')}".strip()
             + f": {ny}×{nx} {meta.get('image_dtype', '?')} images{binned}, "
             f"{meta.get('number_of_images', '?')} per series"]
    ft, ct = meta.get("frame_time"), meta.get("count_time")
    if ft:
        lines.append(f"frame time {ft * 1e6:.2f} µs ({1e-3 / ft:.1f} kHz), count time "
                     f"{(ct or 0) * 1e6:.2f} µs")
    if meta.get("incident_energy"):
        lines.append(f"incident energy (as set on the detector) {meta['incident_energy']:g} eV")
    flags = [k.replace("_enabled", "").replace("_", " ") for k in
             ("countrate_correction_enabled", "flatfield_enabled", "pixel_mask_enabled",
              "virtual_pixel_interpolation_enabled") if meta.get(k)]
    if flags:
        lines.append("enabled: " + ", ".join(flags))
    scan = start_scan(meta)
    app = meta.get("header_appendix")
    if scan:
        lines.append(f"scan {scan[0]}×{scan[1]} (header_appendix)")
    elif isinstance(app, str):
        lines.append("header_appendix is a string, which Live4D ignores: send a map")
    else:
        lines.append("no scan size in header_appendix")
    return lines


def info(path) -> None:
    """Print a one-line summary of a capture."""
    path = Path(path)
    size_mb = path.stat().st_size / 1e6
    n, first, last = scan_index(path)
    print(f"{path.name}: DSTREAM, {n:,} records (~{max(n - 2, 0):,} frames), "
          f"first={envelope_type(first)!r}, last={envelope_type(last)!r}, {size_mb:,.1f} MB")
    if envelope_type(first) == "start":
        for line in describe_start(start_metadata(first)):
            print(f"  {line}")


def build_parser() -> argparse.ArgumentParser:
    """The command-line interface (also rendered into docs/CLI.md)."""
    p = argparse.ArgumentParser(
        prog="python -m live4d.parallax.tools.dstream", description="Inspect a .dstream capture.")
    sub = p.add_subparsers(dest="cmd", required=True)
    ic = sub.add_parser("info", help="print a summary of a capture file")
    ic.add_argument("file", help="The .dstream capture.")
    return p


def main() -> None:
    p = build_parser()
    args = p.parse_args()
    if args.cmd == "info":
        info(args.file)


if __name__ == "__main__":
    main()
