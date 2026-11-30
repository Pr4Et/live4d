"""Parallax YAML settings; validation requires no GPU or PyTorch installation."""
import math

DEFAULTS = dict(
    enabled=False, energy=None, semiangle=None, angular_sampling=None, scan_sampling=None,
    defocus=None, rotation=None, center=None, c12=None, phi12=None, upsampling=1,
    flip_cols=False, detector_layout=None, subtract_frame_mean=False,
    ARINA_commercial=None, ARINA_direction=None,
    phase_flip=True, dc_correct=True, normalize=False, coverage=False,
    lowpass=None, highpass=None, butterworth_order=12, suppress_nyquist="auto", band_limit=False,
    accumulate="scan", pass_average=1.0, save_passes=False, save_passes_dtype="float32",
    out_dir="out", live_endpoint="", live_every=0.2, live_every_rows=0,
    viewer_port=0, viewer_host="127.0.0.1",
    compute_obf=False, precompute_obf_weights=False, obf_share=0.4,
    sync=None, render_bin=1, phase_flip_polarity="phase", phase_flip_keep_amplitude=None,
    autotune="off", autotune_params=("c10", "c12", "rotation"), autotune_share=0.25,
    autotune_every=2.0, autotune_rows=0)


def nearest_rotation_twin(rotation: float, target: float) -> tuple[float, bool]:
    """Return the equivalent angle nearest `target` and whether the 180° twin was selected."""
    other = (rotation + 360.0) % 360.0 - 180.0

    def distance(angle):
        return abs((angle - target + 180.0) % 360.0 - 180.0)

    return (other, True) if distance(other) < distance(rotation) else (rotation, False)


def validate(settings):
    if not isinstance(settings, dict) or set(settings) - DEFAULTS.keys():
        raise ValueError("Invalid parallax settings")
    values = DEFAULTS | settings
    commercial = values["ARINA_commercial"]
    if commercial is not None and type(commercial) is not bool:
        raise ValueError("parallax.ARINA_commercial must be true or false")
    direction = values["ARINA_direction"]
    if direction not in (None, "left_to_column", "right_to_column"):
        raise ValueError("parallax.ARINA_direction must be left_to_column or right_to_column")
    if commercial is not None:
        mapped_flip = not commercial
        if ("flip_cols" in settings and type(settings["flip_cols"]) is bool
                and settings["flip_cols"] != mapped_flip):
            raise ValueError("parallax.flip_cols conflicts with parallax.ARINA_commercial")
        values["flip_cols"] = mapped_flip
    if direction is not None and values["rotation"] is None:
        values["rotation"] = 0.0 if direction == "left_to_column" else 180.0
    for key in ("enabled", "flip_cols", "subtract_frame_mean", "phase_flip", "dc_correct",
                "normalize", "coverage", "band_limit", "save_passes", "compute_obf",
                "precompute_obf_weights"):
        if type(values[key]) is not bool:
            raise ValueError(f"parallax.{key} must be true or false")
    required = ("energy", "semiangle", "angular_sampling", "scan_sampling", "defocus", "rotation")
    if values["enabled"]:
        missing = [key for key in required if values[key] is None]
        if missing:
            raise ValueError("parallax requires acquisition settings: " + ", ".join(missing))
    for key in (*required, "c12", "phi12", "lowpass", "highpass", "pass_average", "live_every"):
        value = values[key]
        if value is not None and (type(value) not in (int, float) or not math.isfinite(value)):
            raise ValueError(f"parallax.{key} must be finite")
    for key in ("energy", "semiangle", "angular_sampling", "scan_sampling", "lowpass", "highpass"):
        if values[key] is not None and values[key] <= 0:
            raise ValueError(f"parallax.{key} must be positive")
    if direction is not None:
        target = 0.0 if direction == "left_to_column" else 180.0
        values["rotation"], use_other_twin = nearest_rotation_twin(values["rotation"], target)
        if use_other_twin:
            for key in ("defocus", "c12"):
                if values[key] is not None:
                    values[key] = -values[key]
    for key in ("upsampling", "sync"):
        value = values[key]
        if value is None and key == "sync":
            continue
        if type(value) not in (int, float) or not math.isfinite(value) or not 1 <= value <= 64:
            raise ValueError(f"parallax.{key} must be a number between 1 and 64")
    if values["sync"] is not None and values["enabled"] and not values["defocus"]:
        raise ValueError("parallax.sync keeps the sign of parallax.defocus: give a nonzero defocus")
    if values["phase_flip_polarity"] not in ("phase", "bright_field"):
        raise ValueError("parallax.phase_flip_polarity must be phase or bright_field")
    keep = values["phase_flip_keep_amplitude"]
    if keep is not None and keep != "auto" and (
            type(keep) not in (int, float) or not math.isfinite(keep) or keep <= 0):
        raise ValueError("parallax.phase_flip_keep_amplitude must be auto or a positive q (1/Å)")
    for key, low, high in (("render_bin", 1, 64), ("butterworth_order", 1, 128),
                            ("live_every_rows", 0, 2147483647), ("viewer_port", 0, 65535)):
        if type(values[key]) is not int or not low <= values[key] <= high:
            raise ValueError(f"Invalid parallax.{key}")
    if values["live_every"] is None or values["pass_average"] is None:
        raise ValueError("Parallax live_every and pass_average must be numbers")
    if values["live_every"] < 0 or not 0 < values["pass_average"] <= 1:
        raise ValueError("Invalid parallax snapshot interval or pass_average")
    if values["accumulate"] not in ("scan", "latest", "all", "reset", "swap"):
        raise ValueError("Invalid parallax.accumulate")
    if values["pass_average"] != 1 and values["accumulate"] != "swap":
        raise ValueError("parallax.pass_average requires accumulate: swap")
    if values["save_passes"] and values["accumulate"] == "scan":
        raise ValueError("parallax.save_passes requires repeated accumulation")
    share = values["obf_share"]
    if type(share) not in (int, float) or not 0 < share <= 1:
        raise ValueError("parallax.obf_share must be in (0, 1]")
    if (values["compute_obf"] or values["precompute_obf_weights"]) and values["accumulate"] != "latest":
        raise ValueError("parallax OBF requires accumulate: latest")
    if values["autotune"] not in ("off", "measure", "follow"):
        raise ValueError("parallax.autotune must be off, measure or follow")
    params = values["autotune_params"]
    if (not isinstance(params, (list, tuple)) or not params
            or set(params) - {"c10", "c12", "rotation"} or len(set(params)) != len(params)):
        raise ValueError("parallax.autotune_params: some of c10, c12, rotation")
    share = values["autotune_share"]
    if type(share) not in (int, float) or not 0 < share <= 1:
        raise ValueError("parallax.autotune_share must be in (0, 1]")
    every = values["autotune_every"]
    if type(every) not in (int, float) or not math.isfinite(every) or every < 0:
        raise ValueError("parallax.autotune_every must be a nonnegative number of seconds")
    if type(values["autotune_rows"]) is not int or values["autotune_rows"] < 0:
        raise ValueError("parallax.autotune_rows must be a nonnegative integer")
    if values["autotune"] != "off" and values["accumulate"] != "latest":
        raise ValueError("parallax autotune requires accumulate: latest")
    if values["save_passes_dtype"] not in ("float32", "float16"):
        raise ValueError("Invalid parallax.save_passes_dtype")
    if values["suppress_nyquist"] not in ("auto", "on", "off"):
        raise ValueError("Invalid parallax.suppress_nyquist")
    layouts = ("rows,cols", "rows,-cols", "-rows,cols", "-rows,-cols",
               "cols,rows", "cols,-rows", "-cols,rows", "-cols,-rows")
    if values["detector_layout"] is not None and values["detector_layout"] not in layouts:
        raise ValueError("Invalid parallax.detector_layout")
    if values["detector_layout"] is not None and (commercial is not None or direction is not None):
        raise ValueError("parallax.detector_layout cannot be combined with ARINA orientation "
                         "aliases")
    if values["detector_layout"] is not None and values["flip_cols"]:
        raise ValueError("parallax.detector_layout already sets the column flip")
    center = values["center"]
    if center is not None and (not isinstance(center, (list, tuple)) or len(center) != 2
            or any(type(x) not in (int, float) or not math.isfinite(x) for x in center)):
        raise ValueError("parallax.center must contain two finite pixel coordinates")
    for key in ("out_dir", "live_endpoint", "viewer_host"):
        if not isinstance(values[key], str) or (key != "live_endpoint" and not values[key]):
            raise ValueError(f"Invalid parallax.{key}")
    return values
