"""Live aberration fitting ("autotune"): the parallax geometry measured from the frames a
`latest` store holds, an automated version of the viewer's sliders.

The YAML's values are targets: the operator tunes the microscope to them, watching the live
image. Autotune measures what the microscope is doing meanwhile. Every `every_s` seconds it fits
C10, C12/φ12 and the rotation to the shifts between the virtual bright-field images of groups of
bright-field pixels (the calibration's method, `live4d.algorithms.parallax.calibration`), on the
positions held: the whole field, or the `rows` most recently written rows to follow changes fast.
The shifts come from the raw frames, so each fit is absolute: it does not depend on the geometry
the reconstruction uses, and no feedback runs through it.

- **measure:** each fit (± its bootstrap error, rms, validity and age) goes into the snapshot
  metadata; the viewer shows it beside the sliders.
- **follow:** a valid fit (the median of the last three) that moved past a threshold from the
  geometry in use is applied through the same path as the viewer's requests (`apply`): the
  reconstruction re-renders and the sliders move. A slider moved by hand drops back to measure.

Like OBF's tracker (`live4d.parallax.obf`), it has no thread: its owner (`BatchSink.feed`,
`ParallaxRuntime.idle`) calls `step(budget_s)` inside the parallax callbacks, on the runtime
stream, and a fit advances by units of work of a few ms (a chunk of positions summed into the
group images; one shift iteration; the fit) within that budget.

It measures whatever dominates the low spatial frequencies (a support film rather than particles
on it), needs a defocus of several depths of field, and fails on periodic crystals near focus:
an invalid fit is shown but never applied.
"""

from __future__ import annotations

import math
import time

import numpy as np
import torch

from live4d.algorithms.parallax.calibration import (
    _wrap_deg,
    bootstrap_sigma,
    bright_field_plan,
    c12_ab,
    fit_geometry,
    fit_reasons,
    group_sums,
    measure_shifts_steps,
)

MODES = ("off", "measure", "follow")
PARAMS = ("c10", "c12", "rotation")
#: positions summed into the group images per unit of work
CHUNK = 8192
#: at most this many positions per fit (larger regions are binned)
MAX_POSITIONS = 256 * 256
#: the shift fit needs at least this many rows (and six times the largest shift)
MIN_ROWS = 24
#: valid fits whose median is reported and followed
HISTORY = 3
#: a fit this many times the follow thresholds from that median starts the history again
JUMP = 4.0
#: counts a group should collect over the region for a clean correlation peak (the calibration's)
GROUP_COUNTS = 1e6
#: below this rms relative contrast the vBF images hold nothing to correlate (zeros, a blank field)
MIN_CONTRAST = 1e-4
#: below this shift at the disk edge (scan px) a fit cannot tell the geometry (too near focus)
MIN_EDGE_SHIFT_PX = 0.5


def _raw_float(raw: torch.Tensor, kind: str) -> torch.Tensor:
    """Stored bright-field values → float32, undoing the engine's unsigned bit-views."""
    g = raw.float()
    if kind == "u16":
        g = torch.where(g < 0, g + 65536.0, g)
    elif kind == "u32":
        g = torch.where(g < 0, g + 4294967296.0, g)
    return g


class AutotuneTracker:
    """Fit the geometry of a `latest` `ParallaxAccumulator` from the frames it holds. Attaches
    itself (`acc.autotune`); its owner calls `step`. `apply(changes)` takes the viewer's parameter
    changes ({"c10": Å, "rotation": °, "c12a": Å, "c12b": Å}) in follow mode."""

    def __init__(self, acc, *, mode: str = "measure", params=PARAMS, every_s: float = 2.0,
                 rows: int = 0, apply=None, rotation_offset_deg: float = 0.0,
                 group_target: int = 256, bootstrap: int = 100, max_positions: int = MAX_POSITIONS):
        if acc.accumulate != "latest":
            raise ValueError("autotune fits the frames of accumulate: latest")
        unknown = set(params) - set(PARAMS)
        if unknown or not params:
            raise ValueError(f"autotune parameters: some of {', '.join(PARAMS)}")
        self.acc = acc
        self.mode = "measure"
        self.set_mode(mode)
        self.params = tuple(params)
        self.every_s = float(every_s)
        self.rows = int(rows)
        self.apply = apply
        # the slider's rotation minus the geometry's (a --detector-layout's turn)
        self.rotation_offset_deg = float(rotation_offset_deg)
        self.bootstrap = int(bootstrap)
        self.max_positions = int(max_positions)
        self.share_scale = 1.0
        self.n = int(acc.n_positions)
        self.scan_shape = tuple(int(v) for v in acc.scan_shape)
        self.device = acc.device
        # the FFTs run where complex FFTs do (not on MPS)
        self.fit_device = torch.device("cpu") if acc.device.type == "mps" else acc.device
        self.group_target = int(group_target)
        self._set_plan(bright_field_plan(acc.geometry, target=self.group_target))
        self._held = np.zeros(self.n, dtype=bool)
        self._max_id = -1
        self._job = None
        self._job_started = -math.inf          # monotonic time the current/last fit started
        self._job_busy = 0.0                   # its time in steps so far, s
        self.history: list[dict] = []          # the last valid fits
        self.last: dict | None = None          # the last fit, valid or not
        self.result: dict | None = None        # what is reported and followed
        self.fits = self.applied = 0
        self.state = "waiting"
        self.note = ""
        self._closed = False
        acc.autotune = self

    # ── the owner's: marks, mode, steps ──

    def mark(self, ids: np.ndarray) -> None:
        """The absolute image ids of a batch the store took (host, before the wrap)."""
        if ids.size == 0:
            return
        self._held[ids % self.n] = True
        self._max_id = max(self._max_id, int(ids.max()))

    def set_mode(self, mode: str) -> None:
        if mode not in MODES:
            raise ValueError(f"autotune mode: one of {', '.join(MODES)}")
        self.mode = mode
        if mode == "off":
            self._job = None

    def close(self) -> None:
        self._closed = True
        self._job = None

    def step(self, budget_s: float) -> bool:
        """Advance the current fit (or start one, `every_s` after the last started) by about
        `budget_s` of work; True when a fit finished."""
        if self._closed or self.mode == "off" or budget_s <= 0:
            return False
        now = time.monotonic()
        if self._job is None:
            if now - self._job_started < self.every_s:
                return False
            region = self._region()
            if region is None:
                self.state = "waiting" if self.result is None else self.state
                return False
            self._job, self._job_started, self._job_busy = self._fit_steps(region), now, 0.0
        t0 = time.perf_counter()
        finished = False
        try:
            while time.perf_counter() - t0 < budget_s:
                next(self._job)
        except StopIteration as done:
            self._job = None
            self._finish(done.value)
            finished = True
        except (RuntimeError, ValueError, np.linalg.LinAlgError) as exc:
            self._job = None
            self.state, self.note = "error", f"fit failed: {exc}"
        self._job_busy += time.perf_counter() - t0
        return finished

    # ── a fit ──

    def _region(self) -> tuple[int, int, int] | None:
        """(first row, last row + 1, bin) of the positions to fit, all held; None while too few
        rows are (at least `MIN_ROWS` and six times the largest shift). The whole field (`rows`
        0) or the `rows` most recently written in one pass: [r1 − N, r1) ending at the scan
        cursor's row, or, while the cursor is above row N, the previous pass's last N rows (a
        block straddling the cursor would mix two passes, e.g. two defocus settings). On the
        first pass, the rows held so far."""
        ny, nx = self.scan_shape
        if self._max_id < 0:
            return None
        shifts = np.abs(np.asarray(self.acc.geometry.shifts))
        u = float(self.acc.geometry.upsampling_factor)
        need = max(MIN_ROWS, int(math.ceil(6 * shifts.max() / u)) if shifts.size else 0)
        want = ny if self.rows <= 0 else min(max(self.rows, need), ny)
        rows_held = self._held.reshape(ny, nx).all(axis=1)
        if rows_held.all():
            cursor = ((self._max_id % self.n) + 1) // nx       # rows of the current pass done
            r1 = cursor if cursor >= want else ny
        else:
            r1 = int(np.argmin(rows_held))                      # the first pass's rows held
            if r1 < need:
                return None
        r0 = max(0, r1 - want)
        b = max(1, math.ceil(math.sqrt((r1 - r0) * nx / self.max_positions)))
        return r0, r1, b

    def _set_plan(self, plan) -> None:
        self.plan = plan
        self._column_group = torch.as_tensor(plan.column_group, device=self.device)

    def _min_px(self, values: torch.Tensor, positions: int) -> int:
        """Pixels a group needs to collect `GROUP_COUNTS` over `positions` positions, from the
        mean counts of a chunk's bright-field `values`; for counted data only, and leaving at
        least 32 groups."""
        if self.acc._store.dtype.is_floating_point:      # simulated, uncounted frames
            return 1
        per_px = float(values.mean()) * positions
        cap = max(1, self.plan.usable_px // 32)
        return max(1, min(math.ceil(GROUP_COUNTS / max(per_px, 1.0)), cap))

    def _fit_steps(self, region):
        """A generator of the units of one fit; returns its result."""
        r0, r1, b = region
        ny, nx = self.scan_shape
        acc = self.acc
        t_wall = time.perf_counter()
        first, total = r0 * nx, (r1 - r0) * nx
        lo = 0
        sums = None
        while lo < total:
            hi = min(lo + CHUNK, total)
            pos = torch.arange(first + lo, first + hi, device=self.device)
            values = _raw_float(acc._store[pos], acc._store_kind)
            if sums is None:
                # groups large enough for the dose (bigger groups at a lower dose), once
                need = self._min_px(values, total)
                if need > self.plan.size ** 2:
                    self._set_plan(bright_field_plan(acc.geometry, target=self.group_target,
                                                     min_px=need))
                sums = torch.zeros((self.plan.n_groups, total), dtype=torch.float32,
                                   device=self.device)
            sums[:, lo:hi] = group_sums(values, self._column_group, self.plan.n_groups).T
            lo = hi
            self._sync()
            yield
        plan = self.plan
        ry, rx = (r1 - r0) // b, nx // b
        img = sums.view(plan.n_groups, r1 - r0, nx)[:, :ry * b, :rx * b]
        if b > 1:
            img = img.reshape(plan.n_groups, ry, b, rx, b).sum(dim=(2, 4))
        img = img.to(self.fit_device)
        mean = img.mean(dim=(1, 2), keepdim=True)
        img = img / mean.clamp_min(1e-12) - 1
        del sums
        contrast = float(img.std()) if float(mean.min()) > 0 else 0.0
        if not contrast >= MIN_CONTRAST:                     # NaN included
            return self._blank(region, t_wall, f"no contrast in the virtual bright-field images "
                                               f"(rms {contrast:.1e}): nothing to fit")
        yield
        geo = acc.geometry
        step = float(geo.scan_sampling[0]) * b
        steps = measure_shifts_steps(img, plan.kappa, lowpass=plan.lowpass * step, tol=0.01,
                                     max_iterations=30)
        while True:
            try:
                next(steps)
            except StopIteration as done:
                d, iterations = done.value
                break
            yield
        shifts = -d * step                                           # engine shifts, Å
        rotation = math.degrees(geo.rotation_angle or 0.0)
        fit = fit_geometry(plan.kappa, shifts, rotation, geo.flip_cols)
        sigma = bootstrap_sigma(plan.kappa, shifts, fit, self.bootstrap, higher=False)
        keep = fit["inliers"]
        rms = float(np.sqrt((fit["resid"][keep] ** 2).sum(1).mean()) / step)
        outliers = int((~keep).sum())
        reasons = fit_reasons(rms * b, sigma, outliers, plan.n_groups)
        # the largest shift at the disk edge in scan px: the norm of M (Å per rad) times α, / step
        alpha = float(geo.semiangle_cutoff) * 1e-3
        edge = float(np.linalg.norm(np.asarray(fit["M"]), 2)) * alpha / float(geo.scan_sampling[0])
        if not edge >= MIN_EDGE_SHIFT_PX:
            reasons.append(f"the shifts are too small to fit: {edge:.2f} scan px at the disk edge "
                           f"(defocus more)")
        a, bb = c12_ab(fit["c12"], fit["phi12_deg"])
        return {"c10": fit["c10"], "c12": fit["c12"], "phi12_deg": fit["phi12_deg"],
                "c12a": a, "c12b": bb,
                "rotation": _wrap_deg(fit["rotation_deg"] + self.rotation_offset_deg),
                "sigma": {"c10": sigma.get("c10", 0.0), "c12a": sigma.get("c12a", 0.0),
                          "c12b": sigma.get("c12b", 0.0),
                          "rotation": sigma.get("rotation_deg", 0.0)},
                "rms_px": rms * b, "outliers": outliers, "groups": plan.n_groups,
                "valid": not reasons, "reasons": reasons, "rows": [r0, r1], "bin": b,
                "iterations": iterations, "time": time.monotonic(),
                "wall_s": time.perf_counter() - t_wall}

    def _blank(self, region, t_wall: float, reason: str) -> dict:
        """An invalid fit that measured nothing."""
        zero = {"c10": 0.0, "c12a": 0.0, "c12b": 0.0, "rotation": 0.0}
        return {"c10": 0.0, "c12": 0.0, "phi12_deg": 0.0, "c12a": 0.0, "c12b": 0.0,
                "rotation": 0.0, "sigma": zero, "rms_px": float("nan"), "outliers": 0,
                "groups": self.plan.n_groups, "valid": False, "reasons": [reason],
                "rows": [region[0], region[1]], "bin": region[2], "iterations": 0,
                "time": time.monotonic(), "wall_s": time.perf_counter() - t_wall}

    def _sync(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.current_stream(self.device).synchronize()

    def _finish(self, fit: dict) -> None:
        fit["busy_s"] = self._job_busy
        self.fits += 1
        was_valid = self.last["valid"] if self.last is not None else None
        self.last = fit
        if not fit["valid"]:
            self.state, self.note = "invalid", "; ".join(fit["reasons"])
            if was_valid is not False:
                print(f"[autotune] fit not valid: {self.note}", flush=True)
            return
        if was_valid is not True:
            print(f"[autotune] {self.describe(fit)}", flush=True)
        if self.history and self._jumped(fit):
            self.history = []                          # the microscope changed: start again
        self.history = (self.history + [fit])[-HISTORY:]
        keys = ("c10", "c12a", "c12b", "rotation")
        result = {k: float(np.median([f[k] for f in self.history])) for k in keys}
        result["c12"] = math.hypot(result["c12a"], result["c12b"])
        result["phi12_deg"] = math.degrees(math.atan2(result["c12b"], result["c12a"])) / 2
        result.update({k: fit[k] for k in ("sigma", "rms_px", "rows", "bin", "time",
                                           "iterations", "groups", "outliers")})
        result["n"] = len(self.history)
        self.result = result
        self.state, self.note = "live", ""
        if self.mode == "follow":
            self._follow(result)

    def _jumped(self, fit: dict) -> bool:
        """Whether `fit` lies more than `JUMP` times the follow thresholds from the median of the
        history: the microscope changed (a step of about a depth of field in C10), rather than
        a fit of another part of the field (a tilted specimen's local defocus) or noise."""
        t = self.thresholds(fit["sigma"])
        med = {k: float(np.median([f[k] for f in self.history]))
               for k in ("c10", "rotation", "c12a", "c12b")}
        return (abs(fit["c10"] - med["c10"]) > JUMP * t["c10"]
                or abs(_wrap_deg(fit["rotation"] - med["rotation"])) > JUMP * t["rotation"]
                or math.hypot(fit["c12a"] - med["c12a"], fit["c12b"] - med["c12b"])
                > JUMP * t["c12"])

    def thresholds(self, sigma: dict) -> dict:
        """How far a fit must move from the geometry in use to be followed: C10 by a quarter
        depth of field or 2σ, the rotation by 0.1° or 2σ, C12 by 2 Å or 2σ."""
        geo = self.acc.geometry
        dof = float(geo.wavelength) / (float(geo.semiangle_cutoff) * 1e-3) ** 2
        return {"c10": max(dof / 4, 2 * sigma.get("c10", 0.0)),
                "rotation": max(0.1, 2 * sigma.get("rotation", 0.0)),
                "c12": max(2.0, 2 * math.hypot(sigma.get("c12a", 0.0), sigma.get("c12b", 0.0)))}

    def current(self) -> dict:
        """The geometry in use, in the sliders' terms."""
        geo = self.acc.geometry
        ab = geo.aberration_coefs
        a, b = c12_ab(float(ab.get("C12", 0.0)), math.degrees(float(ab.get("phi12", 0.0))))
        return {"c10": float(ab.get("C10", 0.0)), "c12a": a, "c12b": b,
                "rotation": _wrap_deg(math.degrees(geo.rotation_angle or 0.0)
                                      + self.rotation_offset_deg)}

    def changes(self, result: dict) -> dict:
        """The slider changes that follow `result`: the parameters chosen that moved past their
        thresholds."""
        cur, t = self.current(), self.thresholds(result["sigma"])
        out = {}
        if "c10" in self.params and abs(result["c10"] - cur["c10"]) > t["c10"]:
            out["c10"] = round(result["c10"], 1)
        if "rotation" in self.params and \
                abs(_wrap_deg(result["rotation"] - cur["rotation"])) > t["rotation"]:
            out["rotation"] = round(result["rotation"], 3)
        if "c12" in self.params and math.hypot(result["c12a"] - cur["c12a"],
                                               result["c12b"] - cur["c12b"]) > t["c12"]:
            out["c12a"], out["c12b"] = round(result["c12a"], 1), round(result["c12b"], 1)
        return out

    def _follow(self, result: dict) -> None:
        changes = self.changes(result)
        if not changes or self.apply is None:
            return
        try:
            self.apply(changes)
        except ValueError as exc:                       # e.g. the tuning queue is full
            self.note = f"not applied: {exc}"
            return
        self.applied += 1
        self.note = "applied " + ", ".join(f"{k} {v:g}" for k, v in changes.items())
        print(f"[autotune] {self.note} ({self.describe(result)})", flush=True)

    @staticmethod
    def describe(fit: dict) -> str:
        sig = fit["sigma"]
        return (f"C10 {fit['c10']:.1f} ± {sig['c10']:.1f} Å, rotation {fit['rotation']:.2f} ± "
                f"{sig['rotation']:.2f}°, C12 ({fit['c12a']:.1f}, {fit['c12b']:.1f}) ± "
                f"({sig['c12a']:.1f}, {sig['c12b']:.1f}) Å, rms {fit['rms_px']:.2f} px, rows "
                f"{fit['rows'][0]}-{fit['rows'][1]}")

    def summary(self) -> str:
        """One line for the end of a series."""
        if self.result is None:
            state = self.note or self.state
            return f"[autotune] {self.fits} fits, none valid ({state})"
        return (f"[autotune] {self.fits} fits, {self.applied} applied ({self.mode}); "
                f"{self.describe(self.result)}")

    # ── what the viewer sees ──

    def meta(self) -> dict:
        meta = {"autotune_state": self.state if self.mode != "off" else "off",
                "autotune_follow_state": ("live" if self.mode == "follow" and self.applied
                                          else "ready" if self.mode == "follow" else "off")}
        last = self.last
        if last is not None:
            meta["autotune_age_s"] = round(time.monotonic() - last["time"], 2)
        info = {"mode": self.mode, "fits": self.fits, "applied": self.applied, "note": self.note,
                "params": list(self.params)}
        if self.result is not None:
            r = self.result
            info["fit"] = {k: {"value": round(r[k], 3), "sigma": round(r["sigma"][k], 3)}
                           for k in ("c10", "c12a", "c12b", "rotation")}
            info.update(rms_px=round(r["rms_px"], 3), rows=r["rows"], bin=r["bin"], n=r["n"])
        if last is not None:
            info.update(valid=last["valid"], reasons=last["reasons"],
                        fit_s=round(last["busy_s"], 4), wall_s=round(last["wall_s"], 3))
        meta["autotune"] = info
        return meta
