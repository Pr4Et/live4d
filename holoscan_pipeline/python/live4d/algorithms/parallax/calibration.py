"""The parallax calibration numerics: from the frames of one recorded scan, the bright-field
disk (centre, radius, flagged and hot pixels), the drift of the disk across the scan (descan), and
the parallax geometry measured from the shifts of virtual bright-field images.

Under defocus each bright-field pixel sees the specimen along its own tilt, so its virtual
bright-field (vBF) image is one common image moved by a shift that is linear in the tilt:
s = M·κ, with κ the pixel's angular offset from the disk centre on the raw frame. `calibrate`

1. finds the disk centre and radius on the mean diffraction pattern, and lists the flagged
   (dtype-maximum) and hot pixels; without a given angular sampling, the semiangle over the
   fitted radius gives it;
2. builds the vBF images of small groups of bright-field pixels, and each position's disk
   centroid (one pass over the recording);
3. fits the centroids' drift over the scan (`descan`);
4. measures each group's shift by cross-correlation against an iteratively aligned reference;
5. fits M (with a free translation; groups whose peak was lost in the noise are left out) and
   decomposes it in the reconstruction's own model,
   M = (C10·I + C12·Q(φ12)) · R(θ) · diag(1, ±1): the sign of det M is the column flip (unless
   given), and the polar decomposition gives θ, C10, C12 and φ12 (`engine.py` conventions);
6. checks the fit with the parallax variance loss (quantem's `residual_loss`) along C10 and θ,
   and against the other handedness;
7. reports, as a diagnostic only, how far the shifts depart from a quadratic aberration surface
   (C30, C21, C23). Parallax corrects quadratic aberrations alone (`higher_orders`);
8. optionally refines C10 on the lattice (`refine_c10`, opt-in: it can lock onto narrow spikes);
9. judges the fit (`verdict`).

The shifts cannot tell (C10, C12, θ) from (−C10, −C12, θ + 180°). The twin whose rotation is nearest
the rotation prior is reported (without one, the twin with |θ| ≤ 90°). The fit measures the
aberrations times the angular sampling: a wrong angular sampling scales C10 and C12 by the same
factor. Scan-step anisotropy, if any, shows up as astigmatism.

Torch, no Holoscan: the offline tools (`live4d.parallax.tools.calibrate`) and the live autotune
(`live4d.parallax.autotune`) share these.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Callable, Iterator

import numpy as np
import torch

from live4d.algorithms.parallax.engine import _electron_wavelength, preprocess_geometry

Batches = Callable[[int], Iterator[tuple[np.ndarray, np.ndarray]]]


# ── frames ─────────────────────────────────────────────────────────────────────

def array_batches(frames: np.ndarray, batch: int = 4096) -> Batches:
    """`file_batches` for an in-memory (N, H, W) array whose frame i sits at scan position i."""
    def gen(every: int = 1):
        for start in range(0, len(frames), batch * every):
            idx = np.arange(start, min(start + batch * every, len(frames)), every)
            yield idx, np.asarray(frames[idx])
    return gen


# ── 1. the disk on the mean diffraction pattern ────────────────────────────────

@dataclass
class Disk:
    center: tuple[float, float]           # (row, col) px on the raw frame
    radius: float                         # px
    shape: tuple[int, int]
    flagged: list[tuple[int, int]] = field(default_factory=list)   # dtype-maximum in every frame
    hot: list[tuple[int, int]] = field(default_factory=list)       # far above the disk's level
    frames_used: int = 0

    def inside(self, pixel) -> bool:
        return math.hypot(pixel[0] - self.center[0], pixel[1] - self.center[1]) <= self.radius + 1


def mean_pattern(batches: Batches, every: int = 8) -> tuple[np.ndarray, int, float]:
    """(mean frame, frames averaged, the frames' dtype maximum)."""
    total, n, top = None, 0, None
    for _, frames in batches(every):
        f = frames.astype(np.float64)
        total = f.sum(axis=0) if total is None else total + f.sum(axis=0)
        n += len(frames)
        if top is None:
            top = float(np.iinfo(frames.dtype).max) if frames.dtype.kind in "ui" else np.inf
    if total is None:
        raise ValueError("no image frames in the recording")
    return total / n, n, top


def fit_disk(mean: np.ndarray, top: float = np.inf, frames_used: int = 0) -> Disk:
    """Centre and radius of the bright-field disk, from its partial-pixel area and centroid."""
    m = mean.astype(np.float64).copy()
    flagged = np.argwhere(m >= top - 0.5)               # the detector's defective-pixel value
    fill = float(np.median(m))
    m[tuple(flagged.T)] = fill
    hot = np.zeros(m.shape, bool)
    rows, cols = np.indices(m.shape)
    bg = fill
    mask = m > 0.5 * (bg + np.percentile(m, 99))
    for _ in range(3):
        plateau = float(np.median(m[mask]))
        hot |= m > 5 * plateau
        m[hot] = bg
        mask &= ~hot
        w = mask.astype(np.float64)
        cy, cx = (rows * w).sum() / w.sum(), (cols * w).sum() / w.sum()
        r = math.sqrt(w.sum() / math.pi)
        near = np.hypot(rows - cy, cols - cx) <= 1.3 * r + 2
        bg = float(np.median(m[~near])) if (~near).any() else float(np.percentile(m, 1))
        mask = near & (m > 0.5 * (bg + plateau))
    # partial-pixel refinement: each pixel counts by its fraction of the plateau
    frac = np.clip((m - bg) / max(plateau - bg, 1e-12), 0.0, 1.0) * near
    cy, cx = (rows * frac).sum() / frac.sum(), (cols * frac).sum() / frac.sum()
    radius = math.sqrt(frac.sum() / math.pi)
    return Disk(center=(float(cy), float(cx)), radius=float(radius), shape=tuple(m.shape),
                flagged=[tuple(int(v) for v in p) for p in flagged],
                hot=[tuple(int(v) for v in p) for p in np.argwhere(hot)],
                frames_used=frames_used)


def _disk_mask(disk: Disk, shrink: float = 2.0) -> np.ndarray:
    rows, cols = np.indices(disk.shape)
    return np.hypot(rows - disk.center[0], cols - disk.center[1]) <= disk.radius - shrink


# ── 2. virtual bright-field images of pixel groups ─────────────────────────────

@dataclass
class Groups:
    pix: np.ndarray        # flat detector indices, sorted by group
    starts: np.ndarray     # first entry of each group in `pix` (np.add.reduceat)
    offsets: np.ndarray    # (G, 2) mean (row, col) offset of each group from the disk centre, px
    size: int              # group edge, detector px


def bf_groups(disk: Disk, size: int | None = None, target: int = 256,
              margin: float = 1.0, min_px: int = 1) -> Groups:
    """Bright-field pixels at least `margin` px inside the disk edge, minus the flagged and hot
    ones, tiled into size × size groups centred on the disk.

    Near the edge a pixel's vBF image is not a shifted copy of the others: for spatial frequencies
    q beyond its distance to the aperture edge only one of the two interfering beams is inside the
    aperture, and that single-sideband transfer carries an odd phase ∓πλC10q² which moves the
    cross-correlation peak outwards. A margin of q_max / Δk keeps every group clear of it."""
    rows, cols = np.indices(disk.shape)
    u, v = rows - disk.center[0], cols - disk.center[1]
    inside = np.hypot(u, v) <= disk.radius - max(margin, 1.0)
    for p in disk.flagged + disk.hot:
        inside[p] = False
    if not inside.any():
        raise ValueError(f"no bright-field pixels left {margin:.1f} px inside the disk edge "
                         f"(radius {disk.radius:.1f} px): lower the low-pass")
    if size is None:
        size = max(1, round(math.sqrt(inside.sum() / target)), math.ceil(math.sqrt(min_px)))
    gi = np.floor(u / size + 0.5).astype(np.int64)
    gj = np.floor(v / size + 0.5).astype(np.int64)
    key = (gi * 4096 + gj)[inside]
    flat = np.flatnonzero(inside)
    order = np.argsort(key, kind="stable")
    key, flat = key[order], flat[order]
    _, starts, counts = np.unique(key, return_index=True, return_counts=True)
    keep = counts >= max(1, (size * size) // 2)
    pix = np.concatenate([flat[s:s + c] for s, c, k in zip(starts, counts, keep) if k])
    counts = counts[keep]
    starts = np.concatenate(([0], np.cumsum(counts)[:-1]))
    off = np.stack([np.add.reduceat(u.ravel()[pix], starts) / counts,
                    np.add.reduceat(v.ravel()[pix], starts) / counts], axis=1)
    return Groups(pix=pix, starts=starts, offsets=off, size=size)


@dataclass
class ScanImages:
    stack: np.ndarray            # (G, Ny, Nx) float32 vBF images of the groups
    placed: int                  # frames placed
    centroid: np.ndarray | None  # (Ny, Nx, 2) disk centroid per position, detector px (NaN: none)


def scan_images(batches: Batches, groups: Groups, scan: tuple[int, int],
                disk: Disk | None = None) -> ScanImages:
    """One pass over the recording: the groups' vBF images and, with `disk`, each position's
    intensity centroid within 1.25 radii of the mean disk centre (`descan`). Ids past the scan (a
    repeated scan) are left out: the first pass is used."""
    n_pos = scan[0] * scan[1]
    stack = np.zeros((len(groups.starts), n_pos), np.float32)
    cen = None
    if disk is not None:
        rows, cols = np.indices(disk.shape)
        near = np.hypot(rows - disk.center[0], cols - disk.center[1]) <= 1.25 * disk.radius + 1
        for p in disk.flagged + disk.hot:
            near[p] = False
        near_px = np.flatnonzero(near)
        moments = np.stack([np.ones(len(near_px)), rows.ravel()[near_px],
                            cols.ravel()[near_px]], axis=1).astype(np.float32)
        cen = np.full((n_pos, 2), np.nan)
    placed = 0
    for ids, frames in batches(1):
        keep = ids < n_pos
        if not keep.any():
            continue
        flat = frames.reshape(len(frames), -1)[keep]
        vals = flat[:, groups.pix].astype(np.float32)
        stack[:, ids[keep]] = np.add.reduceat(vals, groups.starts, axis=1).T
        if cen is not None:
            m = flat[:, near_px].astype(np.float32) @ moments
            ok = m[:, 0] > 0
            cen[ids[keep][ok]] = m[ok, 1:] / m[ok, :1]
        placed += int(keep.sum())
    return ScanImages(stack.reshape(-1, *scan), placed,
                      None if cen is None else cen.reshape(*scan, 2))


def vbf_stack(batches: Batches, groups: Groups, scan: tuple[int, int]) -> tuple[np.ndarray, int]:
    """(G, Ny, Nx) float32 vBF images and the number of frames placed (`scan_images`)."""
    s = scan_images(batches, groups, scan)
    return s.stack, s.placed


def descan(centroid: np.ndarray, radius: float, angular_sampling: float,
           block: int | None = None) -> dict:
    """The drift of the bright-field disk across the scan (descan), after Lorenzen et al.
    (bioRxiv 2026, doi 10.64898/2026.11.20.768111): each position's disk centroid (Ny, Nx, 2;
    detector px, NaN where no frame) averaged over blocks of positions, which removes the
    specimen's own centre-of-mass contrast, then fitted over the scan by a plane and by a
    quadratic surface.

    The live reconstruction assumes one disk centre for the whole scan. A drift of δ px moves the
    bright-field/dark-field boundary by δ, and every pixel's tilt by δ·Δα, which displaces its
    contribution by C10·δ·Δα: a linear drift is a smooth distortion of the image, a larger one
    (≳ 1 px) mixes edge pixels across the boundary. `drift_px` is the largest distance of the
    quadratic fit from its mean over the scan; `resid_px` the rms of the block means about it
    (specimen contrast and noise left after averaging)."""
    ny, nx = centroid.shape[:2]
    b = block or max(1, min(ny, nx) // 16)
    by, bx = ny // b, nx // b
    c = centroid[:by * b, :bx * b].reshape(by, b, bx, b, 2)
    with np.errstate(invalid="ignore"):
        blocks = np.nanmean(c, axis=(1, 3))                           # (by, bx, 2)
    yy, xx = np.meshgrid((np.arange(by) + 0.5) * b, (np.arange(bx) + 0.5) * b, indexing="ij")
    y, x = 2 * yy / ny - 1, 2 * xx / nx - 1                         # scan, −1…1
    ok = np.isfinite(blocks).all(-1)
    out = {"block": b, "grid": [by, bx]}
    if ok.sum() < 6:
        return {**out, "valid": False}
    basis = {"linear": lambda y, x: np.stack([np.ones_like(y), y, x], -1),
             "quadratic": lambda y, x: np.stack([np.ones_like(y), y, x, y * y, x * y, x * x], -1)}
    out["mean_center"] = blocks[ok].mean(0).tolist()
    for name, f in basis.items():
        coef, *_ = np.linalg.lstsq(f(y[ok], x[ok]), blocks[ok], rcond=None)
        surf = f(y, x) @ coef                                          # (by, bx, 2)
        dev = surf - surf.mean(axis=(0, 1))
        out[name] = {"coef": coef.tolist(),
                     "ptp_px": (surf.max(axis=(0, 1)) - surf.min(axis=(0, 1))).tolist(),
                     "drift_px": float(np.hypot(dev[..., 0], dev[..., 1]).max()),
                     "resid_px": float(np.sqrt(((blocks[ok] - surf[ok]) ** 2).sum(-1).mean()))}
    q = out["quadratic"]
    out.update(valid=True, drift_px=q["drift_px"], resid_px=q["resid_px"],
               drift_mrad=q["drift_px"] * angular_sampling,
               fraction_of_radius=q["drift_px"] / radius,
               map=np.where(ok[..., None], blocks, np.nan).tolist())
    return out


@dataclass
class GroupPlan:
    """Groups of a reconstruction geometry's bright-field pixels (its `bf_flat_inds` order, the
    columns of the `latest` store): `column_group` (M,) the group of each column, or `n_groups`
    for none; `kappa` (G, 2) each group's mean tilt (rad, raw frame); `size` the group edge."""
    column_group: np.ndarray
    kappa: np.ndarray
    size: int
    lowpass: float              # 1/Å, the frequencies the groups' shifts are measured below
    usable_px: int = 0          # bright-field pixels in a group

    @property
    def n_groups(self) -> int:
        return int(len(self.kappa))


def bright_field_plan(geometry, target: int = 256, lowpass: float | None = None,
                      min_px: int = 1) -> GroupPlan:
    """`bf_groups` over a `ParallaxGeometry`'s own bright-field pixels: its disk (the probe centre,
    the semiangle over the angular sampling), with the calibration's margin from the edge for
    the low-pass `lowpass` (1/Å; default 15% of the disk radius, at most the scan's Nyquist),
    and groups of at least `min_px` pixels."""
    h, w = (int(v) for v in geometry.detector_shape)
    dk = 1.0 / (w * float(geometry.sampling[1]))                     # 1/Å per detector px
    dalpha = dk * float(geometry.wavelength)                          # rad per detector px
    radius = float(geometry.semiangle_cutoff) * 1e-3 / dalpha
    if geometry.probe_center is not None:
        centre = tuple(float(v) for v in geometry.probe_center)
    else:
        centre = (h // 2, (w - 1 - w // 2) if geometry.flip_cols else w // 2)
    step = float(geometry.scan_sampling[0]) or \
        float(geometry.upsampled_scan_sampling[0]) * float(geometry.upsampling_factor)
    lowpass = min(lowpass if lowpass is not None else 0.15 * radius * dk, 0.5 / step)
    disk = Disk(center=centre, radius=radius, shape=(h, w))
    groups = bf_groups(disk, None, target=target, margin=1.0 + lowpass / dk, min_px=min_px)
    column = np.full(h * w, -1, np.int64)
    column[np.asarray(geometry.bf_flat_inds)] = np.arange(len(geometry.bf_flat_inds))
    gid = np.repeat(np.arange(len(groups.starts)), np.diff(np.append(groups.starts,
                                                                     len(groups.pix))))
    col = column[groups.pix]
    column_group = np.full(len(geometry.bf_flat_inds), len(groups.starts), np.int64)
    column_group[col[col >= 0]] = gid[col >= 0]
    return GroupPlan(column_group=column_group, kappa=groups.offsets * dalpha, size=groups.size,
                     lowpass=lowpass, usable_px=int((column_group < len(groups.starts)).sum()))


def group_sums(values: torch.Tensor, column_group: torch.Tensor, n_groups: int) -> torch.Tensor:
    """(P, G) each group's sum of the (P, M) bright-field `values`: one scatter-add along the
    columns (columns in no group go to a column dropped after)."""
    out = torch.zeros((values.shape[0], n_groups + 1), dtype=values.dtype, device=values.device)
    out.index_add_(1, column_group, values)
    return out[:, :n_groups]


# ── 3. shifts by cross-correlation ─────────────────────────────────────────────

def _tukey(n: int, alpha: float = 0.25) -> np.ndarray:
    x = np.linspace(0, 1, n)
    w = np.ones(n)
    edge = x < alpha / 2
    w[edge] = 0.5 * (1 + np.cos(2 * np.pi / alpha * (x[edge] - alpha / 2)))
    edge = x > 1 - alpha / 2
    w[edge] = 0.5 * (1 + np.cos(2 * np.pi / alpha * (x[edge] - 1 + alpha / 2)))
    return w


def _freqs(shape, device):
    qy = torch.fft.fftfreq(shape[0], device=device, dtype=torch.float64).view(-1, 1)
    qx = torch.fft.fftfreq(shape[1], device=device, dtype=torch.float64).view(1, -1)
    return qy, qx


def _ramp(d: torch.Tensor, qy, qx) -> torch.Tensor:
    """exp(+2πi q·d) per image: multiplying the spectrum by it moves an image by −d."""
    return (torch.exp(2j * np.pi * qy[None] * d[:, 0, None, None])
            * torch.exp(2j * np.pi * qx[None] * d[:, 1, None, None])).to(torch.complex64)


def normalized(stack: np.ndarray, device="cpu") -> torch.Tensor:
    """Each vBF image as relative contrast, I / ⟨I⟩ − 1."""
    t = torch.as_tensor(stack, dtype=torch.float32, device=device)
    return t / t.mean(dim=(1, 2), keepdim=True).clamp_min(1e-12) - 1


def inliers(resid: np.ndarray, k: float = 4.0) -> np.ndarray:
    """Rows whose residual norm is within k robust standard deviations (1.4826·MAD) of zero:
    a group whose correlation peak was lost in the noise lands far off the model."""
    r = np.hypot(resid[:, 0], resid[:, 1])
    scale = 1.4826 * np.median(r) + 1e-12
    return r <= k * scale


def _affine_prediction(kappa: np.ndarray, d: np.ndarray) -> np.ndarray:
    """The trimmed affine fit d ≈ M·κ + t, evaluated at every κ."""
    a = np.concatenate([kappa, np.ones((len(kappa), 1))], axis=1)
    keep = np.ones(len(a), bool)
    for _ in range(3):
        x, *_ = np.linalg.lstsq(a[keep], d[keep], rcond=None)
        keep = inliers(d - a @ x)
    return a @ x


def measure_shifts_steps(images: torch.Tensor, kappa: np.ndarray | None = None,
                         lowpass: float | None = None, tol: float = 0.01,
                         max_iterations: int = 30, max_shift: int | None = None,
                         refine: int = 3):
    """`measure_shifts` an iteration at a time: a generator that yields after each iteration
    (each ends with the estimates on the host) and returns `(d, iterations)`."""
    g, ny, nx = images.shape
    dev = images.device
    m = max_shift if max_shift is not None else min(ny, nx) // 4
    m = int(min(m, ny // 2 - 2, nx // 2 - 2))
    win = torch.as_tensor(np.outer(_tukey(ny), _tukey(nx)), dtype=torch.float32, device=dev)
    qy, qx = _freqs((ny, nx), dev)
    lp = 1.0
    if lowpass:
        lp = torch.exp(-0.5 * (qy**2 + qx**2) / (0.5 * lowpass) ** 2).to(torch.float32)
    spec = torch.fft.fft2(images)
    d = np.zeros((g, 2))
    cy, cx = ny // 2, nx // 2
    n = torch.arange(g, device=dev)

    def vertex(lo, c0, hi):
        den = lo - 2 * c0 + hi
        return torch.where(den.abs() > 1e-12, 0.5 * (lo - hi) / den,
                           torch.zeros_like(den)).clamp(-0.5, 0.5)

    for it in range(1, max(1, max_iterations) + 1):
        regularized = kappa is not None and it > 1
        align = _affine_prediction(kappa, d) if regularized else d
        m = min(refine, m) if regularized else m
        moved = torch.fft.ifft2(spec * _ramp(torch.as_tensor(align, device=dev), qy, qx)).real
        a = torch.fft.fft2(moved * win) * lp
        b = torch.fft.fft2(moved.mean(0) * win) * lp
        cc = torch.fft.fftshift(torch.fft.ifft2(a * b.conj()[None]).real, dim=(-2, -1))
        k = cc[:, cy - m:cy + m + 1, cx - m:cx + m + 1].reshape(g, -1).argmax(dim=1)
        iy, ix = k // (2 * m + 1) + cy - m, k % (2 * m + 1) + cx - m
        c0 = cc[n, iy, ix]
        dy = vertex(cc[n, iy - 1, ix], c0, cc[n, iy + 1, ix])
        dx = vertex(cc[n, iy, ix - 1], c0, cc[n, iy, ix + 1])
        resid = torch.stack([(iy - cy).double() + dy.double(),
                             (ix - cx).double() + dx.double()], 1).cpu().numpy()
        new = align + resid
        new -= new.mean(0)                                            # keep the reference centred
        change = np.abs(new - d).max()
        d = new
        if change < tol:
            break
        yield it
    return d, it


def measure_shifts(images: torch.Tensor, kappa: np.ndarray | None = None,
                   lowpass: float | None = None, tol: float = 0.01, max_iterations: int = 30,
                   max_shift: int | None = None, refine: int = 3) -> tuple[np.ndarray, int]:
    """(G, 2) displacement (rows, cols; scan px) of each image relative to the common reference,
    image_g(r) ≈ reference(r − d_g), and the iterations used.

    Each iteration moves every image back by its current estimate, correlates it (windowed, and
    low-passed at `lowpass` cycles per scan px) with the mean of the moved images, and adds the
    residual displacement. The window pulls a correlation peak towards zero in proportion to the
    displacement left, so the estimates converge to unbiased ones. With `kappa` (each image's
    tilt) the images are moved by the affine fit of the current estimates rather than by the
    estimates themselves, as quantem's `regularize_shifts` does: the reference is sharp from the
    second iteration on, instead of slowly sharpening from the plain sum, and each residual peak
    is then looked for within `refine` px of the fit. Stops when no estimate changes by more than
    `tol` px."""
    steps = measure_shifts_steps(images, kappa, lowpass, tol, max_iterations, max_shift, refine)
    while True:
        try:
            next(steps)
        except StopIteration as done:
            return done.value


# ── 4. the shift model ─────────────────────────────────────────────────────────

def _rot(deg: float) -> np.ndarray:
    t = math.radians(deg)
    return np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])


def shift_matrix(c10: float, rotation_deg: float, flip_cols: bool, c12: float = 0.0,
                 phi12_deg: float = 0.0) -> np.ndarray:
    """M (Å per rad of tilt) such that the engine's parallax shift of the bright-field pixel at
    raw-frame offset (u, v) px from the centre is M · (u, v) · angular_sampling (Å). Matches
    `preprocess_geometry`: canonical tilt (u, ±v), rotated by R(θ), times the symmetric
    aberration matrix C10·I + C12·Q(φ12)."""
    p = 2 * math.radians(phi12_deg)
    s = c10 * np.eye(2) + c12 * np.array([[math.cos(p), math.sin(p)], [math.sin(p), -math.cos(p)]])
    return s @ _rot(rotation_deg) @ np.diag([1.0, -1.0 if flip_cols else 1.0])


def _wrap_deg(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


def decompose(M: np.ndarray, rotation_prior: float | None = None,
              flip_cols: bool | None = None) -> dict:
    """(C10, C12, φ12, θ, flip) from a fitted M = S·R(θ)·diag(1, ±1), S symmetric, choosing
    between the twins (S, θ) and (−S, θ + 180°) by `rotation_prior` (degrees) or, without one,
    |θ| ≤ 90°.

    The column flip is the sign of det M unless `flip_cols` fixes it: det S = C10² − C12², so the
    sign tells the handedness only while |C12| < |C10|. With N = M·diag(1, ±1), N·R(θ)ᵀ is
    symmetric for tan θ = (N₁₀ − N₀₁)/(N₀₀ + N₁₁); taking θ = atan2(N₁₀ − N₀₁, N₀₀ + N₁₁)
    gives tr S ≥ 0. For a definite S this is the polar decomposition N = P·U."""
    flip = bool(np.linalg.det(M) < 0) if flip_cols is None else bool(flip_cols)
    n = M @ np.diag([1.0, -1.0 if flip else 1.0])
    theta = math.degrees(math.atan2(n[1, 0] - n[0, 1], n[0, 0] + n[1, 1]))
    p = n @ _rot(theta).T
    p = 0.5 * (p + p.T)
    twins = [(p, _wrap_deg(theta)), (-p, _wrap_deg(theta + 180.0))]
    if rotation_prior is None:
        s, theta = min(twins, key=lambda c: abs(c[1]))
    else:
        s, theta = min(twins, key=lambda c: abs(_wrap_deg(c[1] - rotation_prior)))
    c10 = 0.5 * float(np.trace(s))
    dev = s - c10 * np.eye(2)
    c12 = float(math.hypot(dev[0, 0], dev[0, 1]))
    phi12 = 0.5 * math.degrees(math.atan2(dev[0, 1], dev[0, 0])) if c12 > 0 else 0.0
    return {"c10": c10, "c12": c12, "phi12_deg": phi12, "rotation_deg": theta, "flip_cols": flip}


def fit_shifts(kappa: np.ndarray, shifts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Least-squares s = M·κ + t: (M, t, residuals)."""
    a = np.concatenate([kappa, np.ones((len(kappa), 1))], axis=1)
    x, *_ = np.linalg.lstsq(a, shifts, rcond=None)
    return x[:2].T, x[2], shifts - a @ x


def fit_geometry(kappa: np.ndarray, shifts: np.ndarray, rotation_prior: float | None = None,
                 flip_cols: bool | None = None) -> dict:
    """The parallax geometry (C10, C12, φ12, θ, flip, and M): a trimmed affine fit of the shifts,
    decomposed (`decompose`; `flip_cols` fixes the handedness). `inliers` marks the groups kept,
    `resid` the residuals of all of them."""
    keep = np.ones(len(kappa), bool)
    for _ in range(3):
        M, t, _ = fit_shifts(kappa[keep], shifts[keep])
        resid = shifts - kappa @ M.T - t
        keep = inliers(resid)
    return {**decompose(M, rotation_prior, flip_cols), "M": M.tolist(), "inliers": keep,
            "resid": resid}


def c12_ab(c12: float, phi12_deg: float) -> tuple[float, float]:
    """Astigmatism as the viewer's two components (C12·cos 2φ12, C12·sin 2φ12), Å."""
    p = 2 * math.radians(phi12_deg)
    return c12 * math.cos(p), c12 * math.sin(p)


def bootstrap_sigma(kappa: np.ndarray, shifts: np.ndarray, geometry: dict, n: int = 200,
                    higher: bool = True, seed: int = 0) -> dict:
    """Standard errors of the geometry over `n` resamples of the groups, each fitted with the
    handedness and the twin of `geometry` (and, with `higher`, the C30 of `higher_orders`)."""
    if n <= 0:
        return {}
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(n):
        i = rng.integers(0, len(kappa), len(kappa))
        b = fit_geometry(kappa[i], shifts[i], geometry["rotation_deg"], geometry["flip_cols"])
        a, bb = c12_ab(b["c12"], b["phi12_deg"])
        row = {"c10": b["c10"], "c12": b["c12"], "rotation_deg": b["rotation_deg"],
               "c12a": a, "c12b": bb,
               "phi12_deg": _wrap_deg(2 * (b["phi12_deg"] - geometry["phi12_deg"])) / 2}
        if higher:
            row["c30"] = higher_orders(kappa[i], shifts[i], b)["c30"]
        boot.append(row)
    return {k: float(np.std([r[k] for r in boot])) for k in boot[0]}


def _higher_order_basis(a: np.ndarray) -> np.ndarray:
    """(G, 2, 5) shift fields of unit C30, C21 (x, y) and C23 (cos, sin) at scan-frame tilts `a`
    (rad): the gradients (Å) of α⁴/4, α³cos(φ−φ21)/3 and α³cos 3(φ−φ23)/3."""
    ax, ay = a[:, 0], a[:, 1]
    a2 = ax**2 + ay**2
    z2 = (ax + 1j * ay) ** 2
    cols = [(a2 * ax, a2 * ay),                                   # C30
            ((2 * ax * ax + a2) / 3, 2 * ax * ay / 3),            # C21 along x
            (2 * ax * ay / 3, (2 * ay * ay + a2) / 3),            # C21 along y
            (z2.real, -z2.imag), (z2.imag, z2.real)]              # C23 cos, sin
    return np.stack([np.stack(c, axis=1) for c in cols], axis=2)


def higher_orders(kappa: np.ndarray, shifts: np.ndarray, geometry: dict) -> dict:
    """A diagnostic, not a correction: the shifts of the groups `geometry` kept, fitted with a
    general linear term plus the gradients of C30, C21 and C23 in its scan frame.

    At low spatial frequency a vBF image moves by ∇χ(k)/2π whatever χ is, so this measures how far
    the surface departs from a quadratic one (probe aberrations, or a radial distortion of the
    diffraction pattern on the detector, which looks the same). Parallax cannot use it: it keeps
    χ(k ± q) to first order in q, and only for quadratic χ is the dropped second-order term,
    ½ qᵀH q, the same for every bright-field pixel. With C30, C21 or C23 the Hessian H(k) varies
    over the disk, so no shift aligns the vBF images at higher q (Varnavides et al., Microsc.
    Microanal. 32(2) ozaf139, eq. 9 and Fig. 2); direct ptychography handles them."""
    keep = geometry["inliers"]
    b = _rot(geometry["rotation_deg"]) @ np.diag([1.0, -1.0 if geometry["flip_cols"] else 1.0])
    a = kappa[keep] @ b.T
    g = len(a)
    cols = []
    for i in range(2):                                             # general linear (4)
        for j in range(2):
            c = np.zeros((g, 2))
            c[:, i] = a[:, j]
            cols.append(c)
    cols += list(np.moveaxis(_higher_order_basis(a), 2, 0))         # 5 higher-order fields
    cols += [np.tile([1.0, 0.0], (g, 1)), np.tile([0.0, 1.0], (g, 1))]   # translation
    design = np.stack([c.reshape(-1) for c in cols], axis=1)
    x, *_ = np.linalg.lstsq(design, shifts[keep].reshape(-1), rcond=None)
    resid = (shifts[keep].reshape(-1) - design @ x).reshape(-1, 2)
    lin = decompose(x[:4].reshape(2, 2) @ b, geometry["rotation_deg"], geometry["flip_cols"])
    c30, c21x, c21y, c23c, c23s = x[4:9]
    return {"c10": lin["c10"], "c12": lin["c12"], "phi12_deg": lin["phi12_deg"],
            "rotation_deg": lin["rotation_deg"], "flip_cols": lin["flip_cols"],
            "c30": float(c30), "c21": float(math.hypot(c21x, c21y)),
            "phi21_deg": math.degrees(math.atan2(c21y, c21x)),
            "c23": float(math.hypot(c23c, c23s)),
            "phi23_deg": math.degrees(math.atan2(c23s, c23c)) / 3,
            "resid": resid}


def model_shifts(ab: dict, kappa: np.ndarray, **override) -> np.ndarray:
    """The shift field (Å, no translation) of `ab` (a `fit_geometry` or `higher_orders` result;
    any entry overridden by keyword) at raw-frame tilts `kappa`: S·a plus any higher orders at a,
    with a = R(θ)·diag(1, ±1)·κ the tilt in the scan frame."""
    ab = {**ab, **override}
    a = kappa @ (_rot(ab["rotation_deg"]) @ np.diag([1.0, -1.0 if ab["flip_cols"] else 1.0])).T
    p = 2 * math.radians(ab["phi12_deg"])
    sym = ab["c10"] * np.eye(2) + ab["c12"] * np.array([[math.cos(p), math.sin(p)],
                                                      [math.sin(p), -math.cos(p)]])
    p21, p23 = math.radians(ab.get("phi21_deg", 0.0)), 3 * math.radians(ab.get("phi23_deg", 0.0))
    c21, c23 = ab.get("c21", 0.0), ab.get("c23", 0.0)
    coef = np.array([ab.get("c30", 0.0), c21 * math.cos(p21), c21 * math.sin(p21),
                     c23 * math.cos(p23), c23 * math.sin(p23)])
    return a @ sym.T + _higher_order_basis(a) @ coef


# ── 5. the variance loss ───────────────────────────────────────────────────────

def variance_loss(images: torch.Tensor, shift_fields: list[np.ndarray], scan_sampling: float,
                  lowpass: float | None = None, spec: torch.Tensor | None = None) -> np.ndarray:
    """For each (G, 2) field of engine shifts (Å): the spread across the vBF images moved by them
    (sub-pixel, in Fourier space; low-passed at `lowpass` 1/Å), relative to their total variance,
    over the part of the scan that no shift wraps into. Smallest where the shifts align the
    images; 1 − loss is the "bright-field consistency" (quantem's `residual_loss`)."""
    g, ny, nx = images.shape
    dev = images.device
    qy, qx = _freqs((ny, nx), dev)
    spec = torch.fft.fft2(images) if spec is None else spec
    if lowpass:
        sigma = 0.5 * lowpass * scan_sampling                   # cycles per scan px
        spec = spec * torch.exp(-0.5 * (qy**2 + qx**2) / sigma**2).to(torch.float32)
    out = []
    for field_ in shift_fields:
        sh = np.asarray(field_) / scan_sampling
        sh = sh - sh.mean(0)
        mrg = int(math.ceil(np.abs(sh).max())) + 2
        if 2 * mrg >= min(ny, nx) - 4:
            out.append(np.nan)
            continue
        moved = torch.fft.ifft2(spec * _ramp(torch.as_tensor(-sh, device=dev), qy, qx)).real
        a = moved[:, mrg:ny - mrg, mrg:nx - mrg]
        out.append(float(a.var(dim=0, unbiased=False).mean() / a.var(unbiased=False)))
    return np.asarray(out)


# ── the whole calibration ──────────────────────────────────────────────────────

_GEOMETRY = ("c10", "c12", "phi12_deg", "rotation_deg", "flip_cols", "M")
_HIGHER = ("c10", "c12", "phi12_deg", "rotation_deg", "flip_cols", "c30", "c21", "phi21_deg",
           "c23", "phi23_deg")


@dataclass
class Calibration:
    disk: Disk
    scan: tuple[int, int]
    energy: float
    semiangle: float
    angular_sampling: float
    scan_sampling: float
    geometry: dict          # C10, C12/φ12, θ, flip (and M): the parallax geometry
    higher_orders: dict     # diagnostic only (`higher_orders`): C10 with C30, C21/φ21, C23/φ23
    sigma: dict             # bootstrap standard errors over the groups
    shift_rms_px: float     # rms residual of the quadratic model over the kept groups, scan px
    higher_order_rms_px: float   # the same with the higher orders
    n_groups: int           # groups whose shifts were measured
    outliers: int           # of those, left out of the fit (correlation peak lost in the noise)
    group_size: int
    frames: int
    lowpass: float          # 1/Å, the highest frequency the shifts are measured from
    margin_px: float        # pixels closer than this to the disk edge are not used
    iterations: int
    angular_sampling_derived: bool = False   # semiangle / fitted disk radius (none was given)
    descan: dict = field(default_factory=dict)    # the disk's drift over the scan (`descan`)
    loss: dict = field(default_factory=dict)
    refine: dict = field(default_factory=dict)    # C10 on the lattice (`refine_c10`)
    verdict: dict = field(default_factory=dict)   # `verdict`
    timings: dict = field(default_factory=dict)

    @property
    def detector_shape(self) -> tuple[int, int]:
        return self.disk.shape

    @property
    def depth_of_field(self) -> float:
        return _electron_wavelength(self.energy) / (self.semiangle * 1e-3) ** 2

    def astigmatism_significant(self) -> bool:
        return self.geometry["c12"] > 3 * self.sigma.get("c12", 0.0)

    @property
    def c10(self) -> float:
        """The C10 the reconstruction gets: refined on the lattice when that ran and found a
        clear maximum, else the shift fit's."""
        return self.refine["best_c10"] if self.refine.get("used") else self.geometry["c10"]

    def settings(self) -> dict:
        """The `parallax:` YAML settings (`live4d.parallax.settings`): the acquisition values
        given plus the geometry measured; C12 only when significant."""
        g = self.geometry
        out = {"enabled": True, "energy": float(self.energy), "semiangle": float(self.semiangle),
               "angular_sampling": round(float(self.angular_sampling), 5),
               "scan_sampling": float(self.scan_sampling), "defocus": round(float(self.c10), 1),
               "rotation": round(float(g["rotation_deg"]), 3),
               "center": [round(float(c), 2) for c in self.disk.center],
               "flip_cols": bool(g["flip_cols"])}
        if self.astigmatism_significant():
            out.update(c12=round(float(g["c12"]), 1), phi12=round(float(g["phi12_deg"]), 2))
        return out

    def flags(self) -> list[str]:
        """The legacy `run.py` flags: the acquisition values given plus the geometry measured."""
        det = self.detector_shape
        g = self.geometry
        f = ["--binned"] if tuple(det) == (96, 96) else ["--detector", str(det[0]), str(det[1])]
        f += ["--scan", str(self.scan[0]), str(self.scan[1]), "--energy", f"{self.energy:g}",
              "--semiangle", f"{self.semiangle:g}", "--angular-sampling",
              f"{self.angular_sampling:g}", "--scan-sampling", f"{self.scan_sampling:g}",
              f"--defocus={self.c10:.0f}", f"--rotation={g['rotation_deg']:.2f}",
              "--center", f"{self.disk.center[0]:.2f}", f"{self.disk.center[1]:.2f}"]
        if g["flip_cols"]:
            f.append("--flip-cols")
        if self.astigmatism_significant():
            f += [f"--c12={g['c12']:.0f}", f"--phi12={g['phi12_deg']:.1f}"]
        return f


# A fit is valid with an rms residual below this (scan px), a rotation known to within this (°),
# and a variance loss below that of the unshifted images.
VALID_RMS_PX = 0.5
VALID_SIGMA_ROTATION_DEG = 1.0
MAX_OUTLIER_FRACTION = 0.3
DESCAN_WARN_FRACTION = 0.03     # of the disk radius (≈ 1 px binned, 2 px unbinned on an ARINA)


def fit_reasons(rms_px: float, sigma: dict, outliers: int, n_groups: int,
                loss: dict | None = None) -> list[str]:
    """Why a shift fit cannot be used (empty: it can): the checks of `verdict`, shared with the
    live fit (`live4d.parallax.autotune`)."""
    reasons = []
    if not np.isfinite(rms_px) or rms_px >= VALID_RMS_PX:
        reasons.append(f"the shifts do not follow the parallax model: rms residual "
                       f"{rms_px:.2f} scan px (valid below {VALID_RMS_PX})")
    s_rot = sigma.get("rotation_deg")
    if s_rot is not None and not s_rot < VALID_SIGMA_ROTATION_DEG:
        reasons.append(f"the rotation is undetermined: ±{s_rot:.2f}° (valid below "
                       f"{VALID_SIGMA_ROTATION_DEG}°)")
    if n_groups and outliers > MAX_OUTLIER_FRACTION * n_groups:
        reasons.append(f"{outliers} of {n_groups} groups lost their correlation peak")
    if loss and not loss["geometry"] < loss["no_shift"]:
        reasons.append(f"moving the images by the fitted shifts does not align them (variance "
                       f"loss {loss['geometry']:.3f}, unshifted {loss['no_shift']:.3f})")
    return reasons


def verdict(cal: Calibration) -> dict:
    """Whether the measured geometry can be used, and if not why and what to record instead:
    `valid`, `reasons` (each failed check), `warnings` (usable, but look) and `advice`."""
    warnings, advice = [], []
    g = cal.geometry
    edge_px = abs(g["c10"]) * cal.semiangle * 1e-3 / cal.scan_sampling
    reasons = fit_reasons(cal.shift_rms_px, cal.sigma, cal.outliers, cal.n_groups, cal.loss)
    if edge_px < 1.0:
        warnings.append(
            f"the shifts are small: |C10|·α = {edge_px:.2f} scan px at the disk edge")
    dsc = cal.descan
    if dsc.get("valid") and dsc["fraction_of_radius"] > DESCAN_WARN_FRACTION:
        warnings.append(f"the disk drifts by {dsc['drift_px']:.2f} detector px over the scan "
                        f"({100 * dsc['fraction_of_radius']:.0f}% of its radius): correct the "
                        f"descan (pivot points / descan compensation) before a live run")
    if cal.angular_sampling_derived:
        warnings.append(f"angular sampling {cal.angular_sampling:.4f} mrad/px was derived from "
                        f"the nominal semiangle {cal.semiangle:g} mrad and the disk radius "
                        f"{cal.disk.radius:.2f} px: C10 and C12 scale with it")
    if reasons:
        # ≥ 2 scan px of shift at the disk edge and ≥ 10 depths of field
        want = max(2.0 * cal.scan_sampling / (cal.semiangle * 1e-3), 10 * cal.depth_of_field)
        advice = [f"record again at a larger defocus (|C10| ≥ {want:.0f} Å: ≥ 2 scan px of shift "
                  f"at the disk edge and ≥ 10 depths of field), over an aperiodic area "
                  f"(amorphous support, a specimen edge, particles on a film)",
                  "near focus on a periodic crystal the vBF images are not rigidly shifted copies "
                  "(bend contours, dynamical diffraction): calibrate elsewhere and keep the "
                  "rotation, flip and centre, then set the defocus from the live image"]
    return {"valid": not reasons, "reasons": reasons, "warnings": warnings, "advice": advice}


def calibrate(batches: Batches, scan: tuple[int, int], energy: float, semiangle: float,
              angular_sampling: float | None, scan_sampling: float, *,
              rotation_prior: float | None = None, flip_cols: bool | None = None,
              group: int | None = None, mean_every: int = 8, lowpass: float | None = None,
              tol: float = 0.01, max_iterations: int = 30, loss: bool = True,
              bootstrap: int = 200, refine: bool = False,
              refine_band: tuple[float, float] | None = None, refine_span: float | None = None,
              descan_block: int | None = None, device: str = "cpu", log=print) -> Calibration:
    """The whole calibration (module docstring). Without `angular_sampling` (mrad/px) it is the
    semiangle over the fitted disk radius. `lowpass` (1/Å) limits the spatial frequencies the
    shifts are measured from, and with them the band at the disk edge whose pixels are not used
    (`bf_groups`); by default 15% of the disk radius, at most the scan's Nyquist. `flip_cols`
    fixes the handedness (default: measured). `refine`: C10 on the lattice (`refine_c10`, with
    `refine_band` and `refine_span`; opt-in)."""
    t0 = time.perf_counter()
    mean, n_mean, top = mean_pattern(batches, mean_every)
    disk = fit_disk(mean, top, n_mean)
    derived = angular_sampling is None
    if derived:
        angular_sampling = semiangle / disk.radius
    t1 = time.perf_counter()
    dk = angular_sampling * 1e-3 / _electron_wavelength(energy)      # 1/Å per detector px
    if lowpass is None:
        lowpass = 0.15 * disk.radius * dk
    lowpass = min(lowpass, 0.5 / scan_sampling)
    margin = 1.0 + lowpass / dk
    # by default about 256 groups and, for counted data, each collecting at least ~1e6 electrons
    # over the scan, enough for a clean correlation peak (binned Gd2O3 scan: 3x3 px, ~2e6); at a
    # lower dose still about 32 groups, whose noisy shifts the verdict then judges
    min_px = 1
    if np.isfinite(top):
        per_px = float(np.median(mean[_disk_mask(disk)])) * scan[0] * scan[1]
        usable = math.pi * max(disk.radius - margin, 1.0) ** 2
        min_px = max(1, min(math.ceil(1e6 / max(per_px, 1.0)), int(usable / 32)))
    groups = bf_groups(disk, group, margin=margin, min_px=min_px)
    if len(groups.starts) < 12:
        raise ValueError(f"only {len(groups.starts)} groups lie {margin:.1f} px inside the disk "
                         f"edge: lower the low-pass or the group size")
    passed = scan_images(batches, groups, tuple(scan), disk)
    placed = passed.placed
    if placed < 0.9 * scan[0] * scan[1]:
        log(f"[calibrate] WARNING: only {placed} of {scan[0] * scan[1]} scan positions have a frame")
    t2 = time.perf_counter()
    images = normalized(passed.stack, device)
    kappa = groups.offsets * angular_sampling * 1e-3                 # rad
    d, iterations = measure_shifts(images, kappa, lowpass=lowpass * scan_sampling, tol=tol,
                                   max_iterations=max_iterations)
    shifts = -d * scan_sampling                                      # engine shifts, Å
    geo = fit_geometry(kappa, shifts, rotation_prior, flip_cols)
    ho = higher_orders(kappa, shifts, geo)
    sigma = bootstrap_sigma(kappa, shifts, geo, bootstrap)
    t3 = time.perf_counter()
    keep = geo["inliers"]
    rms = lambda r: float(np.sqrt((r ** 2).sum(1).mean()) / scan_sampling)   # noqa: E731
    cal = Calibration(disk=disk, scan=tuple(scan), energy=energy, semiangle=semiangle,
                      angular_sampling=angular_sampling, scan_sampling=scan_sampling,
                      geometry={k: geo[k] for k in _GEOMETRY},
                      higher_orders={k: ho[k] for k in _HIGHER}, sigma=sigma,
                      shift_rms_px=rms(geo["resid"][keep]), higher_order_rms_px=rms(ho["resid"]),
                      n_groups=len(kappa), outliers=int((~keep).sum()), group_size=groups.size,
                      frames=placed, lowpass=lowpass, margin_px=margin, iterations=iterations,
                      angular_sampling_derived=derived,
                      descan=descan(passed.centroid, disk.radius, angular_sampling, descan_block))
    if loss:
        cal.loss = loss_scan(cal, images, kappa)
    t4 = time.perf_counter()
    if refine:
        cal.refine = refine_c10(batches, cal, refine_band, refine_span, device=device)
    cal.verdict = verdict(cal)
    cal.timings = {"mean_pattern_s": t1 - t0, "vbf_stack_s": t2 - t1, "shifts_fit_s": t3 - t2,
                   "loss_s": t4 - t3, "refine_s": time.perf_counter() - t4}
    cal._mean, cal._images, cal._kappa, cal._shifts, cal._keep = mean, images, kappa, shifts, keep
    cal._t = shifts[keep].mean(0) - model_shifts(cal.geometry, kappa[keep]).mean(0)
    return cal


def loss_scan(cal: Calibration, images: torch.Tensor, kappa: np.ndarray) -> dict:
    """An image-based check of the measurement: the variance loss of the groups (low-passed like
    the shifts) for the geometry along C10 and θ, for the other handedness at every rotation,
    without shifts, and with the higher orders. The minima along C10 and θ should sit at the
    geometry measured."""
    spec = torch.fft.fft2(images)
    g = cal.geometry
    span = max(6 * cal.depth_of_field, 0.5 * abs(g["c10"]))
    c10s = g["c10"] + np.linspace(-span, span, 31)
    rots = g["rotation_deg"] + np.linspace(-8, 8, 33)
    other = np.arange(-180, 180, 10.0)
    vl = lambda fields: variance_loss(images, fields, cal.scan_sampling,   # noqa: E731
                                      cal.lowpass, spec)
    l_c10 = vl([model_shifts(g, kappa, c10=c) for c in c10s])
    l_rot = vl([model_shifts(g, kappa, rotation_deg=r) for r in rots])
    l_other = vl([model_shifts(g, kappa, rotation_deg=r, flip_cols=not g["flip_cols"])
                  for r in other])
    fit, higher, none = vl([model_shifts(g, kappa), model_shifts(cal.higher_orders, kappa),
                            np.zeros_like(kappa)])
    return {"geometry": float(fit), "with_higher_orders": float(higher), "no_shift": float(none),
            "c10": c10s.tolist(), "loss_c10": l_c10.tolist(),
            "rotation": rots.tolist(), "loss_rotation": l_rot.tolist(),
            "other_rotation": other.tolist(), "loss_other_handedness": l_other.tolist(),
            "best_c10": float(c10s[np.nanargmin(l_c10)]),
            "best_rotation": float(rots[np.nanargmin(l_rot)]),
            "best_other_handedness": float(np.nanmin(l_other))}


# ── 7. C10 on the lattice ──────────────────────────────────────────────────────

def engine_geometry(cal: Calibration, c10: float | None = None, upsampling: int = 1):
    """The engine's `ParallaxGeometry` for the calibrated geometry, as its `run.py` flags build it
    (C12 only when significant), with C10 replaced by `c10`."""
    g = cal.geometry
    c12 = g["c12"] if cal.astigmatism_significant() else 0.0
    return preprocess_geometry(
        det_shape=tuple(cal.detector_shape), scan_shape=tuple(cal.scan),
        scan_sampling=(cal.scan_sampling, cal.scan_sampling), energy=cal.energy,
        semiangle_cutoff=cal.semiangle,
        angular_sampling=(cal.angular_sampling, cal.angular_sampling),
        aberration_coefs={"C10": g["c10"] if c10 is None else c10, "C12": c12,
                          "phi12": math.radians(g["phi12_deg"])},
        rotation_angle=math.radians(g["rotation_deg"]), upsampling_factor=upsampling,
        probe_center=tuple(cal.disk.center), flip_cols=g["flip_cols"])


def bright_field_values(batches: Batches, pixels: np.ndarray, scan: tuple[int, int],
                        edge: int = 128) -> tuple[tuple[int, int], np.ndarray]:
    """The bright-field `pixels` (flat indices into a frame) of the frames in the central
    ≤ edge × edge positions of the scan, each pixel's mean over them removed (the readout's DC
    correction on a complete scan): ((ny, nx) of the region, (ny·nx, M) float32)."""
    ny, nx = scan
    edge = max(16, min(edge, int(math.sqrt(5e7 / max(len(pixels), 1)))))   # ≤ 200 MB
    cy, cx = min(ny, edge), min(nx, edge)
    y0, x0 = (ny - cy) // 2, (nx - cx) // 2
    vals = np.zeros((cy * cx, len(pixels)), np.float32)
    seen = np.zeros(cy * cx, bool)
    for ids, frames in batches(1):
        keep = ids < ny * nx
        iy, ix = np.divmod(ids[keep], nx)
        inside = (iy >= y0) & (iy < y0 + cy) & (ix >= x0) & (ix < x0 + cx)
        if inside.any():
            loc = (iy[inside] - y0) * cx + (ix[inside] - x0)
            vals[loc] = frames.reshape(len(frames), -1)[keep][inside][:, pixels]
            seen[loc] = True
    vals[seen] -= vals[seen].mean(0)
    return (cy, cx), vals


def _deposit(vals: torch.Tensor, region: tuple[int, int], shifts: np.ndarray, upsampling: int,
             chunk: int = 2048) -> torch.Tensor:
    """The engine's deposit: each position's bright-field pixels `vals` at their integer
    `shifts` on the ×`upsampling` grid, wrapped on the region's torus."""
    cy, cx = region
    nyu, nxu = cy * upsampling, cx * upsampling
    dev = vals.device
    sy = torch.as_tensor(shifts[:, 0], dtype=torch.long, device=dev)
    sx = torch.as_tensor(shifts[:, 1], dtype=torch.long, device=dev)
    out = torch.zeros(nyu * nxu, dtype=torch.float32, device=dev)
    for s in range(0, cy * cx, chunk):
        pos = torch.arange(s, min(s + chunk, cy * cx), device=dev)
        oy = ((pos // cx) * upsampling)[:, None] + sy[None, :]
        ox = ((pos % cx) * upsampling)[:, None] + sx[None, :]
        out.index_add_(0, ((oy % nyu) * nxu + (ox % nxu)).reshape(-1),
                       vals[s:s + len(pos)].reshape(-1))
    return out.view(nyu, nxu)


def _lattice_prominence(vals: torch.Tensor, region: tuple[int, int], shifts: np.ndarray,
                        upsampling: int, window: torch.Tensor, rings: torch.Tensor,
                        n_rings: int, top: float = 1e-3) -> float:
    """How far the sharpest spots of the reconstruction's power spectrum stand above its diffuse
    background in the band: the mean of the top `top` fraction of the band's pixels, each divided
    by its ring's median power (`rings`: ring index per pixel, −1 outside the band).

    Diffuse power (shot noise, amorphous detail, aliases of the low frequencies left by
    misalignment) has speckle statistics, whose top/median ratio is the same at any level: only
    sharp spots, a lattice's reflections, raise it. Each output pixel is divided by the number of
    bright-field pixels in its sub-pixel phase class (the U×U classes the shifts fall in modulo U),
    so uneven coverage of the classes (e.g. all in one at C10 ≈ 0) adds no comb. NaN when a class
    is empty."""
    u = upsampling
    cy, cx = region
    count = np.bincount((shifts[:, 0] % u) * u + (shifts[:, 1] % u), minlength=u * u)
    if (count == 0).any():
        return float("nan")
    yy, xx = np.indices((cy * u, cx * u))
    norm = torch.as_tensor((1.0 / count[(yy % u) * u + (xx % u)]).astype(np.float32),
                           device=vals.device)
    spec = torch.fft.fft2(_deposit(vals, region, shifts, u) * norm * window)
    p = (spec.real ** 2 + spec.imag ** 2)[rings >= 0]
    r = rings[rings >= 0]
    med = torch.stack([p[r == k].median() for k in range(n_rings)])
    rel = p / med[r].clamp_min(1e-30)
    k = max(8, int(top * rel.numel()))
    return float(torch.topk(rel, k).values.mean())


def refine_c10(batches: Batches, cal: Calibration, band: tuple[float, float] | None = None,
               span: float | None = None, upsampling: int = 4, edge: int = 128,
               device: str = "cpu") -> dict:
    """C10 where a lattice is sharpest. The shifts are measured below `cal.lowpass`, where
    whatever dominates the low frequencies sets the focus: on a support film with particles, the
    film. Particles sit about a radius off it, and their lattice is what upsampling is for. So:
    reconstruct the central ≤ edge² positions at ×`upsampling` (the engine's own geometry and
    rounding) for C10 over the fit ± `span` (on the fit's side of zero), and keep the C10 whose
    power spectrum shows the most prominent lattice spots (`_lattice_prominence`) in `band` (1/Å;
    default from the scan's Nyquist frequency to 0.95× the scan frequency, what only upsampling
    recovers), less disks about the scan lattice's reciprocal points (±1/step), where the
    strongest aliases of the low frequencies land. Coarse steps of one depth of field λ/α², then
    quarter steps about the best.

    What it maximizes is the lattice contrast of the reconstruction. Reconstructed at C10′, the
    image transfers frequency q about as sin(πλC10′q²), so the best C10′ for a lattice can lie
    up to ~half a depth of field from its plane, on the side where its reflections transfer
    better.

    `used` is false when the maximum lies at the end of the range (widen `span`) or no C10 stands
    out (no lattice above the diffuse background, e.g. an amorphous specimen): `--defocus` then
    keeps the shift fit."""
    g = cal.geometry
    step = cal.scan_sampling
    lo, hi = band if band is not None else (0.5 / step, 0.95 / step)
    dof = cal.depth_of_field
    fit = g["c10"]
    span = span if span is not None else max(0.5 * abs(fit), 10 * dof)
    base = engine_geometry(cal, upsampling=upsampling)
    region, vals = bright_field_values(batches, base.bf_flat_inds, cal.scan, edge)
    vals = torch.as_tensor(vals, device=device)
    nyu, nxu = region[0] * upsampling, region[1] * upsampling
    fy = np.fft.fftfreq(nyu, step / upsampling)[:, None]
    fx = np.fft.fftfreq(nxu, step / upsampling)[None, :]
    q = np.hypot(fy, fx)
    keep = (q >= lo) & (q < hi)
    r_alias = max(cal.lowpass, 0.15 / step)
    for ky in (-1, 0, 1):
        for kx in (-1, 0, 1):
            if ky or kx:
                keep &= np.hypot(fy - ky / step, fx - kx / step) > r_alias
    n_rings = 16
    ring = np.minimum(((q - lo) / (hi - lo) * n_rings).astype(int), n_rings - 1)
    ring = np.where(keep, ring, -1)
    present = np.unique(ring[ring >= 0])
    ring = np.where(ring >= 0, np.searchsorted(present, ring), -1)     # drop rings left empty
    rings = torch.as_tensor(ring, device=device)
    window = torch.as_tensor(np.outer(np.hanning(nyu), np.hanning(nxu)).astype(np.float32),
                             device=device)

    prominence: dict[float, float] = {}

    def at(c: float) -> float:
        c = round(float(c), 3)
        if c not in prominence:
            geo = engine_geometry(cal, c, upsampling)
            assert np.array_equal(geo.bf_flat_inds, base.bf_flat_inds)
            prominence[c] = _lattice_prominence(vals, region, geo.shifts, upsampling, window,
                                                rings, len(present))
        return prominence[c]

    n = int(math.ceil(span / dof))
    coarse = fit + dof * np.arange(-n, n + 1)
    coarse = coarse[coarse * np.sign(fit) > dof]                  # the fit's side of zero
    values = np.array([at(c) for c in coarse])
    best = coarse[int(np.nanargmax(values))]
    for c in best + dof / 4 * np.arange(-4, 5):
        at(c)
    cs = np.array(sorted(prominence))
    p = np.array([prominence[c] for c in cs])
    best = float(cs[np.nanargmax(p)])
    at_edge = best < coarse.min() + 0.5 * dof or best > coarse.max() - 0.5 * dof
    # stands out: the best prominence is well above the curve's typical (speckle-only) level
    clear = bool(np.nanmax(p) > 1.5 * np.nanmedian(p))
    at_fit = at(fit)
    return {"band": [lo, hi], "upsampling": upsampling, "region": list(region),
            "alias_radius": r_alias, "c10": cs.tolist(), "prominence": p.tolist(),
            "best_c10": best, "fit_c10": fit, "gain": float(np.nanmax(p) / at_fit),
            "at_edge": bool(at_edge), "clear": clear, "used": bool(clear and not at_edge)}

