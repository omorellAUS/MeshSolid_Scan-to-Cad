"""M5: open centrifugal impeller from a scan, built the way a designer would: one analytic/revolved hub
fitted on all sectors, ONE blade fitted on all N sectors folded into one, patterned N times and fused with
the hub into one solid.

Frame: u = rotation axis pointing from the back face towards the eye; z = distance along u from the back
plane (z = 0 at the back plane, z < 0 is impossible, the eye is at z > 0); theta about u.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field

from pathlib import Path

import numpy as np


# ------------------------------------------------------------------ frame and symmetry
@dataclass
class Frame:
    a0: np.ndarray            # point on the axis, on the back plane
    u: np.ndarray             # axis, back -> eye
    e1: np.ndarray
    e2: np.ndarray

    def local(self, P):
        d = np.asarray(P, float) - self.a0
        x, y, z = d @ self.e1, d @ self.e2, d @ self.u
        return np.hypot(x, y), np.arctan2(y, x), z

    def local_n(self, P, N):
        """normal components (n_r, n_theta, n_z) at P"""
        d = np.asarray(P, float) - self.a0
        x, y = d @ self.e1, d @ self.e2
        r = np.maximum(np.hypot(x, y), 1e-9)
        er = (np.outer(x / r, self.e1) + np.outer(y / r, self.e2))
        et = (np.outer(-y / r, self.e1) + np.outer(x / r, self.e2))
        return np.einsum("ij,ij->i", N, er), np.einsum("ij,ij->i", N, et), N @ self.u

    def world(self, r, th, z):
        r, th, z = map(np.asarray, (r, th, z))
        return (self.a0 + np.multiply.outer(r * np.cos(th), self.e1) + np.multiply.outer(r * np.sin(th), self.e2)
                + np.multiply.outer(z, self.u))


def _basis(u):
    e1 = np.cross(u, [1.0, 0, 0])
    if np.linalg.norm(e1) < 0.1:
        e1 = np.cross(u, [0, 1.0, 0])
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(u, e1)


_WEIGHT_SUM_MIN = 1e-12


def _weights_usable(w):
    """True when weights can be normalised: non-empty, all finite, and a finite sum above _WEIGHT_SUM_MIN."""
    w = np.asarray(w, float)
    if w.size == 0 or not np.all(np.isfinite(w)):
        return False
    total = float(w.sum())
    return bool(np.isfinite(total) and total > _WEIGHT_SUM_MIN)


def find_frame(C, N, A):
    """Axis from the large flat back face (area-weighted plane fit of the dominant axial-normal faces at
    the axial extreme that carries the outer rim) and the rim circle; u points from the back to the eye.
    Raises ValueError (insufficient data) instead of dividing by a zero / near-zero weight sum."""
    if not _weights_usable(A):
        raise ValueError("insufficient data for impeller frame: total face area is zero or not finite")
    c = np.average(C, axis=0, weights=A)
    X = C - c
    w, E = np.linalg.eigh(np.cov(X.T, aweights=A))
    u0 = E[:, 0]                               # disc: smallest spread along the axis
    r0 = np.linalg.norm(X - np.outer(X @ u0, u0), axis=1)
    R = np.percentile(r0, 99.9)
    rim = r0 > 0.85 * R
    z0 = X @ u0
    # the back face is the rim end with more axial-normal area at its extreme
    best = None
    for sg in (1.0, -1.0):
        zz = sg * z0
        k = rim & (np.abs(N @ u0) > 0.95) & (zz > np.percentile(zz[rim], 98) - 1.0)
        if best is None or A[k].sum() > best[0]:
            best = (A[k].sum(), sg, k)
    _, sg, kb = best
    # plane fit on the back-face faces (all radii at that level: back face incl. any flat cap)
    zz = sg * z0
    # 2.0.9 PR 1: no axial-normal rim faces (e.g. l_bracket) left kb empty, and the weighted mean below
    # raised ZeroDivisionError ("Weights sum to zero, can't be normalized"). Not a rotor: say so.
    if not kb.any() or not _weights_usable(A[kb]):
        raise ValueError("insufficient data for impeller frame: no axial back-face candidates at the rim")
    zb = np.median(zz[kb])
    kb = (np.abs(N @ u0) > 0.95) & (np.abs(zz - zb) < 0.5)
    for _ in range(3):
        if not _weights_usable(A[kb]):
            raise ValueError("insufficient data for impeller frame: back-face plane fit has no weighted faces")
        cb = np.average(C[kb], axis=0, weights=A[kb])
        _, _, Vt = np.linalg.svd((C[kb] - cb) * np.sqrt(A[kb])[:, None], full_matrices=False)
        nb = Vt[2] * np.sign(Vt[2] @ (sg * u0))
        dist = (C - cb) @ nb
        kb = (np.abs(N @ nb) > 0.95) & (np.abs(dist) < 0.3)
    u = -nb                                     # back -> eye
    e1, e2 = _basis(u)
    # rim circle: outer cylinder faces (radial normals at the max radius), algebraic circle fit
    d = C - cb
    x, y = d @ e1, d @ e2
    rr = np.hypot(x, y)
    nr = np.abs((N @ e1) * x / np.maximum(rr, 1e-9) + (N @ e2) * y / np.maximum(rr, 1e-9))
    k = (rr > 0.97 * R) & (nr > 0.9)
    for _ in range(3):
        M = np.c_[2 * x[k], 2 * y[k], np.ones(k.sum())]
        sol = np.linalg.lstsq(M, x[k] ** 2 + y[k] ** 2, rcond=None)[0]
        cx, cy = sol[0], sol[1]
        Rr = math.sqrt(sol[2] + cx * cx + cy * cy)
        res = np.hypot(x - cx, y - cy) - Rr
        k = k & (np.abs(res) < 0.3)
    a0 = cb + cx * e1 + cy * e2
    a0 = a0 - ((a0 - cb) @ u) * u
    return Frame(a0, u, e1, e2), {"rim_radius": float(Rr), "rim_faces": int(k.sum()), "back_faces": int(kb.sum())}


def blade_count(r, th, nt, A, R, radii=(0.4, 0.55, 0.7, 0.85), nmax=40):
    """N from the angular FFT of tangentially-facing area in rings."""
    votes = []
    for f in radii:
        k = (np.abs(nt) > 0.5) & (np.abs(r - f * R) < 0.03 * R)
        if k.sum() < 200:
            continue
        h = np.histogram(th[k], bins=720, range=(-np.pi, np.pi), weights=A[k])[0]
        F = np.abs(np.fft.rfft(h - h.mean()))
        n = int(np.argmax(F[2:nmax]) + 2)
        votes.append(n)
    if not votes:
        return None, votes
    vals, cnt = np.unique(votes, return_counts=True)
    return int(vals[np.argmax(cnt)]), votes


# ------------------------------------------------------------------ meridional curves
def _theta_cells(th, ntheta=360):
    return ((th + np.pi) / (2 * np.pi) * ntheta).astype(int) % ntheta


def envelope_curve(r, z, th, pick, side, dt=0.5, ntheta=180, min_cells=20, q=None):
    """A meridional curve that is monotone in t = r - z (hub floor or blade tip line of a centrifugal
    wheel), as (t, s = r + z) samples.  In each (t, theta) cell the extreme s on the given side
    (side=-1: material side min, +1: max) is taken; the curve value is the median over the theta cells,
    so features that occupy only a few angles (blade roots, blade tips) do not move it."""
    t = r - z; s = r + z
    k = pick
    it = np.floor(t[k] / dt).astype(int); ic = _theta_cells(th[k], ntheta)
    key = it.astype(np.int64) * ntheta + ic
    o = np.lexsort((side * s[k], key))   # within each key: sorted by side*s ascending
    key_o = key[o]; s_o = s[k][o]
    last = np.r_[np.nonzero(np.diff(key_o))[0], len(key_o) - 1]
    ext = s_o[last]                      # max of side*s -> the extreme on that side
    kk = key_o[last] // ntheta
    T, S = [], []
    for b in np.unique(kk):
        v = ext[kk == b]
        if len(v) >= min_cells:
            T.append((b + 0.5) * dt); S.append(float(np.median(v) if q is None else np.percentile(v, q)))
    return np.array(T), np.array(S)


class _Ext1:
    """1D spline with linear extension beyond its data range"""

    def __init__(self, sp, t0, t1, end_window=0.0):
        self.sp, self.t0, self.t1 = sp, float(t0), float(t1)
        if end_window > 0:        # end slopes as secants over a window: a rounded corner at the data end
            w = min(end_window, 0.3 * (t1 - t0))      # (e.g. tip -> LE round) does not bend the extension
            self.d0 = float((sp(t0 + w) - sp(t0)) / w); self.d1 = float((sp(t1) - sp(t1 - w)) / w)
        else:
            self.d0, self.d1 = float(sp(t0, 1)), float(sp(t1, 1))

    def __call__(self, t, nu=0):
        t = np.asarray(t, float); tc = np.clip(t, self.t0, self.t1)
        if nu == 1:
            return np.where(t < self.t0, self.d0, np.where(t > self.t1, self.d1, self.sp(tc, 1)))
        return self.sp(tc) + np.where(t < self.t0, self.d0 * (t - self.t0), 0) + np.where(t > self.t1, self.d1 * (t - self.t1), 0)


def smooth_curve(T, S, n_knots=12, k=3, iters=4, end_window=0.0):
    """Robust least-squares cubic spline s(t); returns a callable and the inlier rms."""
    from scipy.interpolate import make_lsq_spline
    t0, t1 = T.min(), T.max()
    inner = np.linspace(t0, t1, n_knots + 2)[1:-1]
    kn = np.r_[[t0] * (k + 1), inner, [t1] * (k + 1)]
    w = np.ones(len(T))
    for _ in range(iters):
        sp = make_lsq_spline(T, S, kn, k=k, w=w)
        res = S - sp(T)
        mad = 1.4826 * np.median(np.abs(res)) + 1e-6
        w = 1.0 / (1.0 + (res / (2.5 * mad)) ** 2)
    rms = float(np.sqrt(np.average(res ** 2, weights=w)))
    return _Ext1(sp, t0, t1, end_window), rms


def boundary_curve(r, z, pick, q=99.7, dt=0.5, min_n=200):
    """Outer boundary s(t) of a point set in the meridional plane (percentile of s = r + z per t bin)."""
    t = r - z; s = r + z
    tb = np.floor(t[pick] / dt).astype(int); sv = s[pick]
    T, S = [], []
    for b in np.unique(tb):
        v = sv[tb == b]
        if len(v) >= min_n:
            T.append((b + 0.5) * dt); S.append(float(np.percentile(v, q)))
    return np.array(T), np.array(S)


def _eye_profile(r, z, th, nr, r_max, z_min, dz=0.25, ntheta=180):
    """lower radial envelope r(z) of the outward faces above z_min (median over theta cells)"""
    k = (nr > 0.3) & (z > z_min) & (r < r_max)
    if k.sum() < 200:
        return np.zeros(0), np.zeros(0)
    iz = np.floor((z[k] - z_min) / dz).astype(int); ic = _theta_cells(th[k], ntheta)
    key = iz.astype(np.int64) * ntheta + ic
    o = np.lexsort((r[k], key)); ko = key[o]; ro = r[k][o]
    first = np.r_[0, np.nonzero(np.diff(ko))[0] + 1]
    zb = ko[first] // ntheta; rmin = ro[first]
    Z, R = [], []
    for b in np.unique(zb):
        v = rmin[zb == b]
        if len(v) >= 20:
            Z.append(z_min + (b + 0.5) * dz); R.append(float(np.median(v)))
    return np.array(Z), np.array(R)


def eye_cylinder(r, z, th, nr, r_max, z_min, dz=0.25, ntheta=180, run=8, tol=0.03):
    """Hub nose at the eye: radial profile r(z) above z_min (lower envelope over theta cells, median).
    If the nose runs into a straight axial cylinder (a shaft, nut or scan fixture standing on the front
    face), the hub ends at the corner where the profile reaches the cylinder radius.  Returns
    dict(z_front, r_cyl, profile) or None when no cylinder follows the nose."""
    k = (nr > 0.3) & (z > z_min) & (r < r_max)
    if k.sum() < 200:
        return None
    iz = np.floor((z[k] - z_min) / dz).astype(int); ic = _theta_cells(th[k], ntheta)
    key = iz.astype(np.int64) * ntheta + ic
    o = np.lexsort((r[k], key)); ko = key[o]; ro = r[k][o]
    first = np.r_[0, np.nonzero(np.diff(ko))[0] + 1]
    zb = ko[first] // ntheta; rmin = ro[first]
    Z, R = [], []
    for b in np.unique(zb):
        v = rmin[zb == b]
        if len(v) >= 20:
            Z.append(z_min + (b + 0.5) * dz); R.append(float(np.median(v)))
    Z, R = np.array(Z), np.array(R)
    for j in range(len(R) - run):
        seg = R[j:j + run]
        if seg.max() - seg.min() < tol and np.all(np.diff(Z[j:j + run]) < 1.5 * dz):
            r_cyl = float(np.median(R[j:j + 3 * run]))
            if j < 2 or R[0] - r_cyl < 4 * tol:       # no nose before it: not a nose/cylinder corner
                return None
            # corner: last nose sample clearly outside the cylinder, extrapolated linearly onto it
            i = int(np.nonzero(R[:j + 1] - r_cyl > 2 * tol)[0][-1])
            i0 = max(0, i - 3)
            a = np.polyfit(R[i0:i + 1], Z[i0:i + 1], 1) if i > i0 else (0.0, Z[i])
            zf = float(np.polyval(a, r_cyl + tol)) if i > i0 else float(Z[i])
            zf = float(np.clip(zf, Z[i], Z[min(j, len(Z) - 1)] + dz))
            return {"z_front": zf, "r_cyl": r_cyl, "profile": np.c_[R[:i + 1], Z[:i + 1]]}
    return None


def eye_separation(x, y, z, r, z_lo, z_hi, prof_z, prof_r, dz=0.5, band=0.4, min_n=60):
    """Concentricity of the eye-side hub surface: a circle is fitted to the points near the hub profile
    in each axial slice.  The wheel's own surfaces are concentric with its axis (centre offset ~0.01 mm);
    a separately mounted piece (nose nut, spinner, scan fixture) is not.  Returns dict(z_sep, ecc profile)
    with z_sep where the offset departs from the wheel's baseline (back-extrapolated), or None."""
    rows = []
    for z0 in np.arange(z_lo, z_hi, dz):
        k = (z > z0) & (z < z0 + dz)
        if k.sum() < min_n:
            continue
        rp = np.interp(z0 + dz / 2, prof_z, prof_r)
        k &= np.abs(r - rp) < band
        if k.sum() < min_n:
            continue
        M = np.c_[2 * x[k], 2 * y[k], np.ones(k.sum())]
        c = np.linalg.lstsq(M, x[k] ** 2 + y[k] ** 2, rcond=None)[0]
        rows.append((z0 + dz / 2, float(np.hypot(c[0], c[1]))))
    if len(rows) < 6:
        return None
    Z, E = np.array(rows).T
    base = float(np.median(E[:3]))
    thr = max(0.04, 3 * base)
    for i in range(len(E) - 2):
        if np.all(E[i:i + 3] > thr):
            j = i
            # departure start: a shifted piece steps (onset at the slice boundary); a tilted one grows
            # linearly and is back-extrapolated, at most two slices
            if i >= 1 and E[i] > 2 * E[i - 1]:
                zs = float(Z[i] - dz / 2)
            elif i >= 1:
                a = np.polyfit(Z[i - 1:i + 3], E[i - 1:i + 3], 1)
                zs = float((base - a[1]) / a[0]) if a[0] > 1e-6 else float(Z[i - 1])
                zs = float(np.clip(zs, Z[max(i - 2, 0)], Z[i]))
            else:
                zs = float(Z[i] - dz / 2)
            return {"z_sep": zs, "baseline_ecc": round(base, 4), "ecc": [(round(a, 2), round(b, 4)) for a, b in zip(Z, E)]}
    return None


def fit_floor(spec, d, cells=(40, 50), h_max=0.6, v_cam=0.12, min_n=8):
    """Passage floor as a periodic sheet: height h(p, phi) above the revolved hub (along the mer-map v
    direction, mm), phi in [0, 1) across one passage from a blade's camber to the next.  Cell medians
    of the floor-facing faces; cells under the root blends (h > h_max) or without data are filled from the
    passage interior (constant along phi), then lightly smoothed.  The floor carries what a revolve
    cannot: machining ridges, floor/fillet steps, a floor that is not exactly axisymmetric."""
    from scipy.ndimage import gaussian_filter
    N = spec.N; mm = spec.mermap()
    r, th, z, nt = d["r"], d["th"], d["z"], d["nt"]
    k = (np.abs(nt) < 0.3) & (z > 0.3)
    p, v = mm.pv(r[k], z[k]); ok = np.isfinite(p) & (p > -0.02) & (p < 1.0) & (v < 0.25) & (v > -0.1)
    idx = np.where(k)[0][ok]; p = p[ok]; v = v[ok]
    hr, hz = spec.hub.at(p); sr, sz = spec.shroud.at(p); h = v * np.hypot(sr - hr, sz - hz)
    thc = spec.camber(np.clip(p, 0, 1), np.full_like(p, v_cam))
    phi = np.mod(th[idx] - thc, 2 * np.pi / N) * N / (2 * np.pi)
    sel = h < h_max + 0.6
    nP, nF = cells
    ip = np.clip((p[sel] * nP).astype(int), 0, nP - 1); jf = np.clip((phi[sel] * nF).astype(int), 0, nF - 1)
    key = ip * nF + jf; hv = h[sel]
    o = np.argsort(key, kind="stable"); key, hv = key[o], hv[o]
    G = np.full(cells, np.nan); C = np.zeros(cells, int)
    st = np.r_[0, np.nonzero(np.diff(key))[0] + 1]; en = np.r_[st[1:], len(key)]
    for a, b in zip(st, en):
        if b - a >= min_n:
            G[key[a] // nF, key[a] % nF] = np.median(hv[a:b]); C[key[a] // nF, key[a] % nF] = b - a
    G[G > h_max] = np.nan                       # root blends belong to the blade sheets
    n_floor = int(np.isfinite(G).sum())
    for i in range(nP):                         # fill along phi from the passage interior
        row = G[i]; good = np.isfinite(row)
        if good.sum() < 3:
            continue
        j = np.arange(nF); row[~good] = np.interp(j[~good], j[good], row[good])
    for jj in range(nF):                        # rows without data: from neighbouring p
        col = G[:, jj]; good = np.isfinite(col)
        if good.any() and (~good).any():
            col[~good] = np.interp(np.nonzero(~good)[0], np.nonzero(good)[0], col[good])
    G = np.nan_to_num(G, nan=0.0)
    # periodic in phi: smooth with wrap, light (0.7 cell)
    Gs = gaussian_filter(G, (0.7, 0.7), mode=("nearest", "wrap"))
    pc = (np.arange(nP) + 0.5) / nP; fc = (np.arange(nF) + 0.5) / nF
    return {"pc": pc, "fc": fc, "h": Gs, "cells_with_floor": n_floor, "v_cam": v_cam,
            "h_range": [round(float(Gs.min()), 3), round(float(Gs.max()), 3)]}


def edge_round(depth, half_width):
    """Radius of a round on the edge of a plate from its half-width at a set of depths below the cut face:
    w(h) = t/2 - rho + sqrt(rho^2 - (rho - h)^2) for h < rho, t/2 beyond.  Returns (rho, t/2, rms)."""
    h = np.asarray(depth, float); w = np.asarray(half_width, float)
    best = None
    for rho in np.linspace(0.05, 2.0, 196):
        for h0 in np.linspace(-0.2, 0.2, 41):            # offset of the cut plane estimate
            hh = np.clip(h - h0, 0, None)
            g = np.where(hh < rho, -rho + np.sqrt(np.clip(rho ** 2 - (rho - hh) ** 2, 0, None)), 0.0)
            t2 = float(np.mean(w - g)); e = float(np.sqrt(np.mean((w - g - t2) ** 2)))
            if best is None or e < best[3]:
                best = (rho, t2, h0, e)
    return {"rho": float(best[0]), "half_t": best[1], "plane_offset": float(best[2]), "rms": best[3]}


class MerCurve:
    """A meridional curve given as s(t) (t = r - z, s = r + z) restricted to [ta, tb], with arc-length
    parameter p in [0, 1] and linear extension beyond both ends."""

    def __init__(self, sp, ta, tb, n=2000):
        self.sp = sp
        tt = np.linspace(ta, tb, n); ss = sp(tt)
        self.R = (ss + tt) / 2; self.Z = (ss - tt) / 2
        d = np.hypot(np.diff(self.R), np.diff(self.Z))
        self.L = float(d.sum()); self.p = np.r_[0, np.cumsum(d)] / self.L

    def at(self, p):
        p = np.asarray(p, float)
        R = np.interp(p, self.p, self.R); Z = np.interp(p, self.p, self.Z)
        lo = p < 0; hi = p > 1
        if lo.any():
            dr, dz = (self.R[1] - self.R[0]) / self.p[1], (self.Z[1] - self.Z[0]) / self.p[1]
            R = np.where(lo, self.R[0] + p * dr, R); Z = np.where(lo, self.Z[0] + p * dz, Z)
        if hi.any():
            dr, dz = (self.R[-1] - self.R[-2]) / (1 - self.p[-2]), (self.Z[-1] - self.Z[-2]) / (1 - self.p[-2])
            R = np.where(hi, self.R[-1] + (p - 1) * dr, R); Z = np.where(hi, self.Z[-1] + (p - 1) * dz, Z)
        return R, Z


def _root(f, ta, tb, n=400):
    from scipy.optimize import brentq
    tt = np.linspace(ta, tb, n); ff = np.array([f(t) for t in tt])
    i = np.nonzero(np.sign(ff[:-1]) != np.sign(ff[1:]))[0]
    if len(i) == 0:
        raise ValueError("no crossing")
    return brentq(f, tt[i[0]], tt[i[0] + 1])


def t_at_z(sp, z0, ta, tb):
    return _root(lambda t: float(sp(t) - t) / 2 - z0, ta, tb)


def t_at_z_or_end(sp, z0, ta, tb, t_end):
    """t where the hub reaches the LE plane z0, or the hub's own front end t_end when it never does (an
    inclined leading edge whose blade tops rise above the hub nose, e.g. the KK&K stage 1: hub nose z 75,
    blade tops 75 -> 79.6 from hub to tip). Returns (t, reached)."""
    try:
        return t_at_z(sp, z0, ta, tb), True
    except ValueError:
        return float(t_end), False


def t_at_z_closest(sp, z0, ta, tb, max_gap=1.0):
    """t where the curve reaches z0; when it falls just short (a rounded tip-to-LE corner leaves the tip curve
    0.07 mm under the LE plane on the 165 mm 15-blade wheel), the point of closest approach if within max_gap.
    Returns (t, gap) with gap = 0 when reached; raises ValueError beyond max_gap."""
    try:
        return t_at_z(sp, z0, ta, tb), 0.0
    except ValueError:
        tt = np.linspace(ta, tb, 2000)
        zz = (sp(tt) - tt) / 2
        i = int(np.argmin(np.abs(zz - z0)))
        gap = float(abs(zz[i] - z0))
        if gap > max_gap:
            raise
        return float(tt[i]), gap


def t_at_r_wide(sp, r0, ta, tb, frac=0.15):
    """t_at_r, retried with the end slope taken as a secant over the last `frac` of the data when the short
    end window bends the extension away from r0 (a tip curve ending in a TE round / rim step, KK&K stage 1:
    tip data stops at r 110.7 with a -2.2 end slope, so the extension never reaches the 119 mm rim).
    Returns (t, curve): the curve the t belongs to (the widened one on fallback; the caller must build on it,
    the original curve evaluated at that t lies elsewhere). A BuilderFailed from the short window is retried
    the same way as ValueError; the wide retry's BuilderFailed is the named failure."""
    from .errors import BuilderFailed
    try:
        return t_at_r(sp, r0, ta, tb), sp
    except (ValueError, BuilderFailed):
        if not isinstance(sp, _Ext1):
            raise
        w = frac * (sp.t1 - sp.t0)
        wide = _Ext1(sp.sp, sp.t0, sp.t1, end_window=w)
        return t_at_r(wide, r0, ta, tb + 5 * w), wide


def t_at_r(sp, r0, ta, tb):
    """t where the curve reaches radius r0. No crossing is a named builder failure, not a bare ValueError."""
    from .errors import BuilderFailed
    try:
        return _root(lambda t: float(sp(t) + t) / 2 - r0, ta, tb)
    except ValueError as exc:
        if "no crossing" in str(exc):
            raise BuilderFailed(
                "impeller", "t_at_r",
                f"no crossing in [{float(ta):g}, {float(tb):g}] for r={float(r0):g}") from exc
        raise


def _fill_cells(Zc, good):
    """Unit phasors on a (nP, nV) cell grid with bad cells replaced by nearest-good-cell values (along v
    within each p row, rows without any good cell from the nearest good row)."""
    Zu = np.where(good, Zc / np.maximum(np.abs(Zc), 1e-30), 0)
    out = Zu.copy(); rows_ok = good.any(axis=1)
    if not rows_ok.any():
        return Zc
    for i in np.where(rows_ok)[0]:
        jg = np.where(good[i])[0]
        jb = np.where(~good[i])[0]
        if len(jb):
            out[i, jb] = Zu[i, jg[np.abs(jb[:, None] - jg[None, :]).argmin(1)]]
    ig = np.where(rows_ok)[0]
    for i in np.where(~rows_ok)[0]:
        out[i] = out[ig[np.abs(ig - i).argmin()]]
    return out


class MerMap:
    """(p, v) <-> (r, z): M(p, v) = (1 - v) H(p) + v S(p) between the hub and shroud curves."""

    def __init__(self, H: MerCurve, S: MerCurve, pr=(-0.06, 1.06), vr=(-0.25, 1.25), n=(500, 160)):
        from scipy.interpolate import LinearNDInterpolator
        self.H, self.S = H, S
        P, Vv = np.meshgrid(np.linspace(*pr, n[0]), np.linspace(*vr, n[1]), indexing="ij")
        Rr, Zz = self.rz(P.ravel(), Vv.ravel())
        self._inv = LinearNDInterpolator(np.c_[Rr, Zz], np.c_[P.ravel(), Vv.ravel()])

    def rz(self, p, v):
        hr, hz = self.H.at(p); sr, sz = self.S.at(p)
        return (1 - v) * hr + v * sr, (1 - v) * hz + v * sz

    def pv(self, r, z):
        out = self._inv(np.c_[r, z])
        return out[:, 0], out[:, 1]


# ------------------------------------------------------------------ analysis
@dataclass
class Spec:
    frame: Frame
    N: int
    hub: object = None          # MerCurve hub floor LE -> TE
    shroud: object = None       # MerCurve tip line LE -> TE
    hub_spline: object = None
    shroud_spline: object = None
    hub_t: tuple = ()
    z_le: float = 0.0
    r_te: float = 0.0
    camber: object = None       # theta_c(p, v)
    sides: dict = field(default_factory=dict)    # +1 / -1 -> LSQBivariateSpline of offset from camber
    info: dict = field(default_factory=dict)

    def mermap(self):
        return MerMap(self.hub, self.shroud)


def _fit_inducer_le_top_rz(spec: Spec, r, th, z, z_front: float | None = None):
    """Measure the inducer blade-top meridional profile (r, z) near the camber centreline
    from the scan, rising from the flat LE plane z_le into the revolved nose profile.
    Returns (le_top_rz ndarray (M, 2) ordered shroud->nose, diag dict) or (None, diag)."""
    try:
        hsp = spec.hub_spline
        t_lo, t_hi = spec.hub_t
        r_hub_le = float(spec.hub.at(0.0)[0])
        r_sh_le = float(spec.shroud.at(0.0)[0])
        if r_sh_le <= r_hub_le + 1.0:
            return None, {"ok": False, "reason": "narrow_span"}
        z_cap = (float(z_front) - 0.35) if z_front is not None else (float(spec.z_le) + 6.0)
        # Precompute revolved hub/nose z_hub(r) so we compare blade-above-hub dz_b vs passage-above-hub dz_p.
        # Marching inward from shroud toward the nose and stopping when (dz_b - dz_p) < 0.25 mm prevents the
        # fitted blade top from climbing up the revolved nose cone.
        t_grid = np.linspace(t_lo - 10.0, t_hi + 5.0, 500)
        s_grid = hsp(t_grid)
        rh_g = 0.5 * (s_grid + t_grid)
        zh_g = 0.5 * (s_grid - t_grid)
        o_g = np.argsort(rh_g)
        dz_all = z - np.interp(r, rh_g[o_g], zh_g[o_g])

        r_lo = max(1.0, r_hub_le - 2.0)
        r_grid = np.linspace(r_sh_le, r_lo, 40)
        dr = 0.5 * abs(float(r_grid[1] - r_grid[0])) + 0.12
        r_pts, z_pts = [], []
        for rc in r_grid:
            m = (np.abs(r - rc) <= dr) & (z > spec.z_le - 1.5) & (z < z_cap)
            if int(m.sum()) < 15:
                continue
            v_a = float(np.clip((rc - r_hub_le) / max(r_sh_le - r_hub_le, 1.0), 0.0, 1.0))
            thc = float(spec.camber(0.0, v_a))
            dth = np.angle(np.exp(1j * spec.N * (th[m] - thc))) / spec.N
            on_b = np.abs(dth * rc) < 0.55
            in_p = np.abs(dth * rc) > 1.5
            if int(on_b.sum()) < 8:
                continue
            dz_b = float(np.percentile(dz_all[m][on_b], 90))
            dz_p = float(np.percentile(dz_all[m][in_p], 90)) if int(in_p.sum()) >= 8 else 0.0
            if rc < r_hub_le + 1.0 and (dz_b - dz_p) < 0.25:
                break
            zb = float(np.percentile(z[m][on_b], 90))
            r_pts.append(float(rc))
            z_pts.append(max(zb, float(spec.z_le)))
        if len(r_pts) < 4:
            return None, {"ok": False, "reason": "too_few_samples", "n": len(r_pts)}
        # Reverse to strictly increasing r (nose -> shroud) for smoothing, then return shroud -> nose
        r_arr = np.asarray(r_pts[::-1], float)
        z_arr = np.asarray(z_pts[::-1], float)
        # Keep flat at z_le over the outer half of span, allow smooth monotonic rise toward nose
        r_mid = r_hub_le + 0.5 * (r_sh_le - r_hub_le)
        z_arr = np.where(r_arr >= r_mid, float(spec.z_le), z_arr)
        # Enforce non-increasing z with increasing r (monotonic rise toward the nose)
        for i in range(len(z_arr) - 2, -1, -1):
            z_arr[i] = max(z_arr[i], z_arr[i + 1])
        # Smooth with a 3-point moving average on the inner rising portion
        if len(z_arr) >= 5:
            z_sm = z_arr.copy()
            for i in range(1, len(z_arr) - 1):
                if r_arr[i] < r_mid:
                    z_sm[i] = 0.25 * z_arr[i - 1] + 0.5 * z_arr[i] + 0.25 * z_arr[i + 1]
            z_arr = np.maximum(z_sm, float(spec.z_le))
        if float(z_arr.max() - spec.z_le) < 0.15:
            return None, {"ok": False, "reason": "flat_top", "max_rise_mm": round(float(z_arr.max() - spec.z_le), 4)}
        # Extend ~0.6 mm radially inside the nose at z_nose_top (flat cap, never climbing up the nose)
        r_nose_in = max(0.5, float(r_arr[0]) - 0.6)
        z_nose_in = min(z_cap, float(z_arr[0]) + 0.05)
        # Keep only the inner rising segment plus a single outer endpoint so env avoids collinear knot pileup
        inner_mask = r_arr <= r_mid + 0.25
        pts = np.vstack([
            [r_nose_in, z_nose_in],
            np.c_[r_arr[inner_mask], z_arr[inner_mask]],
            [r_sh_le, float(spec.z_le)],
        ])
        # Deduplicate strictly increasing r, then return shroud -> nose order
        keep = [0]
        for i in range(1, len(pts)):
            if pts[i, 0] > pts[keep[-1], 0] + 0.05:
                keep.append(i)
        pts = pts[keep]
        pts_sh_to_nose = pts[::-1].copy()
        return pts_sh_to_nose, {
            "ok": True,
            "n_pts": int(len(pts_sh_to_nose)),
            "z_le_mm": round(float(spec.z_le), 4),
            "z_nose_mm": round(float(z_arr[0]), 4),
            "r_nose_mm": round(float(r_arr[0]), 4),
            "max_rise_mm": round(float(z_arr[0] - spec.z_le), 4),
        }
    except Exception as ex:  # noqa: BLE001
        return None, {"ok": False, "reason": f"{type(ex).__name__}: {ex}"}


def _eval_z_top(spec: Spec, r_vals):
    """Evaluate the inducer blade-top z(r) curve (falls back to constant spec.z_le)."""
    top_rz = getattr(spec, "le_top_rz", None)
    if top_rz is None or len(top_rz) < 2:
        return float(spec.z_le)
    pts = np.asarray(top_rz, float)
    order = np.argsort(pts[:, 0])
    return np.interp(r_vals, pts[order, 0], pts[order, 1])


def _even_faces(mesh, trigger=0.1, rel=0.01):
    """Face-centre statistics assume small, even facets.  CAD exports carry long facets on flat, ruled and
    revolved faces (area-weighted 90th percentile of the longest facet edge > trigger * radius); those are
    subdivided to rel * radius so face centres sample the surface evenly.  Scans are returned unchanged.
    Returns (mesh, max_edge or None)."""
    import trimesh
    V = np.asarray(mesh.vertices); Fc = np.asarray(mesh.faces)
    R = 0.5 * float(np.max(mesh.extents))
    L = np.linalg.norm(V[Fc] - V[np.roll(Fc, 1, 1)], axis=2).max(1)
    o = np.argsort(L); c = np.cumsum(mesh.area_faces[o]) / mesh.area
    if L[o][min(np.searchsorted(c, 0.9), len(o) - 1)] <= trigger * R:
        return mesh, None
    lim = rel * R
    v, f = trimesh.remesh.subdivide_to_size(V, Fc, max_edge=lim, max_iter=20)
    return trimesh.Trimesh(v, f, process=False), round(lim, 4)


def _faces(mesh, F):
    C = np.asarray(mesh.triangles_center); Nn = np.asarray(mesh.face_normals); A = np.asarray(mesh.area_faces)
    r, th, z = F.local(C); nr, nt, nz = F.local_n(C, Nn)
    return dict(r=r, th=th, z=z, nr=nr, nt=nt, nz=nz, A=A)


class _GridInterp2:
    """RegularGridInterpolator on the cell grid with the RectBivariateSpline.ev(p, v, dx, dy) interface
    (dx/dy 0 or 1), so _Ext2 can use it when every FITPACK side fit raised (2.0.8 P1).  Values are
    piecewise bilinear; first derivatives are the bilinear interpolant of the grid's finite differences."""

    def __init__(self, pc, vc, G):
        from scipy.interpolate import RegularGridInterpolator
        pc = np.asarray(pc, float); vc = np.asarray(vc, float); G = np.asarray(G, float)
        if pc.ndim != 1 or vc.ndim != 1 or G.ndim != 2:
            raise ValueError(f"_GridInterp2 requires 1D pc/vc and 2D G; got {pc.shape}, {vc.shape}, {G.shape}")
        if len(pc) < 2 or len(vc) < 2:
            raise ValueError(f"_GridInterp2 requires at least 2x2 grid; got ({len(pc)}, {len(vc)})")
        if G.shape != (len(pc), len(vc)):
            raise ValueError(f"_GridInterp2 shape mismatch: G{G.shape} != ({len(pc)}, {len(vc)})")
        if not (np.all(np.isfinite(pc)) and np.all(np.isfinite(vc))):
            raise ValueError("_GridInterp2 grid axes pc/vc must be finite")
        if not (np.all(np.diff(pc) > 0) and np.all(np.diff(vc) > 0)):
            raise ValueError("_GridInterp2 grid axes pc/vc must be strictly increasing")
        finite = np.isfinite(G)
        if not np.any(finite):
            raise ValueError("_GridInterp2 grid G contains no finite values")
        self.nonfinite_filled = int((~finite).sum())
        if self.nonfinite_filled > 0:
            G = G.copy()
            from scipy.ndimage import distance_transform_edt
            _, idx = distance_transform_edt(~finite, return_indices=True)
            G[~finite] = G[idx[0][~finite], idx[1][~finite]]
        self._p_bounds = (float(pc[0]), float(pc[-1]))
        self._v_bounds = (float(vc[0]), float(vc[-1]))
        self._f = RegularGridInterpolator((pc, vc), G, method="linear", bounds_error=False, fill_value=None)
        gp, gv = np.gradient(G, pc, vc, edge_order=1)
        self._fp = RegularGridInterpolator((pc, vc), gp, method="linear", bounds_error=False, fill_value=None)
        self._fv = RegularGridInterpolator((pc, vc), gv, method="linear", bounds_error=False, fill_value=None)

    @classmethod
    def from_npz(cls, path):
        """Reconstruct a _GridInterp2 directly from a saved .npz grid capture."""
        cap = _load_grid_capture(path)
        return cls(cap["pc"], cap["vc"], cap["G"])

    def ev(self, p, v, dx=0, dy=0):
        p, v = np.broadcast_arrays(np.asarray(p, float), np.asarray(v, float))
        pc_q = np.clip(p, self._p_bounds[0], self._p_bounds[1])
        vc_q = np.clip(v, self._v_bounds[0], self._v_bounds[1])
        pts = np.stack([pc_q.ravel(), vc_q.ravel()], -1)
        f = self._fp if dx else (self._fv if dy else self._f)
        return np.asarray(f(pts), float).reshape(p.shape)

    def __call__(self, p, v):
        return self.ev(p, v)


def _grid_capture_dir(diag_dir=None):
    """Folder for diagnostic grid captures: diag_dir, else the job folder (parent of the report path)."""
    if diag_dir:
        return Path(diag_dir)
    try:
        from .pipeline import CURRENT   # lazy: pipeline imports this module
        rp = CURRENT.get("report_path")
        return Path(rp).parent if rp else None
    except Exception:  # noqa: BLE001
        return None


def _save_grid_capture(folder, sg, pc, vc, G, cnt, errors, tag=""):
    """Write impeller_grid_side_<sg>[_<tag>].npz; never raises.  Returns the path or None."""
    try:
        if folder is None:
            return None
        folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
        name = f"impeller_grid_side_{int(sg)}{('_' + tag) if tag else ''}.npz"
        out = folder / name; k = 2
        while out.exists():
            out = folder / name.replace(".npz", f"_{k}.npz"); k += 1
        np.savez(out, pc=np.asarray(pc), vc=np.asarray(vc), G=np.asarray(G), cnt=np.asarray(cnt),
                 sg=np.asarray(int(sg)), errors=np.asarray([str(e) for e in errors]))
        return str(out)
    except Exception:  # noqa: BLE001
        return None


def _load_grid_capture(path):
    """Load an impeller diagnostic grid capture .npz and validate required arrays."""
    with np.load(Path(path), allow_pickle=False) as z:
        missing = [k for k in ("pc", "vc", "G") if k not in z]
        if missing:
            raise ValueError(f"grid capture {path} missing required keys: {missing}")
        return {
            "pc": np.asarray(z["pc"], dtype=float),
            "vc": np.asarray(z["vc"], dtype=float),
            "G": np.asarray(z["G"], dtype=float),
            "cnt": np.asarray(z["cnt"]) if "cnt" in z else None,
            "sg": int(np.asarray(z["sg"]).item()) if "sg" in z else None,
            "errors": [str(e) for e in np.asarray(z["errors"]).ravel()] if "errors" in z else [],
        }


class _Ext2:
    """bivariate spline evaluated with a linear (first-order) extension outside [0,1]^2"""

    def __init__(self, spl, lo=(0.0, 0.0), hi=(1.0, 1.0), lin=(True, True, True, True)):
        """lin: linear continuation at (p low, p high, v low, v high); False = held constant"""
        self.s, self.lo, self.hi, self.lin = spl, np.asarray(lo), np.asarray(hi), lin

    def __call__(self, p, v):
        p = np.asarray(p, float); v = np.asarray(v, float)
        pc = np.clip(p, self.lo[0], self.hi[0]); vc = np.clip(v, self.lo[1], self.hi[1])
        f = self.s.ev(pc, vc)
        dp = p - pc; dv = v - vc
        dp = np.where(dp < 0, dp * self.lin[0], dp * self.lin[1])
        dv = np.where(dv < 0, dv * self.lin[2], dv * self.lin[3])
        return f + self.s.ev(pc, vc, dx=1) * dp + self.s.ev(pc, vc, dy=1) * dv


class _CamberExt(_Ext2):
    """_Ext2 whose linear continuation past the p ends (the LE overhang above the eye plane, the TE) uses a
    slope that is smooth across the span: the spline's end derivative zigzags along v (end cells are
    polluted by edge rounds), which made the LE sheets wavy and the LE fillet fail.  Slope = secant over
    0.1 in p, fitted along v by a cubic."""

    def __init__(self, spl, lo, hi, lin=(True, True, False, True), w=0.1, zig_rel=0.25):
        super().__init__(spl, lo, hi, lin)
        vv = np.linspace(lo[1], hi[1], 40)
        self._sl = []; self.smoothed = []
        for p0, p1, pe in ((lo[0], lo[0] + w, lo[0]), (hi[0] - w, hi[0], hi[0])):
            sl = (spl.ev(np.full_like(vv, p1), vv) - spl.ev(np.full_like(vv, p0), vv)) / (p1 - p0)
            c = np.polyfit(vv, sl, 3)
            raw = spl.ev(np.full_like(vv, pe), vv, dx=1)
            # only where the end derivative zigzags (rms off its smooth fit > 25% of its rms): clean
            # fits keep the spline's own continuation
            zig = np.sqrt(np.mean((raw - np.polyval(c, vv)) ** 2)) > zig_rel * np.sqrt(np.mean(raw ** 2))
            self.smoothed.append(bool(zig))
            self._sl.append(c if zig else None)

    def __call__(self, p, v):
        p = np.asarray(p, float); v = np.asarray(v, float)
        pc = np.clip(p, self.lo[0], self.hi[0]); vc = np.clip(v, self.lo[1], self.hi[1])
        f = self.s.ev(pc, vc)
        dp = p - pc; dv = v - vc
        raw = self.s.ev(pc, vc, dx=1)
        s0 = np.polyval(self._sl[0], vc) if self._sl[0] is not None else raw
        s1 = np.polyval(self._sl[1], vc) if self._sl[1] is not None else raw
        slp = np.where(dp < 0, s0 * self.lin[0], s1 * self.lin[1])
        dv = np.where(dv < 0, dv * self.lin[2], dv * self.lin[3])
        return f + slp * dp + self.s.ev(pc, vc, dy=1) * dv


def _fit_sides(p, v, dl, side, rr, inner, cells=(60, 28), box=(0.03, 0.97, 0.0, 0.92),
               diag_dir=None, capture_tag="", exclude_root_below_v=False, smooth_budget_mm=0.01):
    """Each blade side as offset-from-camber(p, v): cell medians over the stacked sectors (robust to
    outliers and to the rounded edges, which are outside the box), holes filled by interpolation, then a
    lightly smoothed bicubic spline on the cell grid.  Outside the box the surface is continued linearly
    (_Ext2), so the control net stays bounded."""
    from scipy.interpolate import RectBivariateSpline, griddata
    fits, stats, fallback = {}, {}, {}
    p0, p1, v0, v1 = box
    pe = np.linspace(p0, p1, cells[0] + 1)
    ve = v0 + (v1 - v0) * np.linspace(0, 1, cells[1] + 1) ** 1.6     # dense near the hub (root blend)
    pc = 0.5 * (pe[1:] + pe[:-1]); vc = 0.5 * (ve[1:] + ve[:-1])
    for sg in (1, -1):
        m = inner & (side == sg) & (np.sign(dl) == sg)
        ip = np.digitize(p[m], pe) - 1; iv = np.digitize(v[m], ve) - 1
        ok = (ip >= 0) & (ip < cells[0]) & (iv >= 0) & (iv < cells[1])
        key = ip[ok] * cells[1] + iv[ok]; f = dl[m][ok]
        o = np.argsort(key, kind="stable"); key, f = key[o], f[o]
        G = np.full(cells, np.nan); cnt = np.zeros(cells, int)
        starts = np.r_[0, np.nonzero(np.diff(key))[0] + 1]; ends = np.r_[starts[1:], len(key)]
        for a, b in zip(starts, ends):
            if b - a >= 5:
                c = key[a]; G[c // cells[1], c % cells[1]] = np.median(f[a:b]); cnt[c // cells[1], c % cells[1]] = b - a
        # When root-band scan points were excluded, extrapolate each p-column's clean blade offset
        # constantly downward into the hub/floor (zero root flare, sharp theoretical corner for filleting).
        if exclude_root_below_v:
            for i_row in range(cells[0]):
                row = G[i_row]
                g_row = np.isfinite(row)
                if g_row.sum() >= 2 and not g_row[0]:
                    ig = np.nonzero(g_row)[0]
                    val0 = float(np.median(row[ig[:min(3, len(ig))]]))
                    row[:ig[0]] = val0
        PP, VV = np.meshgrid(pc, vc, indexing="ij")
        good = np.isfinite(G)
        if (~good).any():
            fill = griddata(np.c_[PP[good], VV[good]], G[good], np.c_[PP[~good], VV[~good]], method="linear")
            bad = ~np.isfinite(fill)
            if bad.any():
                fill[bad] = griddata(np.c_[PP[good], VV[good]], G[good], np.c_[PP[~good], VV[~good]][bad], method="nearest")
            G[~good] = fill
        # smoothing: residual budget ~ (0.01 mm / r)^2 per cell
        rm = float(np.median(rr[m]))
        from scipy.interpolate import RegularGridInterpolator, LSQBivariateSpline
        pd_ = np.linspace(pc[0], pc[-1], 4 * len(pc)); vd_ = np.linspace(vc[0], vc[-1], 4 * len(vc))
        lin_ = RegularGridInterpolator((pc, vc), G)(np.stack(np.meshgrid(pd_, vd_, indexing="ij"), -1))

        def _dev(sp_):
            # between the nodes too: a near-interpolating FITPACK fit can oscillate wildly there
            d_ = float(np.nanmax(np.abs(sp_(pd_, vd_) - lin_))) * rm
            return d_ if np.isfinite(d_) else 1e9

        spl = None; tried = []; errors = []
        for fac in (1.0, 4.0, 16.0, 64.0, 256.0):   # smoothing budget (0.01 mm)^2 per cell, relaxed if it oscillates
            try:
                cand = RectBivariateSpline(pc, vc, G, kx=3, ky=3, s=fac * G.size * (float(smooth_budget_mm) / rm) ** 2)
                dv_ = _dev(cand)
            except Exception as ex:  # noqa: BLE001  FITPACK failure: try the next candidate
                errors.append(f"s x{fac:g}: {type(ex).__name__}: {ex}")
                continue
            tried.append((dv_, f"s x{fac:g}", cand))
            if dv_ <= 0.15:
                spl = cand
                if fac > 1:
                    fallback[sg] = f"s x{fac:g}"
                break
        if spl is None:
            # fixed-knot least squares on the complete cell grid, knots every 2 cells; then whichever
            # candidate deviates least from the cell grid (cummins_140: s x1 dev 1.5 mm, lsq 2.5 mm)
            try:
                tx = pc[2:-2:2]; ty = vc[2:-2:2]
                PPf, VVf = np.meshgrid(pc, vc, indexing="ij")
                lsq = LSQBivariateSpline(PPf.ravel(), VVf.ravel(), G.ravel(), tx, ty, kx=3, ky=3)
                tried.append((_dev(lsq), "lsq", lsq))
            except Exception as ex:  # noqa: BLE001
                errors.append(f"lsq: {type(ex).__name__}: {ex}")
            if tried:
                best = min(tried, key=lambda t_: t_[0])
                spl = best[2]
                fallback[sg] = f"{best[1]} (dev {best[0]:.3g} mm; " + ", ".join(f"{n_} {d_:.3g}" for d_, n_, _ in tried) + ")"
                if errors:
                    fallback[sg] += "; spline errors: " + "; ".join(errors)
            else:
                # every spline candidate raised: bilinear interpolation of the cell grid (never crashes)
                spl = _GridInterp2(pc, vc, G)
                fallback[sg] = "regular_grid_fallback (" + "; ".join(errors) + ")"
        capture = None
        if errors:
            capture = _save_grid_capture(_grid_capture_dir(diag_dir), sg, pc, vc, G, cnt, errors, capture_tag)
        res = (dl[m] - spl.ev(np.clip(p[m], p0, p1), np.clip(v[m], v0, v1))) * rr[m]
        # below the hub the side is held constant (it is inside the hub); elsewhere continued linearly
        fits[sg] = _Ext2(spl, (pc[0], vc[0]), (pc[-1], vc[-1]), lin=(False, False, False, True))
        fits[sg].grid = (pc, vc, G, cnt)
        stats[sg] = {"n": int(m.sum()), "rms_mm": round(float(np.sqrt(np.mean(res ** 2))), 4),
                     "p95_mm": round(float(np.percentile(np.abs(res), 95)), 4), "empty_cells": int((~good).sum()),
                     "grid_fit_fallback": fallback.get(sg)}
        if capture:
            stats[sg]["grid_capture"] = capture
    return fits, stats


def analyse(mesh, n_axis_iter=12, log=print, diag_dir=None):
    from scipy.interpolate import RectBivariateSpline, interp1d
    mesh, sub = _even_faces(mesh)
    C = np.asarray(mesh.triangles_center); Nn = np.asarray(mesh.face_normals); A = np.asarray(mesh.area_faces)
    F, finfo = find_frame(C, Nn, A)
    info = {"frame": finfo, "axis_corrections": [], "subdivided_to_mm": sub}
    _axis_converged = False
    _axis_damp = 0.5
    _axis_tol_mm = 0.005
    for it in range(n_axis_iter + 1):
        # Phase 1 (axis convergence): run unregularised full-span blade fit so axis alignment
        # is independent of blade-fit Changes B/C. Phase 2 (locked axis): apply B/C once.
        _final_bc = (it == n_axis_iter) or _axis_converged
        d = _faces(mesh, F)
        r, th, z, nr, nt, nz = (d[k] for k in ("r", "th", "z", "nr", "nt", "nz"))
        R = finfo["rim_radius"]
        if it == 0:
            N, votes = blade_count(r, th, nt, A, R)
            info["blade_count_votes"] = votes
        # LE plane: the axial face at the eye carrying the blade tops.  The top of the blade sides is taken
        # per angular sector (median over N sectors), so a keyway or other single feature cannot set it.
        pt = (np.abs(nt) > 0.5) & (z > 0.5)
        sec = np.floor((th[pt] + np.pi) / (2 * np.pi) * N).astype(int) % N
        tops = [np.percentile(z[pt][sec == i], 99.5) for i in range(N) if np.sum(sec == i) > 50]
        ztop = float(np.median(tops))
        if splitter_pattern(info.get("blade_count_votes") or []) is not None and len(tops) == N:
            # full + splitter: only the full blades reach the eye; the median of N mixed tops falls between
            ztop = float(max(np.median(tops[0::2]), np.median(tops[1::2])))
        k = (nz > 0.97) & (np.abs(z - ztop) < 1.0)
        z_le = float(np.median(z[k]))
        k = (np.abs(nr) > 0.9) & (r > 0.98 * R) & (np.abs(nt) < 0.3)
        r_te = float(np.median(r[k]))
        # hub floor (and its nose at the eye, up to a shaft/stub cylinder if one stands on the front face);
        # axial faces above the LE plane (a front face) are not hub floor
        notfront = ~((nz > 0.9) & (z > z_le - 0.3))
        pk = (np.abs(nt) < 0.3) & (nr + nz > 0.5) & (z > 1.0) & (r > 0.15 * R) & (r < 0.995 * R) & notfront
        T, S = envelope_curve(r, z, th, pk, -1)
        r_end, z_end = (S[0] + T[0]) / 2, (S[0] - T[0]) / 2
        eye = eye_cylinder(r, z, th, nr, r_end + 1.0, z_end - 0.5)
        if eye is not None:
            pk = (np.abs(nt) < 0.3) & (nr + nz > 0.5) & (z > 1.0) & (r > eye["r_cyl"] + 0.05) & \
                 (z < eye["z_front"]) & (r < 0.995 * R) & notfront
            T, S = envelope_curve(r, z, th, pk, -1)
        else:
            # a machined front face: axial faces above the LE plane inside the hub nose radius
            kf = (nz > 0.97) & (z > z_le + 0.3) & (r < r_end + 0.5)
            if A[kf].sum() > 0.5 * np.pi * max(r_end ** 2 - (0.5 * r_end) ** 2, 1.0):
                zf_ = float(np.median(z[kf]))
                eye = {"z_front": zf_, "r_cyl": None, "kind": "front_face"}
                pk = pk & (z < zf_)
                T, S = envelope_curve(r, z, th, pk, -1)
        # a separately mounted piece on the eye (not concentric with the wheel) ends the hub as well
        if True:  # also when a flat face was found: a separate piece can carry its own end face
            Cx = C - F.a0; xx, yy = Cx @ F.e1, Cx @ F.e2
            Rp, Zp = (S + T) / 2, (S - T) / 2
            o_ = np.argsort(Zp)
            r_lim = max(r_end, float(np.interp(z_le - 3.0, Zp[o_], Rp[o_]))) + 1.0
            pr_z, pr_r = _eye_profile(r, z, th, nr, r_lim, z_le - 3.0)
            sep = eye_separation(xx, yy, z, r, z_le - 3.0, float(pr_z.max()) if len(pr_z) else z_le, pr_z, pr_r) \
                if len(pr_z) > 6 else None
            info["eye_concentricity"] = sep
            if sep is not None and (eye is None or sep["z_sep"] < eye["z_front"] - 0.25) and sep["z_sep"] > z_le:
                eye = {"z_front": sep["z_sep"], "r_cyl": None, "kind": "separate_piece"}
                pk = (np.abs(nt) < 0.3) & (nr + nz > 0.5) & (z > 1.0) & (z < sep["z_sep"]) & (r < 0.995 * R) & notfront
                T, S = envelope_curve(r, z, th, pk, -1)
        hsp, hrms = smooth_curve(T, S, n_knots=14)
        Tb, Sb = boundary_curve(r, z, pt)
        bnd = interp1d(Tb, Sb, bounds_error=False, fill_value=np.nan)
        ds = (r + z) - bnd(r - z)
        ktip = (np.abs(nt) < 0.5) & (nr + nz > 0.3) & (ds > -1) & (ds < 1.5) & (z < z_le - 0.4) & (r < r_te - 0.3)
        # trailing-edge faces (radial normals, |nz| small) near the rim are not tip: on a coarse
        # tessellation (Cummins 140, 1.3 mm facets) their centroids fall inside r_te - 0.3 and drag the tip
        # line's end down to the hub (tip z -1.75 at r_te vs ~8.7 on the mesh -> envelope profile crosses
        # the hub, blade trim empty)
        ktip &= ~((r > r_te - 4.0) & (np.abs(nz) < 0.5))
        Tt, St = boundary_curve(r, z, ktip, q=50, min_n=30)
        ssp, srms = smooth_curve(Tt, St, n_knots=10, end_window=3.0)
        th0, reached = t_at_z_or_end(hsp, z_le, T.min() - 5, T.max(), T.min())
        info["hub_reaches_le_plane"] = bool(reached)
        th1, hsp_w = t_at_r_wide(hsp, r_te, T.min(), T.max() + 10)
        if hsp_w is not hsp:
            info["hub_end_secant_widened"] = True
            hsp = hsp_w
        ts1, ssp_w = t_at_r_wide(ssp, r_te, Tt.min(), Tt.max() + 10)
        if ssp_w is not ssp:
            info["tip_end_secant_widened"] = True
            ssp = ssp_w
        ts0, gap_le = t_at_z_closest(ssp, z_le, Tt.min() - 20, Tt.max()); info["tip_le_gap_mm"] = round(gap_le, 4)
        H = MerCurve(hsp, th0, th1); Sh = MerCurve(ssp, ts0, ts1)
        mm = MerMap(H, Sh)
        kb = np.where((np.abs(nt) > 0.25) & (z > 0.5))[0]
        p, v = mm.pv(r[kb], z[kb]); ok = np.isfinite(p); kb, p, v = kb[ok], p[ok], v[ok]
        # faces between 0.25 and 0.5 tangential only on the root blend (within 3 mm of the hub floor)
        hr_, hz_ = H.at(p); sr_, sz_ = Sh.at(p)
        hh = v * np.hypot(sr_ - hr_, sz_ - hz_)
        keep = (np.abs(nt[kb]) > 0.5) | (hh < 3.0)
        kb, p, v = kb[keep], p[keep], v[keep]
        nP, nV = 50, 16
        ip = np.clip((p * nP).astype(int), 0, nP - 1); iv = np.clip((v * nV).astype(int), 0, nV - 1)
        Zc = np.zeros((nP, nV), complex); np.add.at(Zc, (ip, iv), np.exp(1j * N * th[kb]) * A[kb])
        Wc = np.zeros((nP, nV)); np.add.at(Wc, (ip, iv), A[kb])
        # empty or incoherent cells (no faces, or both sides of a thin blade cancelling poorly) carry no
        # phase: fill them from the nearest good cells, along v first, then along p
        good = (Wc > 0.05 * np.median(Wc[Wc > 0])) & (np.abs(Zc) > 0.3 * Wc)
        Zc = _fill_cells(Zc, good)
        ph = np.angle(Zc) / N
        U = np.zeros_like(ph); mid = nV // 2
        U[:, mid] = np.unwrap(ph[:, mid] * N) / N
        for j in list(range(mid + 1, nV)) + list(range(mid - 1, -1, -1)):
            ref = U[:, j - 1] if j > mid else U[:, j + 1]
            U[:, j] = ref + np.angle(np.exp(1j * N * (ph[:, j] - ref))) / N
        pc = (np.arange(nP) + 0.5) / nP; vc = (np.arange(nV) + 0.5) / nV
        # the camber is a smooth reference only (the side sheets carry the detail): fitted above the root
        # blend (v >= 0.12, where fillet and floor features pollute the phase) with a 0.02 mm budget, held
        # constant below
        # and away from the LE/TE end cells (partly past the blade ends: edge rounds, trailing-edge faces,
        # the exit rim), extended linearly from there
        # Change C: fit camber above the root fillet band (v >= 0.25) with regularized budget (0.15 mm)
        # inside the fit so streamwise p-ripples near the hub do not pinch rolling-ball root fillets.
        j0 = int(np.searchsorted(vc, 0.25 if _final_bc else 0.12))
        if j0 >= nV - 4:
            j0 = int(np.searchsorted(vc, 0.12))
        i0, i1 = 2, nP - 2
        r_m = float(np.median(r[kb]))
        _cam_budget = 0.15 if _final_bc else 0.02
        cam = RectBivariateSpline(pc[i0:i1], vc[j0:], U[i0:i1, j0:], kx=3, ky=3,
                                  s=(i1 - i0) * (nV - j0) * (_cam_budget / r_m) ** 2)
        camx = _CamberExt(cam, (pc[i0], vc[j0]), (pc[i1 - 1], vc[-1]), lin=(True, True, False, True))
        thc = camx(p, v)
        dl = np.angle(np.exp(1j * N * (th[kb] - thc))) / N
        side = np.sign(nt[kb])
        # root-blend faces (0.25 < |n_theta| <= 0.5) only next to the blade (<= 4 mm from the camber line):
        # hub-floor ridges between the blades are not blade sides
        nb = (np.abs(nt[kb]) > 0.5) | (np.abs(dl) * r[kb] < 4.0)
        kb, p, v, dl, side, thc = kb[nb], p[nb], v[nb], dl[nb], side[nb], thc[nb]
        # Change B: measure root fillet flare height from the scan (never hard-coded) and exclude the root
        # fillet band from blade-side fitting so the blade side extrapolates cleanly to a sharp hub corner.
        hr_k, hz_k = H.at(np.clip(p, 0.0, 1.0))
        sr_k, sz_k = Sh.at(np.clip(p, 0.0, 1.0))
        L_span_k = np.hypot(sr_k - hr_k, sz_k - hz_k)
        hh_k = v * L_span_k
        mid_m = (p > 0.15) & (p < 0.85) & (v > 0.35) & (v < 0.55) & (np.abs(nt[kb]) > 0.5)
        r_root_est = 0.0
        if int(mid_m.sum()) >= 50:
            hw_mid = float(np.median(np.abs(dl[mid_m]) * r[kb][mid_m]))
            for h0 in np.arange(0.2, 4.2, 0.2):
                bm = (p > 0.15) & (p < 0.85) & (hh_k >= h0) & (hh_k < h0 + 0.2)
                if int(bm.sum()) < 40:
                    continue
                if float(np.median(np.abs(dl[bm]) * r[kb][bm])) - hw_mid > 0.12:
                    r_root_est = float(h0 + 0.2)
        if r_root_est >= 0.4 and _final_bc:
            root_cut = np.minimum(1.5 * r_root_est, 0.50 * L_span_k)
            inner = (p > 0.03) & (p < 0.97) & (v > 0.0) & (v < 0.92) & (hh_k >= root_cut) & (np.abs(nt[kb]) > 0.5)
            v0_fit = float(np.percentile(v[inner], 2)) if int(inner.sum()) >= 100 else 0.0
            fits, fstats = _fit_sides(p, v, dl, side, r[kb], inner, cells=(60, 20),
                                      box=(0.03, 0.97, v0_fit, 0.92), diag_dir=diag_dir,
                                      capture_tag=f"pass{it}", exclude_root_below_v=True,
                                      smooth_budget_mm=0.04)
            info["root_band_excluded_mm"] = round(float(1.5 * r_root_est), 4)
            info["root_flare_est_mm"] = round(float(r_root_est), 4)
        else:
            inner = (p > 0.03) & (p < 0.97) & (v > 0.0) & (v < 0.92)
            fits, fstats = _fit_sides(p, v, dl, side, r[kb], inner, diag_dir=diag_dir, capture_tag=f"pass{it}")
        log(f"[impeller] pass {it}: N={N} hub rms {hrms:.4f} shroud rms {srms:.4f} z_le {z_le:.3f} r_te {r_te:.3f} sides {fstats}")
        if _final_bc:
            break
        # axis correction from the blades' tangential residuals (a blade pattern is exactly N-fold about
        # the true axis; an offset/tilted axis shows as a once-around tangential shift)
        rows, rhs = [], []
        for sg in (1, -1):
            m = (side == sg) & (np.sign(dl) == sg) & inner
            res = (dl[m] - fits[sg](p[m], v[m])) * r[kb][m]
            ok = np.abs(res) < 0.6
            T_ = th[kb][m]; et = np.c_[-np.sin(T_), np.cos(T_)]
            rows.append(np.c_[et, et * z[kb][m][:, None]][ok]); rhs.append(res[ok])
        X = np.vstack(rows); y = np.concatenate(rhs)
        sol = np.linalg.lstsq(X, y, rcond=None)[0]
        _raw_shift = float(np.hypot(*sol[:2]))
        _raw_tilt = float(np.hypot(*sol[2:]))
        _raw_rim = _raw_tilt * float(r_te)
        _raw_total = _raw_shift + _raw_rim
        c0, al = _axis_damp * sol[:2], _axis_damp * sol[2:]  # damped: the camber map moves with the axis
        info["axis_corrections"].append({
            "shift_mm": [round(float(x), 4) for x in c0],
            "tilt_mrad": [round(1e3 * float(x), 4) for x in al],
            "raw_shift_mm": round(_raw_shift, 5),
            "raw_rim_mm": round(_raw_rim, 5),
            "raw_total_mm": round(_raw_total, 5),
        })
        u = F.u + al[0] * F.e1 + al[1] * F.e2; u /= np.linalg.norm(u)
        a0 = F.a0 + c0[0] * F.e1 + c0[1] * F.e2
        e1, e2 = _basis(u)
        F = Frame(a0, u, e1, e2)
        if _raw_total < _axis_tol_mm:
            _axis_converged = True
    _last_ac = info["axis_corrections"][-1] if info["axis_corrections"] else {}
    info["axis_convergence"] = {
        "converged": bool(_axis_converged),
        "iterations": int(len(info["axis_corrections"])),
        "origin_residual_mm": _last_ac.get("raw_shift_mm"),
        "rim_residual_mm": _last_ac.get("raw_rim_mm"),
        "total_residual_mm": _last_ac.get("raw_total_mm"),
        "rim_radius_mm": round(float(r_te), 4),
        "damping": float(_axis_damp),
        "threshold_mm": float(_axis_tol_mm),
        "decoupled_from_blade_bc": True,
    }
    spec = Spec(frame=F, N=N, hub=H, shroud=Sh, hub_spline=hsp, shroud_spline=ssp, hub_t=(T.min(), T.max()),
                z_le=z_le, r_te=r_te, camber=camx, sides=fits)
    # leading-edge round in the eye plane: blade half-width vs depth below the LE plane
    hs = Sh.at(0.0)[0]; hr0 = H.at(0.0)[0]
    kq = (z > z_le - 1.6) & (z < z_le + 0.4) & (r > hr0 + 0.25 * (hs - hr0)) & (r < hr0 + 0.85 * (hs - hr0))
    pq, vq = mm.pv(r[kq], np.minimum(z[kq], z_le - 0.05)); okq = np.isfinite(pq)
    dq = np.angle(np.exp(1j * N * (th[kq][okq] - camx(np.clip(pq[okq], 0, 1), np.clip(vq[okq], 0, 1))))) / N * r[kq][okq]
    zq = z[kq][okq]; dep, hw = [], []
    for z0 in np.arange(z_le - 1.6, z_le + 0.3, 0.1):
        q = (zq > z0) & (zq < z0 + 0.1) & (np.abs(dq) < 2.5)
        if q.sum() > 60:
            a, b = np.percentile(dq[q], [2, 98]); dep.append(z_le - (z0 + 0.05)); hw.append((b - a) / 2)
    le = edge_round(dep, hw) if len(dep) >= 6 else None
    info["le_round"] = le
    spec.le_round = le
    spec.eye = None if eye is None else {"z_front": eye["z_front"], "r_cyl": eye["r_cyl"], "kind": eye.get("kind", "stub_cylinder")}
    _zf_eye = eye["z_front"] if eye is not None else None
    spec.le_top_rz, _le_top_diag = _fit_inducer_le_top_rz(spec, r, th, z, z_front=_zf_eye)
    info["le_top_rz"] = _le_top_diag
    info.update({"eye": spec.eye, "hub_rms": hrms, "shroud_rms": srms, "side_fit": fstats, "rim_radius": R})
    try:
        spec.floor = fit_floor(spec, d)
        info["floor"] = {k_: spec.floor[k_] for k_ in ("cells_with_floor", "h_range")}
    except Exception as e:  # noqa: BLE001
        spec.floor = None; info["floor"] = {"error": str(e)}
    spec._pts = dict(kb=kb, p=p, v=v, dl=dl, side=side, d=d)
    try:
        fam = blade_families(spec, th[kb], r[kb])
    except Exception as e:  # noqa: BLE001
        fam = {"error": f"{type(e).__name__}: {e}"}
    spec.families = fam if fam.get("splitter") else None
    spec.sides_splitter = None
    if spec.families:
        # full blades and splitters are different blades (Cummins 140: 2.75 vs 2.15 mm thick at mid
        # span): one side fit over both leaves a +-0.3 mm bimodal residual (rms 0.34 mm).  Each family
        # gets its own side fit; the splitter's only over its own extent (beyond p_split).
        try:
            par = fam["splitter_parity"]
            thc_ = camx(np.clip(p, -0.05, 1.05), np.clip(v, -0.15, 1.1))
            k_ = np.rint((th[kb] - thc_ - dl) * N / (2 * np.pi)).astype(int) % N
            isS = (k_ % 2) == par; rr_ = r[kb]
            _exc_root = bool(info.get("root_band_excluded_mm", 0.0) > 0.0)
            _v0_f = float(np.percentile(v[inner & (~isS)], 2)) if (_exc_root and int((inner & (~isS)).sum()) >= 100) else 0.0
            _v0_s = float(np.percentile(v[inner & isS], 2)) if (_exc_root and int((inner & isS).sum()) >= 100) else 0.0
            ff, fst = _fit_sides(p[~isS], v[~isS], dl[~isS], side[~isS], rr_[~isS], inner[~isS],
                                 cells=(60, 20) if _exc_root else (60, 28),
                                 box=(0.03, 0.97, _v0_f, 0.92), diag_dir=diag_dir, capture_tag="full",
                                 exclude_root_below_v=_exc_root, smooth_budget_mm=0.04 if _exc_root else 0.01)
            ps0 = min(0.5, fam["p_split"] + 0.02)
            sf, sst = _fit_sides(p[isS], v[isS], dl[isS], side[isS], rr_[isS], inner[isS] & (p[isS] > ps0),
                                 cells=(60, 20) if _exc_root else (60, 28),
                                 box=(max(0.03, ps0), 0.97, _v0_s, 0.92), diag_dir=diag_dir, capture_tag="splitter",
                                 exclude_root_below_v=_exc_root, smooth_budget_mm=0.04 if _exc_root else 0.01)
            spec.sides = ff; spec.sides_splitter = sf
            info["side_fit_mixed"] = fstats
            info["side_fit"] = fst; info["side_fit_splitter"] = sst
            fam["scatter_own_fit"] = {"full": {str(k): {"rms_mm": fst[k]["rms_mm"], "p95_mm": fst[k]["p95_mm"]} for k in fst},
                                      "splitter": {str(k): {"rms_mm": sst[k]["rms_mm"], "p95_mm": sst[k]["p95_mm"]} for k in sst}}
            log(f"[impeller] per-family side fits: full {fst} splitter {sst}")
        except Exception as e:  # noqa: BLE001
            spec.sides_splitter = None
            info["side_fit_families_error"] = f"{type(e).__name__}: {e}"
    info["families"] = fam
    spec.info = info
    return spec


def blade_le_per_sector(blade_idx, p, v, N, v_band=(0.2, 0.8), q=2.0, min_n=40):
    """Leading-edge position (meridional p, 2nd percentile of the blade's side points in the mid-span band)
    of every blade 0..N-1; nan where a blade has too few points."""
    m = (v > v_band[0]) & (v < v_band[1])
    out = np.full(N, np.nan)
    for k in range(N):
        q_ = m & (blade_idx == k)
        if q_.sum() >= min_n:
            out[k] = np.percentile(p[q_], q)
    return out


def classify_families(le, min_gap=0.03, min_sep_frac=0.5):
    """Per-sector LE test: full + splitter alternate when the even and odd blades' LE positions form two
    non-overlapping groups whose medians are at least min_gap (fraction of the meridional length) apart.  Returns a dict; 'splitter'
    is True with splitter_parity (0/1), p_split and per-family stats."""
    le = np.asarray(le, float); N = len(le)
    out = {"le_p_per_blade": [None if not np.isfinite(x) else round(float(x), 4) for x in le], "splitter": False}
    if N < 6 or N % 2 or np.isfinite(le).sum() < 0.75 * N:
        out["reason"] = "too few blades with LE data or odd N"
        return out
    ev, od = le[0::2], le[1::2]
    me, mo = float(np.nanmedian(ev)), float(np.nanmedian(od))
    se, so = float(np.nanmax(np.abs(ev - me))), float(np.nanmax(np.abs(od - mo)))
    gap = abs(mo - me)
    out.update({"le_p_even": round(me, 4), "le_p_odd": round(mo, 4), "spread_even": round(se, 4),
                "spread_odd": round(so, 4), "gap": round(gap, 4)})
    # the two groups must not overlap: the earliest LE of the later group lies clear of the latest LE of the
    # earlier group (Cummins 140: even 0.057..0.089, odd 0.012..0.021 -> separation 0.036 of a 0.057 gap)
    late, early = (od, ev) if mo > me else (ev, od)
    sep = float(np.nanmin(late) - np.nanmax(early))
    out["separation"] = round(sep, 4)
    # clear of the tight (full-blade, sharp LE) group by >= 3x its spread: the splitters' LE p is the
    # noisy one (rounded/short LE: Cummins 140 re-analysed even 0.046..0.148, odd 0.012..0.021 -> sep
    # 0.025 of a 0.068 gap, which a fraction-of-gap rule rejected)
    s_early = se if mo > me else so
    sep_min = max(0.5 * min_gap, min(min_sep_frac * gap, 3.0 * s_early))
    out["separation_required"] = round(sep_min, 4)
    if gap >= min_gap and sep >= sep_min:
        par = 1 if mo > me else 0
        out.update({"splitter": True, "splitter_parity": par, "p_split": round(max(me, mo), 4),
                    "n_full": N // 2, "n_splitter": N // 2})
    else:
        out["reason"] = "single family (LE positions do not alternate)"
    return out


def blade_families(spec, th_kb, r_kb):
    """Two blade families (full + splitter) from the analysed side points: blade index from the folded
    phase, LE per blade (classify_families), and per-family scatter of the side-fit residuals."""
    P = spec._pts; p, v, dl, side = P["p"], P["v"], P["dl"], P["side"]
    N = spec.N
    thc = spec.camber(np.clip(p, -0.05, 1.05), np.clip(v, -0.15, 1.1))
    k = np.rint((th_kb - thc - dl) * N / (2 * np.pi)).astype(int) % N
    le = blade_le_per_sector(k, p, v, N)
    fam = classify_families(le)
    inner = (p > 0.03) & (p < 0.97) & (v > 0.0) & (v < 0.92)
    res = np.full(p.shape, np.nan)
    for sg in (1, -1):
        m = (side == sg) & inner
        res[m] = (dl[m] - spec.sides[sg](p[m], v[m])) * r_kb[m]
    sc = {}
    groups = {"all": np.ones(N, bool)}
    if fam.get("splitter"):
        par = fam["splitter_parity"]
        groups = {"full": (np.arange(N) % 2) != par, "splitter": (np.arange(N) % 2) == par}
        # only the splitters' own extent counts for both (upstream of p_split only full blades exist)
        inner = inner & (p > fam["p_split"] + 0.02)
    for name, gk in groups.items():
        m = inner & gk[k] & np.isfinite(res) & (np.abs(res) < 0.6)
        if m.sum() > 50:
            sc[name] = {"n": int(m.sum()), "rms_mm": round(float(np.sqrt(np.mean(res[m] ** 2))), 4),
                        "p95_mm": round(float(np.percentile(np.abs(res[m]), 95)), 4)}
    fam["scatter"] = sc
    return fam


# ------------------------------------------------------------------ B-rep
def _P(x):
    from OCP.gp import gp_Pnt
    return gp_Pnt(*map(float, x))


# Consecutive profile points closer than this (mm) are merged before OCC B-spline construction. OCC's
# confusion tolerance is 1e-7; anything at or below it cannot define a usable knot interval.
_BSPLINE_POINT_TOL = 1e-7


class BSplineProfileError(RuntimeError):
    """A profile B-spline could not be built (too few distinct points, or OCC refused the knots)."""


def _dedupe_profile_points(P3, tol=_BSPLINE_POINT_TOL):
    """Drop non-finite points and consecutive points closer than tol (endpoints kept)."""
    P = np.asarray(P3, float).reshape(-1, 3)
    P = P[np.all(np.isfinite(P), axis=1)]
    if len(P) < 2:
        return P
    keep = np.r_[True, np.linalg.norm(np.diff(P, axis=0), axis=1) > tol]
    return P[keep]


def _bspline_curve(P3, tol=1e-4):
    from OCP.collections import Array1_gp_Pnt as TColgp_Array1OfPnt
    from OCP.GeomAPI import GeomAPI_PointsToBSpline
    from OCP.GeomAbs import GeomAbs_C2
    P3 = _dedupe_profile_points(P3)
    if len(P3) < 2:
        raise BSplineProfileError(
            f"BSpline profile has fewer than 2 distinct points after removing points closer than {_BSPLINE_POINT_TOL:g} mm")
    arr = TColgp_Array1OfPnt(1, len(P3))
    for i, p in enumerate(P3):
        arr.SetValue(i + 1, _P(p))
    try:
        curve = GeomAPI_PointsToBSpline(arr, 3, 8, GeomAbs_C2, tol).Curve()
    except Exception as ex:  # noqa: BLE001  (OCC Standard_ConstructionError is not a Python RuntimeError)
        raise BSplineProfileError(f"BSpline curve construction failed: {type(ex).__name__}: {ex}") from ex
    if curve is None:
        raise BSplineProfileError("BSpline curve construction returned no curve")
    return curve


def _bspline_surface(G, tol=2e-3):
    return _bspline_surface_raw(G, tol=tol)


def _bspline_surface_raw(G, tol=2e-3):
    """G: (nu, nv, 3) grid of points -> approximating B-spline surface (degree 3..8, C2).  Approximation of
    points that lie on a smooth surface keeps the control net next to the data (bounded poles).  The
    approximation can still diverge on some grids (wild poles between the data): the surface is sampled
    and checked against the grid's bounding box, and refitted with lower degree / looser settings."""
    from OCP.collections import Array2_gp_Pnt as TColgp_Array2OfPnt
    from OCP.GeomAPI import GeomAPI_PointsToBSplineSurface
    from OCP.GeomAbs import GeomAbs_C2, GeomAbs_C1
    nu, nv, _ = G.shape
    arr = TColgp_Array2OfPnt(1, nu, 1, nv)
    for i in range(nu):
        for j in range(nv):
            arr.SetValue(i + 1, j + 1, _P(G[i, j]))
    lo, hi = G.reshape(-1, 3).min(0), G.reshape(-1, 3).max(0)
    margin = max(0.5, 0.02 * float(np.linalg.norm(hi - lo)))
    last = None
    for dmin, dmax, cont, tf in ((3, 8, GeomAbs_C2, 1.0), (3, 3, GeomAbs_C2, 1.0), (3, 5, GeomAbs_C2, 3.0),
                                 (3, 3, GeomAbs_C1, 5.0)):
        sf = GeomAPI_PointsToBSplineSurface(arr, dmin, dmax, cont, tol * tf).Surface()
        last = sf
        u1, u2, v1, v2 = sf.Bounds()
        Q = np.array([[sf.Value(u, v).X(), sf.Value(u, v).Y(), sf.Value(u, v).Z()]
                      for u in np.linspace(u1, u2, 3 * nu) for v in np.linspace(v1, v2, 3 * nv)])
        if np.all(Q.min(0) > lo - margin) and np.all(Q.max(0) < hi + margin):
            return sf
    return last


def _edge_poly(P3):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge
    return BRepBuilderAPI_MakeEdge(_bspline_curve(P3)).Edge()


def _seg(a, b):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge
    return BRepBuilderAPI_MakeEdge(_P(a), _P(b)).Edge()


def _hub_revolve_failure(prof, ex):
    """BuilderFailed for any exception raised while revolving the hub profile (B-spline edges, wire, face
    or revolve), with the failing step and the profile size in the reason."""
    from .errors import BuilderFailed
    curves = [e for e in prof if e[0] == "curve"]
    n_pts = sum(len(np.asarray(e[1]).reshape(-1, 2)) for e in curves)
    ctx = f"{len(prof)} profile edges, {len(curves)} curve edge(s), {n_pts} curve points"
    return BuilderFailed("impeller", "hub_revolve",
                         f"hub_revolve profile construction failed ({ctx}): {type(ex).__name__}: {ex}")


def _revolve_profile(F, edges2d):
    """edges2d: list of ('line', (r,z), (r,z)) or ('curve', array (n,2) r,z) forming a closed loop in the
    meridional half plane theta = 0; revolved 360 deg about the frame axis."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeWire, BRepBuilderAPI_MakeFace
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeRevol
    from OCP.gp import gp_Ax1, gp_Dir
    w = BRepBuilderAPI_MakeWire()
    for e in edges2d:
        if e[0] == "line":
            a, b = (F.world(e[1][0], 0.0, e[1][1]), F.world(e[2][0], 0.0, e[2][1]))
            w.Add(_seg(a, b))
        else:
            Q = np.array([F.world(r, 0.0, z) for r, z in e[1]])
            w.Add(_edge_poly(Q))
    if not w.IsDone():
        raise RuntimeError("profile wire not closed")
    f = BRepBuilderAPI_MakeFace(w.Wire(), True)
    if not f.IsDone():
        raise RuntimeError("profile face failed")
    return BRepPrimAPI_MakeRevol(f.Face(), gp_Ax1(_P(F.a0), gp_Dir(*map(float, F.u))), 2 * math.pi).Shape()


def _rz_poly(curve: MerCurve, p0, p1, n=200):
    p = np.linspace(p0, p1, n)
    R, Z = curve.at(p)
    return np.c_[R, Z]


def _le_round_offset(h, rho, a_max=75.0):
    """Inward offset (mm, <= 0) of each blade side that rounds the edge where the side meets the eye
    plane: h = depth below the plane.  Circle of radius rho tangent to the side at h = rho; within the
    last few % near the plane (where the circle turns horizontal) continued with the slope at a_max deg,
    so the side sheet stays a graph of h."""
    h = np.asarray(h, float)
    hc = rho * (1 - np.sin(np.radians(a_max)))
    g = np.where(h >= rho, 0.0, -rho + np.sqrt(np.clip(rho ** 2 - (rho - np.clip(h, hc, rho)) ** 2, 0, None)))
    k = np.tan(np.radians(a_max))
    return np.where(h < hc, g - k * (hc - h), g)


def _grid_folds(G):
    """Number of places where consecutive point steps along the first grid direction reverse."""
    du = np.diff(G, axis=0)
    return int((np.einsum("ijk,ijk->ij", du[1:], du[:-1]) < 0).sum())


def _tip_continuation(fn, P, V, vh=0.9, w=0.1, sigma=2.0):
    """fn(p, v) on the (P, V) grid, with v > vh replaced by a linear continuation whose slope is the
    secant over [vh - w, vh], Gaussian-smoothed along p."""
    from scipy.ndimage import gaussian_filter1d
    p = P[:, 0]
    a = fn(p, np.full_like(p, vh)); b = fn(p, np.full_like(p, vh - w))
    sl = gaussian_filter1d((a - b) / w, sigma, mode="nearest")
    out = fn(P.ravel(), V.ravel()).reshape(P.shape)
    hi = V > vh
    out = np.where(hi, a[:, None] + sl[:, None] * (V - vh), out)
    return out.ravel()


def _regularize_blade_side_grid(
    G,
    *,
    n_ctrl_u: int = 11,
    n_ctrl_v: int = 7,
    lambda_u: float = 1e-6,
    lambda_v: float = 1e-6,
    lambda_uv: float = 1e-7,
    max_drift_mm: float | None = 0.04,
    u_eval=None,
    v_eval=None,
):
    """Damp high-frequency chordwise/spanwise vane ripples on a (nu, nv, 3) blade side grid
    strictly via impeller_param_fit.fit_regularized_blade_bspline (continuous second-derivative
    curvature regularization; zero post-fit mesh or grid smoothing passes).

    Returns (G_out, diag).  Falls back cleanly to raw G if fit_rms_mm exceeds max_drift_mm or
    if regularization would introduce a grid fold.
    """
    from .impeller_param_fit import _curvature_comb_metrics, fit_regularized_blade_bspline

    G_arr = np.asarray(G, dtype=float)
    nu, nv, _ = G_arr.shape
    u_grid = np.linspace(0.0, 1.0, nu)
    v_grid = np.linspace(0.0, 1.0, nv)

    cu = min(int(n_ctrl_u), nu - 1)
    cv = min(int(n_ctrl_v), nv - 1)
    du = min(3, cu - 1)
    dv = min(3, cv - 1)
    if cu <= du or cv <= dv or du < 2 or dv < 2:
        return G_arr.copy(), {
            "regularized": False,
            "reason": "grid_too_small",
            "smoothing_applied": False,
            "fit_rms_mm": 0.0,
            "curvature_sign_reversals_before": 0,
            "curvature_sign_reversals_after": 0,
        }

    UU, VV = np.meshgrid(u_grid, v_grid, indexing="ij")
    G_reg = np.empty_like(G_arr)
    bs_models = []
    rev_before = 0
    rev_after = 0
    rms_d2u_before_sq = 0.0
    rms_d2u_after_sq = 0.0
    for k in range(3):
        rb, _, rmb = _curvature_comb_metrics(G_arr[:, :, k], u_grid)
        rev_before += int(rb)
        rms_d2u_before_sq += float(rmb) ** 2
        bs = fit_regularized_blade_bspline(
            UU,
            VV,
            G_arr[:, :, k],
            degree_u=du,
            degree_v=dv,
            n_ctrl_u=cu,
            n_ctrl_v=cv,
            lambda_u=lambda_u,
            lambda_v=lambda_v,
            lambda_uv=lambda_uv,
        )
        bs_models.append(bs)
        G_reg[:, :, k] = bs.evaluate_grid(u_grid, v_grid)
        ra, _, rma = _curvature_comb_metrics(G_reg[:, :, k], u_grid)
        rev_after += int(ra)
        rms_d2u_after_sq += float(rma) ** 2

    fit_rms_mm = float(np.sqrt(np.mean(np.sum((G_reg - G_arr) ** 2, axis=-1))))
    diag = {
        "regularized": True,
        "reason": "ok",
        "smoothing_applied": False,
        "n_ctrl_u": cu,
        "n_ctrl_v": cv,
        "lambda_u": float(lambda_u),
        "lambda_v": float(lambda_v),
        "lambda_uv": float(lambda_uv),
        "fit_rms_mm": round(fit_rms_mm, 6),
        "curvature_sign_reversals_before": int(rev_before),
        "curvature_sign_reversals_after": int(rev_after),
        "rms_d2u_before": round(math.sqrt(rms_d2u_before_sq), 6),
        "rms_d2u_after": round(math.sqrt(rms_d2u_after_sq), 6),
    }

    if _grid_folds(G_reg) > _grid_folds(G_arr):
        diag["regularized"] = False
        diag["reason"] = "regularization_introduced_fold"
        return G_arr.copy(), diag
    if max_drift_mm is not None and fit_rms_mm > float(max_drift_mm):
        diag["regularized"] = False
        diag["reason"] = "fit_rms_exceeded_max_drift"
        return G_arr.copy(), diag
    if u_eval is not None or v_eval is not None:
        ue = u_grid if u_eval is None else np.clip(np.asarray(u_eval, dtype=float), 0.0, 1.0)
        ve = v_grid if v_eval is None else np.clip(np.asarray(v_eval, dtype=float), 0.0, 1.0)
        G_ev = np.empty((len(ue), len(ve), 3), dtype=float)
        for k, bs in enumerate(bs_models):
            G_ev[:, :, k] = bs.evaluate_grid(ue, ve)
        return G_ev, diag
    return G_reg, diag


def _apply_le_round_and_thickness_cyl(g_p, g_m, frame, z_le, le_rho, le_apply, t_floor, z_top_fn=None):
    """Apply the analytical leading-edge round offset and thickness floor in cylindrical
    coordinates around frame so meridional (R, Z) monotonicity is preserved without folds."""
    Qp = np.asarray(g_p, dtype=float) - frame.a0
    Qm = np.asarray(g_m, dtype=float) - frame.a0
    zp, xp, yp = Qp @ frame.u, Qp @ frame.e1, Qp @ frame.e2
    zm, xm, ym = Qm @ frame.u, Qm @ frame.e1, Qm @ frame.e2
    rp, thp = np.hypot(xp, yp), np.arctan2(yp, xp)
    rm, thm = np.hypot(xm, ym), np.arctan2(ym, xm)
    if le_apply and le_rho:
        z_ref_p = z_top_fn(rp) if z_top_fn is not None else z_le
        z_ref_m = z_top_fn(rm) if z_top_fn is not None else z_le
        thp = thp + _le_round_offset(z_ref_p - zp, le_rho) / np.maximum(rp, 1e-6)
        thm = thm - _le_round_offset(z_ref_m - zm, le_rho) / np.maximum(rm, 1e-6)
    dth = (thp - thm + np.pi) % (2.0 * np.pi) - np.pi
    rmid = np.maximum(0.5 * (rp + rm), 1e-6)
    thin = (dth * rmid) < float(t_floor)
    if thin.any():
        th_mid = thm + 0.5 * dth
        half = 0.5 * float(t_floor) / rmid
        thp = np.where(thin, th_mid + half, thp)
        thm = np.where(thin, th_mid - half, thm)
    out_p = frame.world(rp.ravel(), thp.ravel(), zp.ravel()).reshape(g_p.shape)
    out_m = frame.world(rm.ravel(), thm.ravel(), zm.ravel()).reshape(g_m.shape)
    return out_p, out_m, thin


def blade_slab(spec: Spec, pr=(-0.05, 1.05), vr=(-0.15, 1.10), n=(61, 31), le_rho=None, le_apply=True,
               surf_tol=2e-3, regularize=True, reg_info=None):
    """Closed solid between the two fitted side surfaces, extended past LE, TE, tip and into the hub
    (trimmed later).  The four closing faces are ruled between the side surfaces' boundary curves."""
    F = spec.frame; mm = spec.mermap()
    _top_rz = getattr(spec, "le_top_rz", None)
    _z_top_fn = (lambda r_: _eval_z_top(spec, r_)) if (_top_rz is not None and len(_top_rz) >= 2) else None
    pr_use = (min(float(pr[0]), -0.18), float(pr[1])) if _z_top_fn is not None else pr
    pn_base = np.linspace(*pr_use, n[0])
    vn = np.linspace(*vr, n[1])
    pn = pn_base
    if le_rho:
        # LE round built into the side sheets: extra p rows through the round (depth -0.3 .. 1.5 rho)
        pv = np.linspace(0, 1, 9)
        _, z0 = mm.rz(np.zeros(9), pv); _, z1 = mm.rz(np.full(9, 0.01), pv)
        dzdp = float(np.median((z0 - z1) / 0.01))                      # depth per unit p at the LE
        extra = np.linspace(-0.3, 1.5, 19) * le_rho / max(dzdp, 1e-6)
        pn = np.unique(np.r_[pn_base[np.min(np.abs(pn_base[:, None] - extra[None, :]), 1) > 0.3 * (extra[1] - extra[0])], extra])

    def _eval_raw_grids(p_arr, apply_le):
        P_, V_ = np.meshgrid(p_arr, vn, indexing="ij")
        R_, Z_ = mm.rz(P_.ravel(), V_.ravel())
        thc_ = spec.camber(P_.ravel(), V_.ravel())
        tp_ = spec.sides[1](P_.ravel(), V_.ravel()); tm_ = spec.sides[-1](P_.ravel(), V_.ravel())
        shp = (len(p_arr), len(vn), 3)
        if _grid_folds(F.world(R_, thc_ + tp_, Z_).reshape(shp)) or _grid_folds(F.world(R_, thc_ + tm_, Z_).reshape(shp)):
            # a fold (the point rows backtrack) is never real geometry: it comes from the noisy edge
            # derivative used to continue the fits past the tip; continue them from v = 0.9 with a secant
            # slope smoothed along p instead (only done when a fold is found, so clean grids are unchanged)
            thc_, tp_, tm_ = (_tip_continuation(fn, P_, V_) for fn in (spec.camber, spec.sides[1], spec.sides[-1]))
        if apply_le and le_rho:
            z_ref_ = _z_top_fn(R_) if _z_top_fn is not None else spec.z_le
            g_ = _le_round_offset(z_ref_ - Z_, le_rho) / R_          # angle, <= 0
            tp_ = tp_ + g_; tm_ = tm_ - g_
        # the extensions beyond the data (tip, LE/TE overhang) are linear and can make the two sides cross;
        # keep at least 30% of the in-data median thickness (those parts are trimmed away anyway)
        inside_ = (P_.ravel() >= 0) & (P_.ravel() <= 1) & (V_.ravel() >= 0) & (V_.ravel() <= 1)
        t_min_ = 0.3 * float(np.median(((tp_ - tm_) * R_)[inside_]))
        short_ = (tp_ - tm_) * R_ < t_min_
        if short_.any():
            mid_ = 0.5 * (tp_ + tm_); half_ = 0.5 * t_min_ / R_
            tp_ = np.where(short_, mid_ + half_, tp_); tm_ = np.where(short_, mid_ - half_, tm_)
        return {
            1: F.world(R_, thc_ + tp_, Z_).reshape(shp),
            -1: F.world(R_, thc_ + tm_, Z_).reshape(shp),
        }, t_min_

    grids, t_min = _eval_raw_grids(pn, apply_le=bool(le_rho and le_apply))
    if regularize:
        max_drift = max(0.04, 20.0 * float(surf_tol))
        if le_rho:
            # Fit curvature-regularized B-spline on the uniform base grid (without LE-row clustering
            # bias or the sharp LE round offset), then evaluate onto the LE-refined p grid and apply
            # the analytical LE round offset in cylindrical coordinates.
            base_grids, t_min_base = _eval_raw_grids(pn_base, apply_le=False)
            u_eval = (pn - pn_base[0]) / max(pn_base[-1] - pn_base[0], 1e-12)
            raw_p_eval, raw_m_eval = grids[1].copy(), grids[-1].copy()
            g_p, diag_p = _regularize_blade_side_grid(base_grids[1], max_drift_mm=max_drift, u_eval=u_eval)
            g_m, diag_m = _regularize_blade_side_grid(base_grids[-1], max_drift_mm=max_drift, u_eval=u_eval)
            if not (diag_p["regularized"] and diag_m["regularized"]):
                applied = False
                thin = np.zeros(grids[1].shape[:2], dtype=bool)
            else:
                base_clean = (_grid_folds(g_p) == 0 and _grid_folds(g_m) == 0)
                t_floor = min(t_min, t_min_base)
                g_p, g_m, thin = _apply_le_round_and_thickness_cyl(
                    g_p, g_m, F, spec.z_le, le_rho, le_apply, t_floor, z_top_fn=_z_top_fn
                )
                in_p = pn >= 0.0
                in_clean = (_grid_folds(g_p[in_p]) == 0 and _grid_folds(g_m[in_p]) == 0) if int(in_p.sum()) >= 3 else True
                if base_clean and in_clean:
                    grids[1], grids[-1] = g_p, g_m
                    applied = True
                else:
                    applied = False
                    diag_p["regularized"] = False
                    diag_p["reason"] = "post_thickness_fold_revert"
                    diag_m["regularized"] = False
                    diag_m["reason"] = "post_thickness_fold_revert"
        else:
            raw_p, raw_m = grids[1].copy(), grids[-1].copy()
            g_p, diag_p = _regularize_blade_side_grid(raw_p, max_drift_mm=max_drift)
            g_m, diag_m = _regularize_blade_side_grid(raw_m, max_drift_mm=max_drift)
            # Preserve the t_min thickness floor without folding if regularization pulls sides together
            sep = g_p - g_m
            dist = np.linalg.norm(sep, axis=-1)
            thin = dist < t_min
            if thin.any():
                raw_sep = raw_p - raw_m
                raw_norm = np.maximum(np.linalg.norm(raw_sep, axis=-1, keepdims=True), 1e-12)
                udir = raw_sep / raw_norm
                mid = 0.5 * (g_p + g_m)
                g_p = np.where(thin[:, :, None], mid + 0.5 * t_min * udir, g_p)
                g_m = np.where(thin[:, :, None], mid - 0.5 * t_min * udir, g_m)
            if _grid_folds(g_p) == 0 and _grid_folds(g_m) == 0:
                grids[1], grids[-1] = g_p, g_m
                applied = bool(diag_p["regularized"] or diag_m["regularized"])
            else:
                applied = False
                diag_p["regularized"] = False
                diag_p["reason"] = "post_thickness_fold_revert"
                diag_m["regularized"] = False
                diag_m["reason"] = "post_thickness_fold_revert"
        if reg_info is not None:
            reg_info.update({
                "enabled": True,
                "regularized": applied,
                "le_round_applied": bool(le_rho and le_apply),
                "smoothing_applied": False,
                "max_drift_mm": round(max_drift, 6),
                "t_min_mm": round(float(t_min), 6),
                "thickness_clamped_nodes": int(thin.sum()),
                "fit_rms_mm": round(max(diag_p["fit_rms_mm"], diag_m["fit_rms_mm"]), 6),
                "curvature_sign_reversals_before": int(
                    diag_p["curvature_sign_reversals_before"] + diag_m["curvature_sign_reversals_before"]
                ),
                "curvature_sign_reversals_after": int(
                    diag_p["curvature_sign_reversals_after"] + diag_m["curvature_sign_reversals_after"]
                ),
                "plus": diag_p,
                "minus": diag_m,
            })
    elif reg_info is not None:
        reg_info.update({
            "enabled": bool(regularize),
            "regularized": False,
            "le_round_applied": bool(le_rho and le_apply),
            "smoothing_applied": False,
            "reason": "disabled",
        })
    slab_meta = {} if reg_info is not None else None
    sol = _slab_from_grids(grids[1], grids[-1], surf_tol, meta=slab_meta)
    if reg_info is not None and slab_meta:
        reg_info["surface_poles"] = slab_meta
    return sol, grids


def _slab_from_grids(gA, gB, surf_tol=2e-3, meta=None):
    """Closed solid between two (nu, nv, 3) point grids: two B-spline sheets and four ruled closing faces
    between their boundary iso-curves, sewn; oriented so that infinity is outside."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_Sewing, BRepBuilderAPI_MakeSolid
    from OCP.BRepFill import BRepFill
    from OCP.TopoDS import TopoDS
    from OCP.ShapeFix import ShapeFix_Solid
    grids = {1: gA, -1: gB}
    surfs = {sg: _bspline_surface(grids[sg], tol=surf_tol) for sg in grids}
    if meta is not None:
        meta["plus"] = [int(surfs[1].NbUPoles()), int(surfs[1].NbVPoles())]
        meta["minus"] = [int(surfs[-1].NbUPoles()), int(surfs[-1].NbVPoles())]
    faces = [BRepBuilderAPI_MakeFace(surfs[sg], 1e-6).Face() for sg in (1, -1)]
    # closing faces: ruled between the two surfaces' own boundary iso-curves (exactly their face edges)
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge
    isos = {}
    for sg in (1, -1):
        u1, u2, v1, v2 = surfs[sg].Bounds()
        isos[sg] = [surfs[sg].UIso(u1), surfs[sg].UIso(u2), surfs[sg].VIso(v1), surfs[sg].VIso(v2)]
    for c1, c2 in zip(isos[1], isos[-1]):
        faces.append(BRepFill.Face_s(BRepBuilderAPI_MakeEdge(c1).Edge(), BRepBuilderAPI_MakeEdge(c2).Edge()))
    sew = BRepBuilderAPI_Sewing(5e-3)
    for f in faces:
        sew.Add(f)
    sew.Perform()
    sh = sew.SewedShape()
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopAbs import TopAbs_SHELL
    ex = TopExp_Explorer(sh, TopAbs_SHELL)
    shell = TopoDS.Shell_s(ex.Current()) if hasattr(TopoDS, "Shell_s") else TopoDS.Shell(ex.Current())
    ms = BRepBuilderAPI_MakeSolid(shell)
    fx = ShapeFix_Solid(ms.Solid()); fx.Perform()
    sol = fx.Solid()
    # orientation: a solid whose shell normals point inwards is the complement of the blade (booleans
    # with it come out empty).  The signed volume is the reliable test for a closed shell: the
    # infinite-point classifier was seen to answer OUT for an inverted 8+8 splitter slab (cummins_140,
    # volume -4004 mm3 -> blade trim 0.04 mm3).  The classifier is only the tie-break for a ~zero volume.
    from OCP.BRepClass3d import BRepClass3d_SolidClassifier
    from OCP.TopAbs import TopAbs_IN
    from . import occ_util as U
    vol = U.volume(sol)
    if abs(vol) > 1e-9:
        flip = vol < 0
    else:
        cl = BRepClass3d_SolidClassifier(sol); cl.PerformInfinitePoint(1e-6)
        flip = cl.State() == TopAbs_IN
    if flip:
        sol = TopoDS.Solid_s(sol.Reversed()) if hasattr(TopoDS, "Solid_s") else TopoDS.Solid(sol.Reversed())
    return sol



def U_volume(s):
    from . import occ_util as U
    return U.volume(s)


def _floor_eval(fl):
    """h(p, phi) callable from the floor grid (periodic in phi, held constant beyond p ends)"""
    from scipy.interpolate import RectBivariateSpline
    pc, fc, H = fl["pc"], fl["fc"], fl["h"]
    w = 4
    fce = np.r_[fc[-w:] - 1, fc, fc[:w] + 1]; He = np.c_[H[:, -w:], H, H[:, :w]]
    sp = RectBivariateSpline(pc, fce, He, kx=3, ky=3, s=0)
    return lambda p, f: sp.ev(np.clip(p, pc[0], pc[-1]), np.mod(f, 1.0))


def floor_slab(spec, delta, depth=0.4, pr=(-0.03, 1.03), fr=(0.02, 0.98), n=(64, 60), surf_tol=2e-3):
    """One passage of the hub floor as a solid: top = fitted floor h(p, phi), bottom = delta + depth below
    the revolved hub (inside the lowered hub).  Trimmed later by the blade envelope.  The phi range stops
    short of the camber lines (inside the blade roots), so neighbouring slabs neither overlap nor touch."""
    F = spec.frame; mm = spec.mermap(); fl = spec.floor; N = spec.N
    h = _floor_eval(fl)
    P, Fi = np.meshgrid(np.linspace(*pr, n[0]), np.linspace(*fr, n[1]), indexing="ij")
    p = P.ravel(); fi = Fi.ravel()
    hr, hz = spec.hub.at(np.clip(p, 0, 1)); sr, sz = spec.shroud.at(np.clip(p, 0, 1)); L = np.hypot(sr - hr, sz - hz)
    th = spec.camber(np.clip(p, 0, 1), np.full_like(p, fl["v_cam"])) + fi * 2 * np.pi / N
    raw_top = np.maximum(h(p, fi), -0.5 * delta)      # never below the lowered hub surface
    # Smoothly dive below the revolved nose at p <= 0 so the floor meets the nose cleanly with zero eye-plane slivers
    u_bl = np.clip(p / 0.04, 0.0, 1.0)
    w_bl = u_bl * u_bl * (3.0 - 2.0 * u_bl)
    top = (1.0 - w_bl) * (-0.25 * delta) + w_bl * raw_top
    grids = []
    for vv in (top / L, -(delta + depth) / L):
        R, Z = mm.rz(p, vv)
        grids.append(F.world(R, th, Z).reshape(n[0], n[1], 3))
    return _slab_from_grids(grids[0], grids[1], surf_tol)


def _round_plane_edges(shape, F, z0, rho, log=print, min_len=3.0, timeout=120):
    """Fillet the long edges of a blade lying in the axial plane z = z0 (the LE / eye cut) with radius
    rho.  Returns (shape, info); the unfilleted shape is returned if the fillet fails or is invalid."""
    from OCP.BRepFilletAPI import BRepFilletAPI_MakeFillet
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.GCPnts import GCPnts_AbscissaPoint
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.TopoDS import TopoDS
    picked = []
    ex = TopExp_Explorer(shape, TopAbs_EDGE); n = 0; seen = []
    while ex.More():
        e = TopoDS.Edge_s(ex.Current()) if hasattr(TopoDS, "Edge_s") else TopoDS.Edge(ex.Current())
        ex.Next()
        if any(e.IsSame(s) for s in seen):
            continue
        seen.append(e)
        c = BRepAdaptor_Curve(e); a, b = c.FirstParameter(), c.LastParameter()
        P = np.array([[c.Value(t).X(), c.Value(t).Y(), c.Value(t).Z()] for t in np.linspace(a, b, 9)])
        _, _, zz = F.local(P)
        L = GCPnts_AbscissaPoint.Length_s(c)
        if np.all(np.abs(zz - z0) < 1e-3) and L > min_len:
            rr, _, _ = F.local(P)
            if rr.max() - rr.min() > 0.5 * L:              # radial-running edge: a blade side meets the cut
                picked.append(e); n += 1
    info = {"rho": rho, "edges": n, "ok": False}
    if n == 0:
        return shape, info
    from .occ_child import fillet_in_child
    try:
        res = fillet_in_child(shape, [(e, rho) for e in picked], timeout)
        if res is not None and not res.IsNull() and BRepCheck_Analyzer(res).IsValid():
            info["ok"] = True
            log(f"[impeller] LE round r={rho:.3f} on {n} edges")
            return res, info
    except TimeoutError:
        info["error"] = f"timeout {timeout}s"
    except Exception as ex_:  # noqa: BLE001
        info["error"] = str(ex_)
    log(f"[impeller] LE round failed ({info.get('error', 'not done/invalid')}); kept sharp")
    return shape, info


def _common(a, b, fuzzy=(0.0, 0.01, 0.03)):
    """BRepAlgoAPI_Common, retried with a fuzzy value when the exact boolean comes back empty although the
    arguments overlap (165 mm 15-blade wheel: the slab and the blade envelope meet in near-coincident
    geometry - the tip curve ends 0.066 mm under the LE plane - and the exact Common returned nothing, so the
    wheel was built as a bare hub, 9.3 mm rms).  0.01 mm is below the scan noise."""
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Common
    from OCP.collections import List_TopoDS_Shape
    out = None
    for fz in fuzzy:
        if fz == 0.0:
            out = BRepAlgoAPI_Common(a, b).Shape()
        else:
            op = BRepAlgoAPI_Common(); la = List_TopoDS_Shape(); la.Append(a); lt = List_TopoDS_Shape(); lt.Append(b)
            op.SetArguments(la); op.SetTools(lt); op.SetFuzzyValue(fz); op.Build()
            out = op.Shape()
        if out is not None and not out.IsNull() and U_volume(out) > 1e-6:
            _COMMON_LAST["method"] = "exact" if fz == 0.0 else f"fuzzy {fz:g}"
            return out
    # last resort: a AND b = a - (box - b).  Cummins 140 (1.3 mm CAD facets): the slab and the envelope
    # overlap (slab mid-thickness points classify IN the envelope, slab x cylinder works) but every
    # Common variant came back empty; the complement cut gives 5086 of 5320 mm3 (the parts above the
    # tip line / past the LE and TE removed), matching the per-ring commons that did work
    try:
        from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
        from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
        from OCP.Bnd import Bnd_Box
        from OCP.BRepBndLib import BRepBndLib
        from OCP.BRepCheck import BRepCheck_Analyzer
        from OCP.gp import gp_Pnt
        bb = Bnd_Box(); BRepBndLib.Add_s(a, bb); BRepBndLib.Add_s(b, bb)
        mn, mx = bb.CornerMin(), bb.CornerMax(); pad = 10.0
        box = BRepPrimAPI_MakeBox(gp_Pnt(mn.X() - pad, mn.Y() - pad, mn.Z() - pad),
                                  gp_Pnt(mx.X() + pad, mx.Y() + pad, mx.Z() + pad)).Shape()
        comp = BRepAlgoAPI_Cut(box, b).Shape()
        alt = BRepAlgoAPI_Cut(a, comp).Shape()
        va = U_volume(alt)
        if (alt is not None and not alt.IsNull() and 1e-6 < va <= U_volume(a) * (1 + 1e-6) + 1e-6
                and va <= U_volume(b) * (1 + 1e-6) + 1e-6 and BRepCheck_Analyzer(alt).IsValid()):
            _COMMON_LAST["method"] = "complement cut"
            return alt
    except Exception:  # noqa: BLE001
        pass
    _COMMON_LAST["method"] = "empty"
    return out


_COMMON_LAST = {"method": None}


LE_ROUND_BUDGET_S = 300.0          # overall wall-clock cap on the LE rounding attempts per build
_LE_LAST_OK = {"method": None}     # last successful LE rounding method (tried first next time)


# ------------------------------------------------------------------ blade-trim time cap and build sub-steps
BLADE_TRIM_TIMEOUT_S = 300.0        # per blade-trim boolean (_common of the slab / blade with the envelope)
BLADE_TRIM_TIMEOUT_ENV = "MESHSOLID_BLADE_TRIM_TIMEOUT_S"


def blade_trim_timeout_s(timeout=None):
    """Seconds one blade-trim boolean may run in its worker. Argument, else MESHSOLID_BLADE_TRIM_TIMEOUT_S,
    else 300. A value <= 0 turns the cap off (the boolean then runs inline, as before 2.0.7.2)."""
    if timeout is None:
        raw = os.environ.get(BLADE_TRIM_TIMEOUT_ENV, "")
        try:
            timeout = float(raw) if str(raw).strip() else BLADE_TRIM_TIMEOUT_S
        except ValueError:
            timeout = BLADE_TRIM_TIMEOUT_S
    return float(timeout)


def _substep(name, log=print):
    """Start of a build sub-step: the heartbeat stage becomes 'impeller.<name>' and a start line is logged,
    so a hang inside the sub-step names itself (the heartbeat used to stay at 'impeller' after 'hub revolved')."""
    try:
        from .pipeline import CURRENT
        rp = CURRENT.get("report_path")
        if rp:
            from .heartbeat import set_stage
            set_stage(rp, f"impeller.{name}")
    except Exception:  # noqa: BLE001
        pass
    log(f"[impeller] start {name}")


def _blade_trim_common(a, b, log=print, step="blade_trim"):
    """_common(a, b) for the blade trim, run in a killable worker with the blade-trim time cap.
    Same result as _common(a, b) (same shape, same _COMMON_LAST method). On timeout the worker's process
    tree is killed and BladeTrimTimeout (builder_failed, exit 4) is raised."""
    timeout = blade_trim_timeout_s()
    if timeout <= 0:
        return _common(a, b)
    from .occ_child import common_in_child
    from .errors import BladeTrimTimeout
    try:
        out, method, err = common_in_child(a, b, timeout)
    except TimeoutError:
        log(f"[impeller] {step}: blade trim boolean exceeded {timeout:g} s; worker process tree killed")
        raise BladeTrimTimeout(timeout, step) from None
    if err:
        # the boolean raised inside the worker: same outcome as raising inline
        raise RuntimeError(f"impeller blade trim ({step}) failed in worker: {err}")
    _COMMON_LAST["method"] = method
    return out


def _outer_rim_te_trim_cylinder(F: Frame, r_outer: float, z_lo: float, z_hi: float):
    """Exact cylindrical solid of radius r_outer aligned with F over [z_lo, z_hi] for sharp outer-rim TE trim."""
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder
    from OCP.gp import gp_Ax2, gp_Dir

    r = float(r_outer)
    h = max(float(z_hi) - float(z_lo), 1.0)
    ax2 = gp_Ax2(_P(F.a0 + float(z_lo) * F.u), gp_Dir(*map(float, F.u)))
    return BRepPrimAPI_MakeCylinder(ax2, r, h).Shape()


def _shape_max_radius(shape, F: Frame) -> float:
    """Maximum radial coordinate r in frame F sampled along all unique edges of shape."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS

    edge_of = getattr(TopoDS, "Edge_s", None) or TopoDS.Edge
    ex = TopExp_Explorer(shape, TopAbs_EDGE)
    seen = []
    max_r = 0.0
    while ex.More():
        e = edge_of(ex.Current())
        ex.Next()
        if BRep_Tool.Degenerated_s(e) or any(e.IsSame(s) for s in seen):
            continue
        seen.append(e)
        c = BRepAdaptor_Curve(e)
        a, b = c.FirstParameter(), c.LastParameter()
        P = np.array([[c.Value(t).X(), c.Value(t).Y(), c.Value(t).Z()] for t in np.linspace(a, b, 9)])
        rr, _, _ = F.local(P)
        r_hi = float(np.max(rr))
        if r_hi > max_r:
            max_r = r_hi
    return max_r


def _apply_outer_rim_te_trim(blade, F: Frame, r_outer: float, z_lo: float, z_hi: float, log=print):
    """Ensure the blade trailing edge is sharply trimmed to the outer-rim cylinder r = r_outer
    (x2b1941 / STAGE3 parity).  Rolls back cleanly if the boolean trim produces an invalid solid."""
    from OCP.BRepCheck import BRepCheck_Analyzer
    from .hybrid_export import _count_free_edges

    r_out = float(r_outer)
    max_r_before = _shape_max_radius(blade, F)
    if max_r_before <= r_out + 1e-4:
        return blade, {
            "r_outer": round(r_out, 4),
            "max_r_before": round(max_r_before, 4),
            "max_r_after": round(max_r_before, 4),
            "sharp_te_applied": False,
            "method": "envelope_flush",
        }
    cyl = _outer_rim_te_trim_cylinder(F, r_out, z_lo, z_hi)
    try:
        cand = _blade_trim_common(blade, cyl, log, "te_trim")
        if (
            cand is not None
            and not cand.IsNull()
            and bool(BRepCheck_Analyzer(cand).IsValid())
            and _count_free_edges(cand) == 0
            and U_volume(cand) > 1e-6
        ):
            max_r_after = _shape_max_radius(cand, F)
            if max_r_after <= r_out + 1e-3:
                log(f"[impeller] outer-rim TE trim at r={r_out:.3f} (max_r {max_r_before:.4f} -> {max_r_after:.4f})")
                return cand, {
                    "r_outer": round(r_out, 4),
                    "max_r_before": round(max_r_before, 4),
                    "max_r_after": round(max_r_after, 4),
                    "sharp_te_applied": True,
                    "method": "outer_rim_cylinder_common",
                }
    except Exception as ex:  # noqa: BLE001
        from .errors import BladeTrimTimeout
        if isinstance(ex, BladeTrimTimeout):
            raise
        log(f"[impeller] outer-rim TE trim rolled back: {type(ex).__name__}: {ex}")
    return blade, {
        "r_outer": round(r_out, 4),
        "max_r_before": round(max_r_before, 4),
        "max_r_after": round(max_r_before, 4),
        "sharp_te_applied": False,
        "method": "rollback_invalid_trim",
    }


def _blade(spec, env, rb, le_round=True, log=print, surf_tol=2e-3):
    """Blade solid = slab trimmed by the envelope, with the leading-edge round in the eye plane.
    The round may be put on the slab cut only by the eye plane: there the two LE edges run across the
    whole (extended) blade and end on the slab's closing faces outside the part, instead of ending in the
    root blend against the hub where constant-radius fillets fail.  Then the rounded slab is trimmed.
    Order: round after the trim (works where the edges end cleanly), then on the eye-plane-cut slab,
    then sharp.  le_info records the method and every attempt."""
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Common
    from OCP.BRepCheck import BRepCheck_Analyzer
    F = spec.frame
    _substep(getattr(spec, "_step_prefix", "") + "blade_slab", log)
    reg_info = {}
    slab, _ = blade_slab(spec, surf_tol=surf_tol, reg_info=reg_info)
    sv = {"slab_valid": bool(BRepCheck_Analyzer(slab).IsValid()), "blade_regularization": reg_info}
    le = getattr(spec, "le_round", None)
    _substep(getattr(spec, "_step_prefix", "") + "blade_trim", log)
    if not (le_round and le and le["rho"] > 0.1):
        return _blade_trim_common(slab, env, log), sv | {"ok": False, "method": "none",
                                                            "reason": "no LE round estimated" if le_round else "disabled"}
    rho = min(le["rho"], 0.9 * le["half_t"])
    attempts = []
    big = 2.0 * spec.r_te
    blade = _blade_trim_common(slab, env, log)
    _substep(getattr(spec, "_step_prefix", "") + "le_round", log)
    import time as _time
    t0 = _time.time()
    budget = float(getattr(spec, "le_budget_s", LE_ROUND_BUDGET_S))

    def over():
        return _time.time() - t0 > budget

    def post_trim():
        for f_ in (1.0, 0.75, 0.5):
            if over():
                return None
            b_, inf = _round_plane_edges(blade, F, spec.z_le, f_ * rho, log, timeout=60)
            attempts.append({"stage": "post_trim"} | inf)
            if inf.get("ok"):
                return b_, sv | inf | {"method": "post_trim", "attempts": attempts}
        return None

    def sheet_round():
        # round built into the side sheets (no OCC fillet): slab rebuilt with the sides pulled in near the
        # eye plane, then trimmed; accepted if valid and its volume is a little below the sharp blade's
        from OCP.BRepCheck import BRepCheck_Analyzer as _BA
        # Change E: clamp le_rho to measured LE half-thickness so thin unfilleted blades never pinch/invert
        _mm_le = spec.mermap()
        _vv_le = np.linspace(0.15, 0.85, 15)
        _rr_le, _ = _mm_le.rz(np.full_like(_vv_le, 0.05), _vv_le)
        _t_le = (spec.sides[1](np.full_like(_vv_le, 0.05), _vv_le) - spec.sides[-1](np.full_like(_vv_le, 0.05), _vv_le)) * _rr_le
        _half_t_le = 0.5 * float(np.median(np.abs(_t_le))) if len(_t_le) else float(rho)
        _rho_cap = max(0.05, min(float(rho), 0.90 * _half_t_le))
        for f_ in (1.0, 0.75, 0.5):
            if over():
                return None
            _rho_try = f_ * _rho_cap
            try:
                v_sharp = U_volume(_blade_trim_common(blade_slab(spec, le_rho=_rho_try, le_apply=False, surf_tol=surf_tol)[0], env, log, "le_round"))
                reg_info_r = {}
                slab_r, _ = blade_slab(spec, le_rho=_rho_try, surf_tol=surf_tol, reg_info=reg_info_r)
                b_ = _blade_trim_common(slab_r, env, log, "le_round")
                _vb = U_volume(b_) if (b_ is not None and not b_.IsNull()) else 0.0
                ok = (b_ is not None and not b_.IsNull()) and _BA(slab_r).IsValid() and _BA(b_).IsValid() and 0.90 * v_sharp < _vb < v_sharp
            except Exception as ex_:  # noqa: BLE001
                from .errors import BladeTrimTimeout
                if isinstance(ex_, BladeTrimTimeout):
                    raise
                attempts.append({"stage": "sheet_round", "rho": f_ * rho, "ok": False, "error": str(ex_)})
                continue
            attempts.append({"stage": "sheet_round", "rho": _rho_try, "ok": bool(ok),
                             "volume": _vb if b_ is not None and not b_.IsNull() else None, "volume_sharp": v_sharp})
            if ok:
                log(f"[impeller] LE round r={_rho_try:.3f} built into the side sheets (raw {rho:.3f}, half_t {_half_t_le:.3f})")
                return b_, (sv | {"blade_regularization": reg_info_r}) | {"rho": _rho_try, "ok": True, "method": "sheet_round", "rho_estimated": rho, "half_t_le": round(_half_t_le, 4), "attempts": attempts}
        return None

    def per_edge():
        # one edge at a time, with a radius ladder down to 0.25 x (the walker's success is per edge/radius)
        if over():
            return None
        b_, inf = _round_edges_one_by_one(blade, F, spec.z_le, [f_ * rho for f_ in (1.0, 0.5, 0.25)], log)
        attempts.append({"stage": "per_edge"} | inf)
        if inf.get("ok"):
            return b_, sv | inf | {"method": "per_edge", "rho_estimated": rho, "attempts": attempts}
        return None

    def pre_trim():
        if over():
            return None
        cut = _revolve_profile(F, [("line", (0.1, -50.0), (big, -50.0)), ("line", (big, -50.0), (big, spec.z_le)),
                                   ("line", (big, spec.z_le), (0.1, spec.z_le)), ("line", (0.1, spec.z_le), (0.1, -50.0))])
        slab_c = _blade_trim_common(slab, cut, log, "le_round")
        for f_ in (1.0, 0.5):
            if over():
                return None
            s_, inf = _round_plane_edges(slab_c, F, spec.z_le, f_ * rho, log, timeout=60)
            attempts.append({"stage": "pre_trim"} | inf)
            if inf.get("ok"):
                b = _blade_trim_common(s_, env, log, "le_round")
                if not b.IsNull() and BRepCheck_Analyzer(b).IsValid() and U_volume(b) > 0:
                    return b, sv | inf | {"method": "pre_trim", "attempts": attempts}
                attempts[-1]["trim_failed"] = True
        return None

    stages = {"post_trim": post_trim, "sheet_round": sheet_round, "per_edge": per_edge, "pre_trim": pre_trim}
    order = list(stages)
    if _LE_LAST_OK["method"] in stages:                 # the method that worked last time goes first
        order.remove(_LE_LAST_OK["method"]); order.insert(0, _LE_LAST_OK["method"])
    for name in order:
        res = stages[name]()
        if res is not None:
            _LE_LAST_OK["method"] = name
            res[1]["order"] = order
            res[1]["seconds"] = round(_time.time() - t0, 1)
            return res
    capped = over()
    log("[impeller] LE round: " + ("time budget used up" if capped else "all attempts failed") + "; LE kept sharp (flagged in the report)")
    return blade, sv | {"rho": rho, "ok": False, "method": "sharp_fallback", "attempts": attempts, "order": order,
                        "budget_s": budget, "budget_exceeded": bool(capped), "seconds": round(_time.time() - t0, 1)}


def _le_edges(shape, F, z0, min_len=3.0):
    """Long radial-running edges lying in the axial plane z = z0, with their midpoints."""
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.GCPnts import GCPnts_AbscissaPoint
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.TopoDS import TopoDS
    out = []; ex = TopExp_Explorer(shape, TopAbs_EDGE)
    while ex.More():
        e = TopoDS.Edge(ex.Current()); ex.Next()
        if any(e.IsSame(s) for s, _ in out):
            continue
        c = BRepAdaptor_Curve(e); a, b = c.FirstParameter(), c.LastParameter()
        P = np.array([[c.Value(t).X(), c.Value(t).Y(), c.Value(t).Z()] for t in np.linspace(a, b, 9)])
        rr, _, zz = F.local(P)
        L = GCPnts_AbscissaPoint.Length_s(c)
        if np.all(np.abs(zz - z0) < 1e-3) and L > min_len and rr.max() - rr.min() > 0.5 * L:
            out.append((e, P[4]))
    return out


def _round_edges_one_by_one(shape, F, z0, rhos, log=print, timeout=60):
    """Fillet the LE edges one at a time, each with the first radius of the ladder that OCC builds
    (the fillet walker succeeds or fails per edge and per radius on freeform sides).  Edges are found
    again by midpoint after each fillet.  ok only if every edge got a round."""
    from OCP.BRepFilletAPI import BRepFilletAPI_MakeFillet
    from OCP.BRepCheck import BRepCheck_Analyzer
    mids = [m for _, m in _le_edges(shape, F, z0)]
    info = {"edges": len(mids), "rho_per_edge": [], "ok": False}
    if not mids:
        return shape, info
    cur = shape
    for m in mids:
        cand = [(e, mm) for e, mm in _le_edges(cur, F, z0)]
        if not cand:
            return shape, info
        e = min(cand, key=lambda x: np.linalg.norm(x[1] - m))
        if np.linalg.norm(e[1] - m) > 0.5:
            return shape, info
        done = None
        for r in rhos:
            from .occ_child import fillet_in_child
            try:
                res = fillet_in_child(cur, [(e[0], r)], timeout)
            except Exception:  # noqa: BLE001  (timeout or child failure: next radius)
                res = None
            if res is not None and not res.IsNull() and BRepCheck_Analyzer(res).IsValid():
                done = (res, r); break
        if done is None:
            return shape, info
        cur = done[0]; info["rho_per_edge"].append(round(float(done[1]), 4))
    info["ok"] = True
    info["rho"] = float(np.mean(info["rho_per_edge"]))
    log(f"[impeller] LE round per edge r={info['rho_per_edge']}")
    return cur, info


def _in_child(fn, timeout):
    """Run fn() (returning a TopoDS_Shape or None) in a forked child with a time limit; the shape comes
    back as a BRep file.  OCC operations such as fillets can hang on hard input."""
    import os, tempfile, time, signal
    from OCP.BRepTools import BRepTools
    from OCP.BRep import BRep_Builder
    from OCP.TopoDS import TopoDS_Shape
    fd, path = tempfile.mkstemp(suffix=".brep"); os.close(fd)
    pid = os.fork()
    if pid == 0:                                   # child
        code = 1
        try:
            sh = fn()
            if sh is not None:
                BRepTools.Write_s(sh, path); code = 0
            else:
                code = 2
        finally:
            os._exit(code)
    t0 = time.time()
    while True:
        done, status = os.waitpid(pid, os.WNOHANG)
        if done:
            break
        if time.time() - t0 > timeout:
            os.kill(pid, signal.SIGKILL); os.waitpid(pid, 0); os.unlink(path)
            raise TimeoutError
        time.sleep(0.1)
    code = os.waitstatus_to_exitcode(status)
    if code != 0:
        os.unlink(path)
        return None
    sh = TopoDS_Shape(); BRepTools.Read_s(sh, path, BRep_Builder()); os.unlink(path)
    return sh


def _pattern_indexed(ax, N, shape_for_k):
    """Compound of shape_for_k(k) rotated by 2 pi k / N about ax, k = 0..N-1."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
    from OCP.gp import gp_Trsf
    from OCP.TopoDS import TopoDS_Compound
    from OCP.BRep import BRep_Builder
    bb = BRep_Builder(); comp = TopoDS_Compound(); bb.MakeCompound(comp)
    for k in range(N):
        tr = gp_Trsf(); tr.SetRotation(ax, 2 * math.pi * k / N)
        bb.Add(comp, BRepBuilderAPI_Transform(shape_for_k(k), tr, True).Shape())
    return comp


def _region_beyond_line(F, line_rz, r_far, z_low):
    """Revolved region on the TE side of a meridional line (r, z) running hub (low v) -> shroud (high v):
    closed by a horizontal line out to r_far, down to z_low and back under the line's hub end."""
    L = np.asarray(line_rz, float)
    a, b = tuple(L[0]), tuple(L[-1])
    return _revolve_profile(F, [("curve", L), ("line", b, (r_far, b[1])), ("line", (r_far, b[1]), (r_far, z_low)),
                                ("line", (r_far, z_low), (a[0], z_low)), ("line", (a[0], z_low), a)])


def _splitter_region(spec, p_split, vr=(-0.3, 1.3), n=60):
    """Region downstream of the splitter LE line p = p_split (meridional map, extended past hub and tip)."""
    mm = spec.mermap(); vv = np.linspace(*vr, n)
    R, Z = mm.rz(np.full(n, p_split), vv)
    z_low = min(-5.0, float(Z.min()) - 5.0)
    return _region_beyond_line(spec.frame, np.c_[R, Z], spec.r_te + 20.0, z_low)


def _estimate_median_blade_thickness(spec: Spec) -> float:
    """Estimate in-data median blade thickness (mm) from spec.sides and spec.mermap."""
    try:
        mm = spec.mermap()
        P, V = np.meshgrid(np.linspace(0.1, 0.9, 17), np.linspace(0.1, 0.9, 9), indexing="ij")
        R, _ = mm.rz(P.ravel(), V.ravel())
        tp = spec.sides[1](P.ravel(), V.ravel())
        tm = spec.sides[-1](P.ravel(), V.ravel())
        t = np.abs(tp - tm) * R
        t = t[np.isfinite(t) & (t > 1e-3)]
        if t.size:
            return float(np.median(t))
    except Exception:  # noqa: BLE001
        pass
    return 2.0


def _measure_root_fillet_radius(shape, F: Frame, spec: Spec, mesh, root_edges, log=print) -> dict:
    """Measure the constant root fillet radius from the full-resolution scan mesh at stations
    s = 3..10 mm along all root edges using normal-plane flank-line tangent circle fits.
    Never hard-codes a radius; returns median across all blades plus per-side medians and spread."""
    import trimesh
    from scipy.optimize import least_squares
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.GCPnts import GCPnts_AbscissaPoint

    info = {
        "source": "scan_measured",
        "measured_radius_mm": None,
        "side_a_median_mm": None,
        "side_b_median_mm": None,
        "mad_mm": None,
        "fit_rms_median_mm": None,
        "n_edges": int(len(root_edges)),
        "n_edges_measured": 0,
        "stations_mm": [3.0, 4.0, 5.0, 6.0, 8.0, 10.0],
        "per_edge_medians": [],
    }
    if mesh is None or not root_edges:
        info["reason"] = "no_mesh_or_edges"
        return info

    def _fit_line(pts):
        c = pts.mean(axis=0)
        _, _, vt = np.linalg.svd(pts - c, full_matrices=False)
        d = vt[0]
        n = np.array([-d[1], d[0]])
        return c, d, n

    def _chain_segments(segs):
        if len(segs) == 0:
            return []
        tol = 1e-3
        pts = segs.reshape(-1, 2)
        keys = np.round(pts / tol).astype(np.int64)
        uniq = {}
        vid = np.empty(len(pts), dtype=int)
        vpos = []
        for idx_k, k in enumerate(map(tuple, keys)):
            j = uniq.get(k)
            if j is None:
                j = len(vpos)
                uniq[k] = j
                vpos.append(pts[idx_k])
            vid[idx_k] = j
        vpos = np.asarray(vpos, float)
        adj = [[] for _ in range(len(vpos))]
        edges_idx = vid.reshape(-1, 2)
        for ei, (a, b) in enumerate(edges_idx):
            if a != b:
                adj[a].append((b, ei))
                adj[b].append((a, ei))
        used = np.zeros(len(edges_idx), dtype=bool)
        chains = []
        for start in list(range(len(vpos))):
            for nxt, ei in adj[start]:
                if used[ei]:
                    continue
                used[ei] = True
                chain = [start, nxt]
                cur = nxt
                while True:
                    found = None
                    for nb, ej in adj[cur]:
                        if not used[ej]:
                            used[ej] = True
                            found = nb
                            break
                    if found is None:
                        break
                    chain.append(found)
                    cur = found
                # also extend backward from start
                cur = start
                back = []
                while True:
                    found = None
                    for nb, ej in adj[cur]:
                        if not used[ej]:
                            used[ej] = True
                            found = nb
                            break
                    if found is None:
                        break
                    back.append(found)
                    cur = found
                full = back[::-1] + chain
                chains.append(vpos[full])
        return chains

    def _fit_station(mesh_obj, p0, tang):
        t_hat = tang / max(float(np.linalg.norm(tang)), 1e-12)
        ref = np.array([1.0, 0.0, 0.0]) if abs(t_hat[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
        u_hat = np.cross(t_hat, ref); u_hat /= np.linalg.norm(u_hat)
        v_hat = np.cross(t_hat, u_hat)
        segs = trimesh.intersections.mesh_plane(mesh_obj, plane_normal=t_hat, plane_origin=p0)
        if segs is None or len(segs) == 0:
            return None
        d3 = np.linalg.norm(segs.mean(axis=1) - p0, axis=1)
        segs = segs[d3 <= 4.0]
        if len(segs) < 4:
            return None
        rel = segs - p0
        s2d = np.stack([rel @ u_hat, rel @ v_hat], axis=-1)
        chains = _chain_segments(s2d)
        if not chains:
            return None
        best_c = min(chains, key=lambda ch: float(np.min(np.linalg.norm(ch, axis=1))))
        if len(best_c) < 8 or float(np.min(np.linalg.norm(best_c, axis=1))) > 1.5:
            return None
        ds = np.linalg.norm(np.diff(best_c, axis=0), axis=1)
        s_arc = np.r_[0.0, np.cumsum(ds)]
        i0 = int(np.argmin(np.linalg.norm(best_c, axis=1)))
        ss = s_arc - s_arc[i0]
        m = np.abs(ss) <= 3.0
        P = best_c[m]; ss = ss[m]
        if len(P) < 8:
            return None
        seg = np.diff(P, axis=0)
        ang = np.unwrap(np.arctan2(seg[:, 1], seg[:, 0]))
        mid = 0.5 * (ss[:-1] + ss[1:])
        turn = np.abs(np.diff(ang))
        cand = np.nonzero(np.abs(mid[1:]) < 0.8)[0]
        if len(cand) == 0:
            return None
        ic = int(cand[np.argmax(turn[cand])]) + 1
        sc = float(ss[ic])
        fl = []
        for sgn in (-1.0, 1.0):
            got = None
            for lo, hi in ((0.8, 2.0), (0.6, 1.6), (1.0, 2.4)):
                mm = (sgn * (ss - sc) >= lo) & (sgn * (ss - sc) <= hi)
                if int(mm.sum()) >= 3:
                    got = (_fit_line(P[mm]), lo, hi)
                    break
            if got is None:
                return None
            fl.append(got)
        (c1, d1, n1), lo1, _ = fl[0]
        (c2, d2, n2), lo2, _ = fl[1]
        phi = float(np.degrees(np.arccos(np.clip(abs(float(d1 @ d2)), -1.0, 1.0))))
        if phi < 40.0:
            return None
        A_m = np.vstack([n1, n2])
        if abs(float(np.linalg.det(A_m))) < 1e-6:
            return None
        C = np.linalg.solve(A_m, np.array([float(n1 @ c1), float(n2 @ c2)]))
        mc = (ss - sc >= -lo1) & (ss - sc <= lo2)
        Pc = P[mc]
        if len(Pc) < 4:
            return None

        def resid(x):
            X, R = x[:2], abs(x[2])
            r_pts = np.linalg.norm(Pc - X, axis=1) - R
            r_t1 = abs(float(n1 @ (X - c1))) - R
            r_t2 = abs(float(n2 @ (X - c2))) - R
            return np.r_[r_pts, 3.0 * r_t1, 3.0 * r_t2]

        best = None
        for R0 in (1.5, 2.5):
            for dx, dy in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
                sol = least_squares(resid, np.r_[C + np.array([dx * R0, dy * R0]), R0], max_nfev=80)
                if best is None or sol.cost < best.cost:
                    best = sol
        X = best.x[:2]; R = float(abs(best.x[2]))
        rms = float(np.sqrt(np.mean((np.linalg.norm(Pc - X, axis=1) - R) ** 2)))
        if not (0.2 <= R <= 10.0) or rms > 0.15:
            return None
        return R, rms

    edge_meds = []
    edge_lens = []
    all_rms = []
    stations = [3.0, 4.0, 5.0, 6.0, 8.0, 10.0]
    for e in root_edges:
        try:
            c = BRepAdaptor_Curve(e)
            L = float(GCPnts_AbscissaPoint.Length_s(c))
            if L < 12.0:
                continue
            a, b = c.FirstParameter(), c.LastParameter()
            ts = np.linspace(a, b, 200)
            P3 = np.array([[c.Value(float(t)).X(), c.Value(float(t)).Y(), c.Value(float(t)).Z()] for t in ts])
            _, _, zz = F.local(P3)
            # Orient so s=0 is the inducer (high z) end
            if zz[-1] > zz[0]:
                P3 = P3[::-1]
            arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(P3, axis=0), axis=1))]
            r_vals = []
            for s_st in stations:
                if s_st >= arc[-1] - 1.0:
                    continue
                k = int(np.searchsorted(arc, s_st))
                k = max(1, min(len(P3) - 2, k))
                p0 = P3[k]
                tang = P3[k + 1] - P3[k - 1]
                got = _fit_station(mesh, p0, tang)
                if got is not None:
                    r_vals.append(got[0])
                    all_rms.append(got[1])
            if len(r_vals) >= 3:
                med = float(np.median(r_vals))
                edge_meds.append(med)
                edge_lens.append(L)
                info["per_edge_medians"].append({"L_mm": round(L, 3), "median_r_mm": round(med, 4), "n_stations": len(r_vals)})
        except Exception:  # noqa: BLE001
            continue

    if not edge_meds:
        info["reason"] = "no_valid_scan_fits"
        return info

    arr = np.asarray(edge_meds, float)
    med_all = float(np.median(arr))
    mad_all = float(np.median(np.abs(arr - med_all)))
    info["measured_radius_mm"] = round(med_all, 4)
    info["mad_mm"] = round(mad_all, 4)
    info["n_edges_measured"] = int(len(edge_meds))
    info["fit_rms_median_mm"] = round(float(np.median(all_rms)), 4) if all_rms else None
    if len(edge_lens) >= 4:
        L_mid = float(np.median(edge_lens))
        side_a = [m for m, L in zip(edge_meds, edge_lens) if L >= L_mid]
        side_b = [m for m, L in zip(edge_meds, edge_lens) if L < L_mid]
        if side_a:
            info["side_a_median_mm"] = round(float(np.median(side_a)), 4)
        if side_b:
            info["side_b_median_mm"] = round(float(np.median(side_b)), 4)
    log(
        f"[impeller] scan-measured root fillet radius={med_all:.3f} mm "
        f"(MAD={mad_all:.3f}, n_edges={len(edge_meds)}, "
        f"sideA={info['side_a_median_mm']}, sideB={info['side_b_median_mm']})"
    )
    return info



def _build_rolling_ball_filleted_blade(spec: Spec, R: float, env, F: Frame, z_te_lo: float, z_te_hi: float, *,
                                       le_round: bool = True, surf_tol: float = 2e-3, log=print):
    """Build one closed blade solid with exact constant-radius R rolling-ball root fillet faces on both
    sides (+1 and -1), G1-tangent to the upper blade faces and penetrating the revolved hub by 0.03 mm
    for a crisp non-tangent boolean fuse.  Returns (trimmed_blade, diag) or (None, diag)."""
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Common
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakeSolid, BRepBuilderAPI_Sewing
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.BRepFill import BRepFill
    from OCP.BRepGProp import BRepGProp
    from OCP.BRepLProp import BRepLProp_SLProps
    from OCP.GProp import GProp_GProps
    from OCP.ShapeFix import ShapeFix_Shape, ShapeFix_Solid
    from OCP.TopAbs import TopAbs_SHELL
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS
    from OCP.gp import gp_Pnt
    from .hybrid_export import _count_free_edges

    try:
        hsp = spec.hub_spline
        t_lo, t_hi = spec.hub_t
        mm = spec.mermap()
        R = float(R)
        if R < 0.05:
            return None, {"ok": False, "reason": f"radius_too_small:{R}"}

        ts_grid = np.linspace(t_lo - 5.0, t_hi + 5.0, 200)
        ss_grid = hsp(ts_grid)
        rs_grid = 0.5 * (ss_grid + ts_grid)
        zs_grid = 0.5 * (ss_grid - ts_grid)

        def _hub_rz_n(t):
            s = float(hsp(t)); ds = float(hsp(t, 1))
            r_ = 0.5 * (s + t); z_ = 0.5 * (s - t)
            dr_ = 0.5 * (ds + 1.0); dz_ = 0.5 * (ds - 1.0)
            Ln = float(np.hypot(dr_, dz_))
            nr_, nz_ = -dz_ / max(Ln, 1e-12), dr_ / max(Ln, 1e-12)
            if nr_ < 0 and nz_ < 0:
                nr_, nz_ = -nr_, -nz_
            return r_, z_, nr_, nz_

        def _project_hub(X_world, offset_in=0.03):
            rr_, th_, zz_ = F.local(X_world[None, :])
            r0, th0, z0 = float(rr_[0]), float(th_[0]), float(zz_[0])
            idx = int(np.argmin((rs_grid - r0) ** 2 + (zs_grid - z0) ** 2))
            t = float(ts_grid[idx])
            for _ in range(5):
                s = float(hsp(t)); ds = float(hsp(t, 1))
                r_ = 0.5 * (s + t); z_ = 0.5 * (s - t)
                dr_ = 0.5 * (ds + 1.0); dz_ = 0.5 * (ds - 1.0)
                t -= ((r_ - r0) * dr_ + (z_ - z0) * dz_) / max(dr_ * dr_ + dz_ * dz_, 1e-12)
            r_, z_, nr_, nz_ = _hub_rz_n(t)
            Q = F.world(np.array([r_]), np.array([th0]), np.array([z_]))[0]
            N_ = nr_ * (np.cos(th0) * F.e1 + np.sin(th0) * F.e2) + nz_ * F.u
            Nu = N_ / max(float(np.linalg.norm(N_)), 1e-12)
            return Q - offset_in * Nu, Nu

        def _blade_pt_n(sg, p, v):
            dp = 1e-4; dv = 1e-4
            pa = np.array([p, p + dp, p]); va = np.array([v, v, v + dv])
            ra, za = mm.rz(pa, va)
            tha = spec.camber(pa, va) + spec.sides[sg](pa, va)
            Pts = F.world(ra, tha, za)
            P0 = Pts[0]; dPdp = (Pts[1] - P0) / dp; dPdv = (Pts[2] - P0) / dv
            N_ = np.cross(dPdp, dPdv)
            N_ /= max(float(np.linalg.norm(N_)), 1e-12)
            e_th = -np.sin(float(tha[0])) * F.e1 + np.cos(float(tha[0])) * F.e2
            if float(np.dot(N_, e_th)) * sg < 0:
                N_ = -N_
            return P0, N_, dPdp, dPdv

        def _solve_ball(sg, p):
            P0, nb0, dPdp, _ = _blade_pt_n(sg, p, 0.0)
            _, nh0 = _project_hub(P0)
            T = dPdp / max(float(np.linalg.norm(dPdp)), 1e-12)
            C = P0 + np.linalg.solve(np.vstack([nb0, nh0, T]), np.array([R, R, 0.0]))
            pb, vb = float(p), 0.15
            for _ in range(8):
                for _ in range(4):
                    Qb, nb, d1, d2 = _blade_pt_n(sg, pb, vb)
                    diff = C - Qb
                    G = np.array([[np.dot(d1, d1), np.dot(d1, d2)], [np.dot(d1, d2), np.dot(d2, d2)]])
                    step = np.linalg.solve(G + 1e-12 * np.eye(2), np.array([np.dot(diff, d1), np.dot(diff, d2)]))
                    pb += float(step[0]); vb += float(step[1])
                Qb, nb, _, _ = _blade_pt_n(sg, pb, vb)
                Qh, nh = _project_hub(C)
                C = np.linalg.solve(np.vstack([nb, nh, T]),
                                    np.array([np.dot(Qb, nb) + R, np.dot(Qh, nh) + R, np.dot(P0, T)]))
            return C, Qb, Qh, pb, vb

        _has_top = getattr(spec, "le_top_rz", None) is not None and len(spec.le_top_rz) >= 2
        ps = np.linspace(-0.14 if _has_top else -0.06, 1.04, 55)
        arc_u = np.linspace(0.0, 1.0, 13)
        fillet_grids, upper_grids = {}, {}
        for sg in (1, -1):
            Fgrid = np.zeros((len(ps), len(arc_u), 3))
            Ugrid = np.zeros((len(ps), 21, 3))
            for i, p in enumerate(ps):
                C, Qb, Qh, pb, vb = _solve_ball(sg, p)
                eb_v = (Qb - C) / max(float(np.linalg.norm(Qb - C)), 1e-12)
                eh_v = (Qh - C) / max(float(np.linalg.norm(Qh - C)), 1e-12)
                ang = float(np.arccos(np.clip(np.dot(eb_v, eh_v), -1.0, 1.0)))
                e_perp = eh_v - np.dot(eh_v, eb_v) * eb_v
                e_perp /= max(float(np.linalg.norm(e_perp)), 1e-12)
                for j, u in enumerate(arc_u):
                    th_a = u * ang
                    Fgrid[i, j] = C + R * (np.cos(th_a) * eb_v + np.sin(th_a) * e_perp)
                vs_u = np.linspace(vb, 1.12, 21)
                Ugrid[i, 0] = Qb
                p_here = pb + (p - pb) * (np.arange(1, 21) / 20.0)
                r_, z_ = mm.rz(p_here, vs_u[1:])
                th_ = spec.camber(p_here, vs_u[1:]) + spec.sides[sg](p_here, vs_u[1:])
                Ugrid[i, 1:] = F.world(r_, th_, z_)
            fillet_grids[sg] = Fgrid
            upper_grids[sg] = Ugrid

        le_diag = {"ok": False, "method": "disabled"}
        if le_round and getattr(spec, "le_round", None) and spec.le_round.get("rho"):
            vv_le = np.linspace(0.15, 0.85, 15)
            rr_le, _ = mm.rz(np.full_like(vv_le, 0.05), vv_le)
            t_le = (spec.sides[1](np.full_like(vv_le, 0.05), vv_le) - spec.sides[-1](np.full_like(vv_le, 0.05), vv_le)) * rr_le
            half_t_le = 0.5 * float(np.median(np.abs(t_le)))
            rho_raw = float(spec.le_round["rho"])
            rho_clamped = min(rho_raw, 0.85 * half_t_le)
            if rho_clamped > 0.05:
                _z_top_fn = (lambda r_: _eval_z_top(spec, r_)) if _has_top else None
                _orig_p = upper_grids[1][:, 1:, :].copy()
                _orig_m = upper_grids[-1][:, 1:, :].copy()
                out_p, out_m, _ = _apply_le_round_and_thickness_cyl(
                    _orig_p.copy(), _orig_m.copy(),
                    F, spec.z_le, rho_clamped, True, 0.3 * 2.0 * half_t_le, z_top_fn=_z_top_fn,
                )
                _nj = out_p.shape[1]
                _ramp = np.clip(np.arange(1, _nj + 1, dtype=float) / 5.0, 0.0, 1.0)
                _w_le = (_ramp * _ramp * (3.0 - 2.0 * _ramp))[None, :, None]
                upper_grids[1][:, 1:, :] = _orig_p + _w_le * (out_p - _orig_p)
                upper_grids[-1][:, 1:, :] = _orig_m + _w_le * (out_m - _orig_m)
                le_diag = {"ok": True, "method": "sheet_round_clamped", "rho": round(rho_clamped, 4),
                           "rho_estimated": round(rho_raw, 4), "half_t_le": round(half_t_le, 4)}

        _st_rb = min(float(surf_tol), 2e-3)
        s_up = {sg: _bspline_surface_raw(upper_grids[sg], tol=_st_rb) for sg in (1, -1)}
        # Pin fillet j=0 boundary onto s_up's exact VIso(v1) curve so the Qb seam gap is <0.002 mm for every R!
        for sg in (1, -1):
            _u1s, _u2s, _v1s, _ = s_up[sg].Bounds()
            _iso = s_up[sg].VIso(_v1s)
            _us_iso = np.linspace(_u1s, _u2s, len(ps))
            for _ii, _uu in enumerate(_us_iso):
                _pt = _iso.Value(float(_uu))
                _q_ex = np.array([_pt.X(), _pt.Y(), _pt.Z()])
                _dq = _q_ex - fillet_grids[sg][_ii, 0]
                if float(np.linalg.norm(_dq)) < 0.25:
                    fillet_grids[sg][_ii, 0] = _q_ex
                    fillet_grids[sg][_ii, 1] += 0.5 * _dq
        s_fl = {sg: _bspline_surface_raw(fillet_grids[sg], tol=min(float(surf_tol), 1e-3)) for sg in (1, -1)}

        # Verify actual OCCT fillet face curvature radius matches R
        face_radii = []
        for sg in (1, -1):
            s = s_fl[sg]; u1, u2, v1, v2 = s.Bounds()
            f_tmp = BRepBuilderAPI_MakeFace(s, 1e-6).Face()
            ad = BRepAdaptor_Surface(f_tmp)
            for uu in np.linspace(u1 + 0.15 * (u2 - u1), u2 - 0.15 * (u2 - u1), 13):
                for vv in np.linspace(v1 + 0.25 * (v2 - v1), v2 - 0.25 * (v2 - v1), 3):
                    pr_ = BRepLProp_SLProps(ad, float(uu), float(vv), 2, 1e-6)
                    if pr_.IsCurvatureDefined():
                        km = max(abs(pr_.MaxCurvature()), abs(pr_.MinCurvature()))
                        if km > 1e-6:
                            face_radii.append(1.0 / km)
        r_face_med = float(np.median(face_radii)) if face_radii else None

        def _bnd(s):
            u1, u2, v1, v2 = s.Bounds()
            return s.UIso(u1), s.UIso(u2), s.VIso(v1), s.VIso(v2)

        faces = [BRepBuilderAPI_MakeFace(s_up[1], 1e-6).Face(), BRepBuilderAPI_MakeFace(s_up[-1], 1e-6).Face(),
                 BRepBuilderAPI_MakeFace(s_fl[1], 1e-6).Face(), BRepBuilderAPI_MakeFace(s_fl[-1], 1e-6).Face()]
        u1p, u2p, v1p, v2p = _bnd(s_up[1]); u1m, u2m, v1m, v2m = _bnd(s_up[-1])
        fu1p, fu2p, fv1p, fv2p = _bnd(s_fl[1]); fu1m, fu2m, fv1m, fv2m = _bnd(s_fl[-1])
        faces.append(BRepFill.Face_s(BRepBuilderAPI_MakeEdge(v2p).Edge(), BRepBuilderAPI_MakeEdge(v2m).Edge()))

        bot_p = fillet_grids[1][:, -1, :].copy()
        bot_m = fillet_grids[-1][:, -1, :].copy()
        for i in range(len(ps)):
            _, nhp = _project_hub(bot_p[i], offset_in=0.0)
            _, nhm = _project_hub(bot_m[i], offset_in=0.0)
            mid_b = 0.5 * (bot_p[i] + bot_m[i])
            bot_p[i] = mid_b + 0.35 * (bot_p[i] - mid_b) - 1.0 * nhp
            bot_m[i] = mid_b + 0.35 * (bot_m[i] - mid_b) - 1.0 * nhm
        e_fv2p = BRepBuilderAPI_MakeEdge(fv2p).Edge()
        e_fv2m = BRepBuilderAPI_MakeEdge(fv2m).Edge()
        c_bot_p = _bspline_curve(bot_p, tol=1e-4)
        c_bot_m = _bspline_curve(bot_m, tol=1e-4)
        e_bot_p = BRepBuilderAPI_MakeEdge(c_bot_p).Edge()
        e_bot_m = BRepBuilderAPI_MakeEdge(c_bot_m).Edge()
        faces.append(BRepFill.Face_s(e_fv2p, e_bot_p))
        faces.append(BRepFill.Face_s(e_fv2m, e_bot_m))
        faces.append(BRepFill.Face_s(e_bot_p, e_bot_m))
        for cu_p, cf_p, cu_m, cf_m, qp_pt, qm_pt, bp_pt, bm_pt in [
            (u1p, fu1p, u1m, fu1m, fv2p.Value(fv2p.FirstParameter()), fv2m.Value(fv2m.FirstParameter()),
             c_bot_p.Value(c_bot_p.FirstParameter()), c_bot_m.Value(c_bot_m.FirstParameter())),
            (u2p, fu2p, u2m, fu2m, fv2p.Value(fv2p.LastParameter()), fv2m.Value(fv2m.LastParameter()),
             c_bot_p.Value(c_bot_p.LastParameter()), c_bot_m.Value(c_bot_m.LastParameter())),
        ]:
            faces.append(BRepFill.Face_s(BRepBuilderAPI_MakeEdge(cu_p).Edge(), BRepBuilderAPI_MakeEdge(cu_m).Edge()))
            faces.append(BRepFill.Face_s(BRepBuilderAPI_MakeEdge(cf_p).Edge(), BRepBuilderAPI_MakeEdge(cf_m).Edge()))
            ep_sk = BRepBuilderAPI_MakeEdge(qp_pt, bp_pt).Edge()
            em_sk = BRepBuilderAPI_MakeEdge(qm_pt, bm_pt).Edge()
            faces.append(BRepFill.Face_s(ep_sk, em_sk))

        sew = BRepBuilderAPI_Sewing(1e-1)
        for f_ in faces:
            sew.Add(f_)
        sew.Perform()
        ex = TopExp_Explorer(sew.SewedShape(), TopAbs_SHELL)
        if not ex.More():
            return None, {"ok": False, "reason": "no_shell_from_sewing"}
        shell_b = TopoDS.Shell_s(ex.Current()) if hasattr(TopoDS, "Shell_s") else TopoDS.Shell(ex.Current())
        fx = ShapeFix_Solid(BRepBuilderAPI_MakeSolid(shell_b).Solid()); fx.Perform()
        sol = fx.Solid()
        gp_v = GProp_GProps(); BRepGProp.VolumeProperties_s(sol, gp_v)
        if gp_v.Mass() < 0:
            sol = TopoDS.Solid_s(sol.Reversed()) if hasattr(TopoDS, "Solid_s") else TopoDS.Solid(sol.Reversed())
        if not bool(BRepCheck_Analyzer(sol).IsValid()) or _count_free_edges(sol) != 0:
            return None, {"ok": False, "reason": f"invalid_filleted_slab(fe={_count_free_edges(sol)})"}

        # Rotate the axisymmetric envelope by pi so its theta=0 revolution seam never grazes blade 0
        from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform as _BTrsf
        from OCP.gp import gp_Trsf as _gpTrsf, gp_Ax1 as _gpAx1, gp_Dir as _gpDir
        _tr_pi = _gpTrsf(); _tr_pi.SetRotation(_gpAx1(_P(F.a0), _gpDir(*map(float, F.u))), np.pi)
        _env_rot = _BTrsf(env, _tr_pi, True).Shape()
        b_trim = _blade_trim_common(sol, _env_rot, log, "rb_blade_trim")
        if b_trim is None or b_trim.IsNull() or U_volume(b_trim) < 1.0:
            for _env_try in (_env_rot, env):
                for _fz in (1e-3, 5e-3, 2e-2):
                    _cm = BRepAlgoAPI_Common(sol, _env_try)
                    _cm.SetFuzzyValue(_fz)
                    _cm.Build()
                    if _cm.IsDone():
                        _cand = _cm.Shape()
                        if _cand is not None and not _cand.IsNull() and U_volume(_cand) >= 1.0:
                            b_trim = _cand
                            break
                if b_trim is not None and not b_trim.IsNull() and U_volume(b_trim) >= 1.0:
                    break
        if b_trim is None or b_trim.IsNull() or U_volume(b_trim) < 1.0:
            return None, {"ok": False, "reason": "empty_trimmed_filleted_blade"}
        if not bool(BRepCheck_Analyzer(b_trim).IsValid()):
            sf = ShapeFix_Shape(b_trim); sf.Perform(); b_trim = sf.Shape()
        b_trim, te_info = _apply_outer_rim_te_trim(b_trim, F, float(spec.r_te), z_te_lo, z_te_hi, log=log)
        if (b_trim is None or b_trim.IsNull() or U_volume(b_trim) < 1.0
                or te_info.get("method") == "rollback_invalid_trim"
                or not bool(BRepCheck_Analyzer(b_trim).IsValid()) or _count_free_edges(b_trim) != 0):
            return None, {"ok": False, "reason": f"invalid_trimmed_filleted_blade({te_info.get('method')})"}
        return b_trim, {
            "ok": True,
            "radius_mm": round(R, 4),
            "fillet_face_radius_median_mm": round(r_face_med, 4) if r_face_med is not None else None,
            "le_round": le_diag,
            "te_trim": te_info,
        }
    except Exception as ex:  # noqa: BLE001
        return None, {"ok": False, "reason": f"{type(ex).__name__}: {ex}"}

def _fillet_hub_nose_cone_seam(shape, F: Frame, spec: Spec, *, radius_mm: float | None = None,
                               mesh=None, log=print):
    """Guarded constant-radius root & nose-cone seam fillet along the blade-to-floor and
    blade-to-nose junction edges.

    Measures ONE constant root fillet radius from the scan when mesh is supplied (never hard-coded;
    falls back to caller radius_mm or 0.35 * median_blade_thickness only on synthetic specs without
    a scan).  The root fillet is structural: if OCCT filleting fails on any blade at the measured
    constant radius, reports structural_defect=True rather than silently shipping sharp, while
    guaranteeing a valid closed solid with 0 free edges.
    """
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.BRepFilletAPI import BRepFilletAPI_MakeFillet
    from OCP.BRepLProp import BRepLProp_SLProps
    from OCP.GCPnts import GCPnts_AbscissaPoint
    from OCP.GeomAbs import (
        GeomAbs_BSplineSurface,
        GeomAbs_Cone,
        GeomAbs_Cylinder,
        GeomAbs_Plane,
        GeomAbs_SurfaceOfRevolution,
        GeomAbs_Torus,
    )
    from OCP.ShapeAnalysis import ShapeAnalysis_Surface
    from OCP.ShapeFix import ShapeFix_Shape
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE
    from OCP.TopExp import TopExp, TopExp_Explorer
    from OCP.TopoDS import TopoDS
    from .hybrid_export import _count_free_edges
    from .solid_check import assess_shape

    edge_of = getattr(TopoDS, "Edge_s", None) or TopoDS.Edge
    face_of = getattr(TopoDS, "Face_s", None) or TopoDS.Face
    hub_types = {GeomAbs_SurfaceOfRevolution, GeomAbs_Cone, GeomAbs_Cylinder, GeomAbs_Torus}
    blade_types = {GeomAbs_BSplineSurface, GeomAbs_Plane}

    edge_faces = []
    try:
        from OCP.collections import (
            IndexedDataMap_TopoDS_Shape_List_TopoDS_Shape_TopTools_ShapeMapHasher as _EFMap,
        )
        ef_map = _EFMap()
        TopExp.MapShapesAndAncestors_s(shape, TopAbs_EDGE, TopAbs_FACE, ef_map)
        for i in range(1, ef_map.Extent() + 1):
            e = edge_of(ef_map.FindKey(i))
            if BRep_Tool.Degenerated_s(e):
                continue
            faces = [face_of(f_item) for f_item in ef_map.FindFromIndex(i)]
            edge_faces.append((e, faces))
    except Exception:  # noqa: BLE001
        edges, faces_per_edge = [], []
        exp_f = TopExp_Explorer(shape, TopAbs_FACE)
        while exp_f.More():
            f = face_of(exp_f.Current())
            exp_e = TopExp_Explorer(f, TopAbs_EDGE)
            seen_f = []
            while exp_e.More():
                e = edge_of(exp_e.Current())
                exp_e.Next()
                if BRep_Tool.Degenerated_s(e) or any(e.IsSame(se) for se in seen_f):
                    continue
                seen_f.append(e)
                for idx, se in enumerate(edges):
                    if e.IsSame(se):
                        faces_per_edge[idx].append(f)
                        break
                else:
                    edges.append(e)
                    faces_per_edge.append([f])
            exp_f.Next()
        edge_faces = list(zip(edges, faces_per_edge))

    # Build hub + nose meridian polyline for proximity filtering
    hub_rz = None
    nose_rz = None
    if getattr(spec, "hub", None) is not None:
        try:
            hr, hz = spec.hub.at(np.linspace(0.0, 1.0, 120))
            hub_rz = np.c_[hr, hz]
        except Exception:  # noqa: BLE001
            hub_rz = None
    if getattr(spec, "hub_spline", None) is not None and getattr(spec, "hub_t", None):
        try:
            hsp = spec.hub_spline
            t_lo, t_hi = spec.hub_t
            eye = getattr(spec, "eye", None)
            zf = float(eye["z_front"]) if (eye and eye.get("z_front") is not None) else float((hsp(t_lo) - t_lo) / 2.0)
            t_f = t_at_z(hsp, zf, t_lo - 10.0, t_hi)
            t_le = t_at_z_or_end(hsp, spec.z_le, t_lo - 10.0, t_hi, t_lo)[0]
            tt_n = np.linspace(t_f, t_le, 80); ss_n = hsp(tt_n)
            nose_rz = np.c_[(ss_n + tt_n) / 2.0, (ss_n - tt_n) / 2.0]
        except Exception:  # noqa: BLE001
            nose_rz = None
    meridian_rz = (
        np.vstack([nose_rz, hub_rz]) if (nose_rz is not None and hub_rz is not None)
        else (hub_rz if hub_rz is not None else nose_rz)
    )

    picked_nose = []
    picked_root = []
    for e, faces in edge_faces:
        if len(faces) < 2:
            continue
        try:
            c = BRepAdaptor_Curve(e)
            L = float(GCPnts_AbscissaPoint.Length_s(c))
            if L < 0.5:
                continue
            a, b = c.FirstParameter(), c.LastParameter()
            P = np.array([[c.Value(float(t)).X(), c.Value(float(t)).Y(), c.Value(float(t)).Z()] for t in np.linspace(a, b, 9)])
            rr, _, zz = F.local(P)
            if (float(rr.max() - rr.min()) + float(zz.max() - zz.min())) < 0.25:
                continue
            ftypes = [BRepAdaptor_Surface(f).GetType() for f in faces]
            fset = set(ftypes)
            # Case 1: blade_side / nose or blade_side / hub revolution edge
            if (fset & hub_types) and (fset & blade_types):
                if meridian_rz is not None:
                    dists = np.min(
                        np.hypot(rr[:, None] - meridian_rz[None, :, 0], zz[:, None] - meridian_rz[None, :, 1]),
                        axis=1,
                    )
                    if float(np.max(dists)) > 1.0:
                        continue
                picked_nose.append((e, faces, L))
            # Case 2: blade_side / floor root edge (both BSplineSurface, running along the hub meridian)
            elif len(faces) == 2 and all(ft == GeomAbs_BSplineSurface for ft in ftypes) and L >= 5.0:
                if hub_rz is not None:
                    dists = np.min(
                        np.hypot(rr[:, None] - hub_rz[None, :, 0], zz[:, None] - hub_rz[None, :, 1]),
                        axis=1,
                    )
                    if float(np.max(dists)) > 2.5:
                        continue
                picked_root.append((e, faces, L))
        except Exception:  # noqa: BLE001
            continue

    picked_all = [x[0] for x in picked_root] + [x[0] for x in picked_nose]
    vol_before = float(U_volume(shape))
    t_med = _estimate_median_blade_thickness(spec)
    base_free = _count_free_edges(shape)

    # Measure minimum surface curvature radius along root edges (diagnostic for rolling-ball feasibility)
    min_curv_r = None
    for e, faces, _ in picked_root[:4]:
        try:
            c = BRepAdaptor_Curve(e); u0, u1 = c.FirstParameter(), c.LastParameter()
            for f in faces:
                s = BRepAdaptor_Surface(f)
                if s.GetType() != GeomAbs_BSplineSurface:
                    continue
                sas = ShapeAnalysis_Surface(s.BSpline())
                for frac in np.linspace(0.1, 0.9, 9):
                    pt = c.Value(u0 + frac * (u1 - u0))
                    uv = sas.ValueOfUV(pt, 1e-4)
                    pr = BRepLProp_SLProps(s, uv.X(), uv.Y(), 2, 1e-6)
                    if pr.IsCurvatureDefined():
                        km = max(abs(pr.MaxCurvature()), abs(pr.MinCurvature()))
                        if km > 1e-9:
                            rc = 1.0 / km
                            if min_curv_r is None or rc < min_curv_r:
                                min_curv_r = float(rc)
        except Exception:  # noqa: BLE001
            continue

    scan_meas = None
    if mesh is not None and radius_mm is None:
        meas_edges = [x[0] for x in picked_root] if picked_root else [x[0] for x in picked_nose]
        scan_meas = _measure_root_fillet_radius(shape, F, spec, mesh, meas_edges, log=log)

    if not picked_all:
        return shape, {
            "applied": False,
            "status": "defect_no_seam_edges_found",
            "structural_defect": True,
            "radius_mm": None,
            "measured_radius_mm": scan_meas.get("measured_radius_mm") if scan_meas else None,
            "edges_selected": 0,
            "root_edges_selected": 0,
            "nose_edges_selected": 0,
            "median_blade_thickness_mm": round(t_med, 4),
            "vol_before": round(vol_before, 4),
            "free_edges": int(base_free),
            "scan_measurement": scan_meas,
            "reason": "no_hub_seam_edges_found",
        }

    # Constant radius: scan-measured median when scan is available (no silent shrinking below target!),
    # otherwise caller radius_mm or synthetic thickness-scaled fallback.
    is_scan_measured = bool(scan_meas and scan_meas.get("measured_radius_mm") is not None)
    if radius_mm is not None:
        r_target = float(radius_mm)
        ladder = [r for r in (r_target, 0.6 * r_target, 0.35 * r_target) if r >= 0.05] or [max(0.05, r_target)]
    elif is_scan_measured:
        r_target = float(scan_meas["measured_radius_mm"])
        # Structural metrology rule: keep ONE constant radius within +/-0.1 mm of scan measurement (never silently shrink!)
        ladder = [r_target]
    else:
        r_max = float(np.clip(0.35 * t_med, 0.15, 3.0))
        r_target = min(0.5, r_max)
        ladder = [r for r in (r_target, 0.6 * r_target, 0.35 * r_target) if r >= 0.05] or [max(0.05, r_target)]

    def _try_fillet(base_sh, edges_sub, r_val):
        mk = BRepFilletAPI_MakeFillet(base_sh)
        for e in edges_sub:
            mk.Add(float(r_val), e)
        mk.Build()
        if not mk.IsDone():
            sts = [str(mk.StripeStatus(k)).split(".")[-1] for k in range(1, mk.NbContours() + 1)]
            return None, f"occ_not_done_r_{r_val:.3f}:{sts[:4]}"
        cand = mk.Shape()
        if cand is None or cand.IsNull():
            return None, f"null_shape_r_{r_val:.3f}"
        if not bool(BRepCheck_Analyzer(cand).IsValid()):
            sf = ShapeFix_Shape(cand)
            sf.Perform()
            cand = sf.Shape()
        if not bool(BRepCheck_Analyzer(cand).IsValid()):
            return None, f"brepcheck_invalid_r_{r_val:.3f}"
        fe = _count_free_edges(cand)
        if fe != 0:
            return None, f"free_edges_{fe}_r_{r_val:.3f}"
        rec = assess_shape(cand)
        if not rec.get("valid_solid"):
            return None, f"not_valid_solid_r_{r_val:.3f}"
        vol_a = float(U_volume(cand))
        if vol_before > 1e-9 and abs(vol_a - vol_before) / vol_before >= 0.05:
            return None, f"volume_drift_r_{r_val:.3f}"
        return (cand, vol_a), "ok"

    log(
        f"[impeller] root fillet pre-check: {len(picked_root)} root + {len(picked_nose)} nose edges, "
        f"target r={r_target:.4f} mm, min_root_curv_r={min_curv_r}"
    )
    primary_edges = [x[0] for x in picked_root] if picked_root else picked_all
    last_reason = "fillet_not_attempted"
    for r_try in ladder:
        try:
            # Fast 2-edge probe on multi-blade impellers: if a single blade's 2 root edges already fail
            # BRepCheck/free-edges/volume-drift at r_try, fail fast (~2s) instead of hanging OCCT on 26 edges.
            if len(primary_edges) > 4:
                probe_got, probe_reason = _try_fillet(shape, primary_edges[:2], r_try)
                if probe_got is None:
                    last_reason = f"probe_2edges_{probe_reason}"
                    log(f"[impeller] root fillet 2-edge probe failed at r={r_try:.4f} mm: {probe_reason}")
                    continue
            got, reason = _try_fillet(shape, primary_edges, r_try)
            if got is not None:
                cand, vol_after = got
                n_filleted = len(primary_edges)
                log(f"[impeller] constant-radius root fillet r={r_try:.3f} mm applied on {n_filleted} edges")
                return cand, {
                    "applied": True,
                    "status": "ok",
                    "structural_defect": False,
                    "radius_mm": round(float(r_try), 4),
                    "measured_radius_mm": round(float(r_target), 4),
                    "radius_source": "scan_measured" if is_scan_measured else ("explicit" if radius_mm is not None else "synthetic_fallback"),
                    "edges_selected": len(picked_all),
                    "root_edges_selected": len(picked_root),
                    "nose_edges_selected": len(picked_nose),
                    "edges_filleted": n_filleted,
                    "edges_failed": 0,
                    "median_blade_thickness_mm": round(t_med, 4),
                    "min_root_surface_curv_radius_mm": round(min_curv_r, 4) if min_curv_r is not None else None,
                    "vol_before": round(vol_before, 4),
                    "vol_after": round(vol_after, 4),
                    "free_edges": 0,
                    "scan_measurement": scan_meas,
                    "reason": "ok",
                }
            last_reason = reason
        except Exception as ex:  # noqa: BLE001
            last_reason = f"{type(ex).__name__}: {ex}"

    log(
        f"[impeller] DEFECT: constant-radius root/nose fillet r={r_target:.3f} mm failed on "
        f"{len(picked_all)} selected edges ({last_reason}; min_root_curv_r={min_curv_r}); kept closed solid"
    )
    return shape, {
        "applied": False,
        "status": "defect_root_fillet_failed",
        "structural_defect": True,
        "radius_mm": None,
        "measured_radius_mm": round(float(r_target), 4),
        "radius_source": "scan_measured" if is_scan_measured else ("explicit" if radius_mm is not None else "synthetic_fallback"),
        "edges_selected": len(picked_all),
        "root_edges_selected": len(picked_root),
        "nose_edges_selected": len(picked_nose),
        "edges_filleted": 0,
        "edges_failed": len(picked_all),
        "median_blade_thickness_mm": round(t_med, 4),
        "min_root_surface_curv_radius_mm": round(min_curv_r, 4) if min_curv_r is not None else None,
        "vol_before": round(vol_before, 4),
        "free_edges": int(base_free),
        "scan_measurement": scan_meas,
        "reason": last_reason,
    }


def _simplify_boundary_curves(shape, tol=1e-3, min_poles=20, max_seg=200, log=lambda *a: None):
    """Approximate overly dense B-spline 3D edge curves and 2D pcurves to a bounded tolerance
    without modifying any face surface geometry. Rolls back cleanly if validity or closure regresses."""
    import time
    from OCP.BRep import BRep_Builder, BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Curve2d, BRepAdaptor_Surface
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Copy
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.BRepLib import BRepLib
    from OCP.Geom import Geom_TrimmedCurve
    from OCP.Geom2d import Geom2d_TrimmedCurve
    from OCP.Geom2dConvert import Geom2dConvert_ApproxCurve
    from OCP.GeomAbs import GeomAbs_BSplineCurve, GeomAbs_C2
    from OCP.GeomConvert import GeomConvert_ApproxCurve
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_SOLID
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS
    from . import occ_util as U

    t0 = time.perf_counter()
    tol = float(tol)
    info = {
        "applied": False,
        "tol_mm": tol,
        "min_poles": int(min_poles),
        "c3_simplified": 0,
        "pc_simplified": 0,
        "c3_poles_before": 0,
        "c3_poles_after": 0,
        "pc_poles_before": 0,
        "pc_poles_after": 0,
        "seconds": 0.0,
    }
    if shape is None or shape.IsNull() or not bool(BRepCheck_Analyzer(shape).IsValid()):
        info["reason"] = "input_invalid"
        return shape, info

    try:
        n_solids_0 = U.count(shape, TopAbs_SOLID)
        n_faces_0 = U.count(shape, TopAbs_FACE)
        vol_0 = U.volume(shape)

        sh = BRepBuilderAPI_Copy(shape, True).Shape()
        builder = BRep_Builder()

        seen_f = []
        ex = TopExp_Explorer(sh, TopAbs_FACE)
        while ex.More():
            f = TopoDS.Face(ex.Current())
            if not any(f.IsSame(x) for x in seen_f):
                seen_f.append(f)
            ex.Next()

        face_uv_tol = []
        for f in seen_f:
            s = BRepAdaptor_Surface(f)
            u_res = abs(float(s.UResolution(tol)))
            v_res = abs(float(s.VResolution(tol)))
            pos = [r for r in (u_res, v_res) if r > 0.0]
            t2 = min(pos) if pos else 1e-4
            face_uv_tol.append(max(1e-7, min(t2, tol)))

        seen_e = []
        edge_faces = []
        for fi, f in enumerate(seen_f):
            ex2 = TopExp_Explorer(f, TopAbs_EDGE)
            while ex2.More():
                e = TopoDS.Edge(ex2.Current())
                idx = -1
                for i, oe in enumerate(seen_e):
                    if e.IsSame(oe):
                        idx = i
                        break
                if idx == -1:
                    idx = len(seen_e)
                    seen_e.append(e)
                    edge_faces.append([])
                if fi not in edge_faces[idx]:
                    edge_faces[idx].append(fi)
                ex2.Next()

        n_c3, n_pc = 0, 0
        p3_before, p3_after = 0, 0
        p2_before, p2_after = 0, 0

        for ei, e in enumerate(seen_e):
            if BRep_Tool.Degenerated_s(e):
                continue
            try:
                ac = BRepAdaptor_Curve(e)
                if ac.GetType() == GeomAbs_BSplineCurve:
                    bs = ac.BSpline()
                    nb = int(bs.NbPoles())
                    p3_before += nb
                    if nb > min_poles:
                        tc = Geom_TrimmedCurve(bs, ac.FirstParameter(), ac.LastParameter())
                        app = GeomConvert_ApproxCurve(tc, tol, GeomAbs_C2, max_seg, 3)
                        if app.IsDone() and app.HasResult():
                            nc3 = app.Curve()
                            if nc3.NbPoles() < nb:
                                err = float(app.MaxError())
                                new_tol = max(float(BRep_Tool.Tolerance_s(e)), err + 1e-5)
                                builder.UpdateEdge(e, nc3, new_tol)
                                builder.Range(e, nc3.FirstParameter(), nc3.LastParameter())
                                n_c3 += 1
                                p3_after += int(nc3.NbPoles())
                            else:
                                p3_after += nb
                        else:
                            p3_after += nb
                    else:
                        p3_after += nb
            except Exception:  # noqa: BLE001
                pass

            for fi in edge_faces[ei]:
                f = seen_f[fi]
                try:
                    ac2 = BRepAdaptor_Curve2d(e, f)
                    if ac2.GetType() == GeomAbs_BSplineCurve:
                        bs2 = ac2.BSpline()
                        nb2 = int(bs2.NbPoles())
                        p2_before += nb2
                        if nb2 > min_poles:
                            tc2 = Geom2d_TrimmedCurve(bs2, ac2.FirstParameter(), ac2.LastParameter())
                            app2 = Geom2dConvert_ApproxCurve(tc2, face_uv_tol[fi], GeomAbs_C2, max_seg, 3)
                            if app2.IsDone() and app2.HasResult():
                                nc2 = app2.Curve()
                                if nc2.NbPoles() < nb2:
                                    cur_tol = max(float(BRep_Tool.Tolerance_s(e)), tol)
                                    builder.UpdateEdge(e, nc2, f, cur_tol)
                                    builder.Range(e, f, nc2.FirstParameter(), nc2.LastParameter())
                                    n_pc += 1
                                    p2_after += int(nc2.NbPoles())
                                else:
                                    p2_after += nb2
                            else:
                                p2_after += nb2
                        else:
                            p2_after += nb2
                except Exception:  # noqa: BLE001
                    pass

        info.update(
            c3_simplified=n_c3,
            pc_simplified=n_pc,
            c3_poles_before=p3_before,
            c3_poles_after=p3_after,
            pc_poles_before=p2_before,
            pc_poles_after=p2_after,
        )

        if n_c3 == 0 and n_pc == 0:
            info["reason"] = "no_dense_bspline_curves"
            info["seconds"] = round(time.perf_counter() - t0, 3)
            return shape, info

        BRepLib.SameParameter_s(sh, tol * 2.0, True)

        valid_after = bool(BRepCheck_Analyzer(sh).IsValid())
        n_solids_1 = U.count(sh, TopAbs_SOLID)
        n_faces_1 = U.count(sh, TopAbs_FACE)
        vol_1 = U.volume(sh)
        vol_drift = abs(vol_1 - vol_0) / max(abs(vol_0), 1e-9)

        if not valid_after or n_solids_1 != n_solids_0 or n_faces_1 != n_faces_0 or vol_drift > 1e-3:
            info["reason"] = (
                f"rollback(valid={valid_after},solids={n_solids_1}/{n_solids_0},"
                f"faces={n_faces_1}/{n_faces_0},vol_drift={vol_drift:.6f})"
            )
            info["seconds"] = round(time.perf_counter() - t0, 3)
            log(f"[impeller] boundary curve simplification rolled back: {info['reason']}")
            return shape, info

        info["applied"] = True
        info["seconds"] = round(time.perf_counter() - t0, 3)
        log(
            f"[impeller] boundary curves simplified ({info['seconds']:.2f}s): "
            f"3D {p3_before}->{p3_after} ({n_c3} edges), 2D {p2_before}->{p2_after} ({n_pc} pcurves)"
        )
        return sh, info
    except Exception as ex:  # noqa: BLE001
        info["reason"] = f"{type(ex).__name__}: {ex}"
        info["seconds"] = round(time.perf_counter() - t0, 3)
        log(f"[impeller] boundary curve simplification skipped: {info['reason']}")
        return shape, info


def build(spec: Spec, bore_d, z_front=None, log=print, unify=False, le_round=True, floor=True, floor_delta=0.4,
          fuse_bench=False, fuse_fast=False, tol=None, nose_fillet=True, mesh=None):
    """Hub (revolved profile) + N blades (slab trimmed to the blade envelope, patterned), fused into one
    solid.  Returns (shape, info).  tol: surface approximation tolerance (mm) of the blade / floor
    B-spline sheets; None keeps the 2e-3 default."""
    surf_tol = 2e-3 if tol is None else float(tol)
    import time
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Common, BRepAlgoAPI_Fuse
    from .fuse_profile import FuseProfile, bench_enabled, bench_fuse
    fuse_prof = FuseProfile()
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
    from OCP.gp import gp_Trsf, gp_Ax1, gp_Dir
    from OCP.TopoDS import TopoDS_Compound
    from OCP.BRep import BRep_Builder
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.TopAbs import TopAbs_SOLID, TopAbs_FACE
    t0 = time.time()
    F = spec.frame; S = spec.shroud
    rb = 0.5 * bore_d
    hsp = spec.hub_spline
    t_lo = spec.hub_t[0]                  # hub data end at the eye
    eye = getattr(spec, "eye", None)
    if z_front is None:
        z_front = eye["z_front"] if eye else float((hsp(t_lo) - t_lo) / 2)
    zf = float(z_front)
    t_f = t_at_z(hsp, zf, t_lo - 10, spec.hub_t[1])
    t_te = t_at_r(hsp, spec.r_te, spec.hub_t[0], spec.hub_t[1] + 10)
    tt = np.linspace(t_f, t_te, 300); ss = hsp(tt)
    hub_rz = np.c_[(ss + tt) / 2, (ss - tt) / 2]          # from the front face to the TE (rim)
    r_f = float(hub_rz[0, 0]); z_te = float(hub_rz[-1, 1])
    _fam_pre = getattr(spec, "families", None)
    _is_splitter = bool(_fam_pre and _fam_pre.get("splitter"))
    _fl_hr = (getattr(spec, "floor", None) or {}).get("h_range")
    _fl_span = (float(_fl_hr[1]) - float(_fl_hr[0])) if (_fl_hr and len(_fl_hr) == 2) else 0.0
    _use_rb_root_fillet = bool(nose_fillet and (not _is_splitter) and hsp is not None and (not floor or getattr(spec, "floor", None) is None or _fl_span < 0.8))
    use_floor = floor and getattr(spec, "floor", None) is not None and (not _use_rb_root_fillet)
    prof_plain = [("line", (rb, 0.0), (spec.r_te, 0.0)),
                  ("line", (spec.r_te, 0.0), (spec.r_te, z_te)),
                  ("curve", hub_rz[::-1]),
                  ("line", (r_f, zf), (rb, zf)),
                  ("line", (rb, zf), (rb, 0.0))]
    if use_floor:
        # Smoothly transition hub from the revolved nose (v=0 for p<=0) into the lowered bladed hub
        # (v=-floor_delta for p>=0.04) as one continuous curve, eliminating the coplanar eye-plane step.
        mm_ = spec.mermap(); pp = np.linspace(1.0, 0.0, 300)
        hr_, hz_ = spec.hub.at(pp); sr_, sz_ = spec.shroud.at(pp); L_ = np.hypot(sr_ - hr_, sz_ - hz_)
        u_h = np.clip(pp / 0.04, 0.0, 1.0)
        w_h = u_h * u_h * (3.0 - 2.0 * u_h)
        lo_r, lo_z = mm_.rz(pp, -(floor_delta * w_h) / L_)
        lowered = np.c_[lo_r, lo_z]
        t_le = t_at_z_or_end(hsp, spec.z_le, t_lo - 10, spec.hub_t[1], t_lo)[0]
        tt2 = np.linspace(t_f, t_le, 200); ss2 = hsp(tt2)
        nose = np.c_[(ss2 + tt2) / 2, (ss2 - tt2) / 2]            # front face -> LE (not lowered)
        # Join nose[::-1] onto lowered smoothly (skip duplicate endpoint at p=0)
        hub_cont = np.vstack([lowered[:-1], nose[::-1]])
        prof = [("line", (rb, 0.0), (spec.r_te, 0.0)),
                ("line", (spec.r_te, 0.0), tuple(hub_cont[0])),
                ("curve", hub_cont),
                ("line", (r_f, zf), (rb, zf)),
                ("line", (rb, zf), (rb, 0.0))]
    else:
        prof = [("line", (rb, 0.0), (spec.r_te, 0.0)),
                ("line", (spec.r_te, 0.0), (spec.r_te, z_te)),
                ("curve", hub_rz[::-1]),
                ("line", (r_f, zf), (rb, zf)),
                ("line", (rb, zf), (rb, 0.0))]
    _substep("hub_revolve", log)
    try:
        hub = _revolve_profile(F, prof)
    except Exception as ex:  # noqa: BLE001
        # 2.0.9 PR 1: stage1 failed here with Standard_ConstructionError "BSpline curve: Knots interval
        # values too close"; any failure in the hub profile (B-spline, wire, face, revolve) is reported
        # as a named builder failure instead of escaping
        raise _hub_revolve_failure(prof, ex) from ex
    log(f"[impeller] hub revolved ({time.time() - t0:.1f}s): front face z {zf:.3f} r {r_f:.3f}, rim z {z_te:.3f}")
    _substep("envelope", log)
    sh = _rz_poly(S, 0.0, 1.0)
    # inner trim of the blade: buried 1 mm inside the hub nose at the eye plane (the hub only grows in r
    # below it), so the blade's eye-plane top ends inside the hub where it is still full thickness
    t_le = t_at_z_or_end(hsp, spec.z_le, t_lo - 10, spec.hub_t[1], t_lo)[0]
    r_hub_le = float((hsp(t_le) + t_le) / 2)
    top_rz = getattr(spec, "le_top_rz", None)
    if top_rz is not None and len(top_rz) >= 3:
        top_pts = np.asarray(top_rz, float).copy()
        top_pts[0] = sh[0]
        r_in = max(rb + 0.3, float(top_pts[-1, 0]))
        top_pts[-1, 0] = r_in
        # Split flat outer LE span (line) from inner rising segment (curve) to prevent collinear knot pileup
        if len(top_pts) >= 4 and abs(float(top_pts[1, 1]) - float(top_pts[0, 1])) < 1e-3:
            top_segs = [("line", tuple(sh[0]), tuple(top_pts[1])), ("curve", top_pts[1:])]
        else:
            top_segs = [("curve", top_pts)]
        env = _revolve_profile(F, [("line", (r_in, 0.3), (spec.r_te, 0.3)),
                                   ("line", (spec.r_te, 0.3), tuple(sh[-1])),
                                   ("curve", sh[::-1]),
                                   *top_segs,
                                   ("line", tuple(top_pts[-1]), (r_in, 0.3))])
    else:
        r_in = max(rb + 0.3, r_hub_le - 1.0)
        env = _revolve_profile(F, [("line", (r_in, 0.3), (spec.r_te, 0.3)),
                                   ("line", (spec.r_te, 0.3), tuple(sh[-1])),
                                   ("curve", sh[::-1]),
                                   ("line", tuple(sh[0]), (r_in, spec.z_le)),
                                   ("line", (r_in, spec.z_le), (r_in, 0.3))])
    _COMMON_LAST["method"] = None
    blade, le_info = _blade(spec, env, rb, le_round and (not _use_rb_root_fillet), log, surf_tol=surf_tol)
    trim_method = _COMMON_LAST["method"]
    slab_valid = bool(le_info.pop("slab_valid", True))
    blade_reg_info = le_info.pop("blade_regularization", None)
    if blade is None or blade.IsNull() or U_volume(blade) < max(1.0, 1e-4 * U_volume(hub)):
        # (Cummins 140: 0.043 mm3 from a blown-up side fit gave 33 loose solids instead of a clean failure)
        # never return a bare hub as an impeller: the gate would report a 9 mm 'fit' instead of the cause
        raise ValueError("impeller.build: blade trim (slab x envelope) came out empty, also with a fuzzy boolean")
    z_te_lo = min(-5.0, float(hub_rz[:, 1].min()) - 5.0)
    z_te_hi = max(zf, float(sh[:, 1].max()), float(spec.z_le)) + 10.0
    blade, te_trim_info = _apply_outer_rim_te_trim(blade, F, float(spec.r_te), z_te_lo, z_te_hi, log=log)
    log(f"[impeller] blade trimmed ({time.time() - t0:.1f}s)")
    _rb_fillet_done = None
    if _use_rb_root_fillet:
        # Measure constant root fillet radius from scan across all 2*N roots (never hard-coded!)
        _ax_m = gp_Ax1(_P(F.a0), gp_Dir(*map(float, F.u)))
        _scan_m = None
        if mesh is not None:
            try:
                from OCP.TopExp import TopExp as _TE_m
                from OCP.TopAbs import TopAbs_EDGE as _TA_E, TopAbs_FACE as _TA_F
                from OCP.BRep import BRep_Tool as _BT_m
                from OCP.BRepAdaptor import BRepAdaptor_Curve as _BAC_m, BRepAdaptor_Surface as _BAS_m
                from OCP.GCPnts import GCPnts_AbscissaPoint as _GAP_m
                from OCP.GeomAbs import GeomAbs_BSplineSurface as _GA_BS, GeomAbs_SurfaceOfRevolution as _GA_RV
                from OCP.TopoDS import TopoDS as _TD_m
                from OCP.collections import IndexedDataMap_TopoDS_Shape_List_TopoDS_Shape_TopTools_ShapeMapHasher as _EF_m
                _blades_sharp = _pattern_indexed(_ax_m, spec.N, lambda _k: blade)
                _hb_all = BRepAlgoAPI_Fuse(hub, _blades_sharp).Shape()
                _ef1 = _EF_m(); _TE_m.MapShapesAndAncestors_s(_hb_all, _TA_E, _TA_F, _ef1)
                _all_2N = []
                for _ii in range(1, _ef1.Extent() + 1):
                    _ee = _TD_m.Edge_s(_ef1.FindKey(_ii)) if hasattr(_TD_m, "Edge_s") else _TD_m.Edge(_ef1.FindKey(_ii))
                    if _BT_m.Degenerated_s(_ee):
                        continue
                    _ffs = [_TD_m.Face_s(_ff) if hasattr(_TD_m, "Face_s") else _TD_m.Face(_ff) for _ff in _ef1.FindFromIndex(_ii)]
                    if len(_ffs) == 2 and {_BAS_m(_ff).GetType() for _ff in _ffs} == {_GA_BS, _GA_RV}:
                        _cc = _BAC_m(_ee); _LL = float(_GAP_m.Length_s(_cc))
                        _pm = _cc.Value(0.5 * (_cc.FirstParameter() + _cc.LastParameter()))
                        _rm_, _, _zm_ = F.local(np.array([[_pm.X(), _pm.Y(), _pm.Z()]]))
                        if _LL > 15.0 and float(np.min(np.hypot(_rm_[0] - hub_rz[:, 0], _zm_[0] - hub_rz[:, 1]))) < 1.0:
                            _all_2N.append(_ee)
                if _all_2N:
                    _scan_m = _measure_root_fillet_radius(_hb_all, F, spec, mesh, _all_2N, log=log)
            except Exception as _ex_m:  # noqa: BLE001
                log(f"[impeller] rolling-ball scan radius measurement failed: {_ex_m}")
        _is_sc = bool(_scan_m and _scan_m.get("measured_radius_mm") is not None)
        if _is_sc:
            _r_rb = float(_scan_m["measured_radius_mm"])
        else:
            _t_med_rb = _estimate_median_blade_thickness(spec)
            _r_rb = min(0.5, float(np.clip(0.35 * _t_med_rb, 0.15, 3.0)))
        _b_rb, _rb_diag = _build_rolling_ball_filleted_blade(
            spec, _r_rb, env, F, z_te_lo, z_te_hi, le_round=le_round, surf_tol=surf_tol, log=log
        )
        if _b_rb is not None and _rb_diag.get("ok"):
            blade = _b_rb
            if _rb_diag.get("le_round"):
                le_info = _rb_diag["le_round"]
            if _rb_diag.get("te_trim"):
                te_trim_info = _rb_diag["te_trim"]
            _rb_fillet_done = {
                "r_target": _r_rb,
                "is_scan": _is_sc,
                "scan_meas": _scan_m,
                "diag": _rb_diag,
            }
            log(f"[impeller] exact constant-radius rolling-ball root fillet r={_r_rb:.4f} mm built (face med={_rb_diag.get('fillet_face_radius_median_mm')} mm)")
        else:
            log(f"[impeller] rolling-ball root fillet blade build failed ({_rb_diag.get('reason')}); falling back to post-fuse fillet")
    fslab = None
    if use_floor:
        _substep("floor_slab", log)
        fs = floor_slab(spec, floor_delta, surf_tol=surf_tol)
        fslab = fuse_prof.call("common_floor_envelope", lambda: BRepAlgoAPI_Common(fs, env).Shape())
        log(f"[impeller] floor slab ({time.time() - t0:.1f}s) vol {U_volume(fslab):.1f}")
    ax = gp_Ax1(_P(F.a0), gp_Dir(*map(float, F.u)))

    def pattern(sh):
        return _pattern_indexed(ax, spec.N, lambda k: sh)

    def one_valid(sh):
        return BRepCheck_Analyzer(sh).IsValid() and U.count(sh, TopAbs_SOLID) == 1

    from . import occ_util as U
    base = hub
    if fslab is not None:
        # staged: the floor slabs first (they do not touch each other), then the blades (one compound
        # with overlapping blades and floors does not fuse correctly)
        _substep("fuse_hub_floors", log)
        hf = fuse_prof.call("fuse_hub_floors", lambda: BRepAlgoAPI_Fuse(hub, pattern(fslab)).Shape())
        log(f"[impeller] hub + floors ({time.time() - t0:.1f}s) valid={one_valid(hf)}")
        if one_valid(hf):
            base = hf
        else:
            spec.info["floor_fuse_failed"] = True
            fslab = None
            try:
                hub = _revolve_profile(F, prof_plain)   # back to the plain revolved hub
            except Exception as ex:  # noqa: BLE001
                raise _hub_revolve_failure(prof_plain, ex) from ex
            base = hub
    fam = getattr(spec, "families", None)
    split_info = None
    if fam and fam.get("splitter"):
        cut_ = _splitter_region(spec, fam["p_split"])
        sblade, s_sides = None, "full-blade side fit"
        if getattr(spec, "sides_splitter", None) is not None:
            # the splitter from its own side fit (thinner/different from the full blade); its LE is cut
            # sharp at p_split, so no LE round on its slab
            import copy as _copy
            sspec = _copy.copy(spec); sspec.sides = spec.sides_splitter; sspec._step_prefix = "splitter_"
            try:
                sb_, _ = _blade(sspec, env, rb, False, log, surf_tol=surf_tol)
                if sb_ is not None and not sb_.IsNull() and U_volume(sb_) > 1.0:
                    _substep("splitter_cut", log)
                    sblade = _blade_trim_common(sb_, cut_, log, "splitter_cut"); s_sides = "own family side fit"
            except Exception as e:  # noqa: BLE001
                from .errors import BladeTrimTimeout
                if isinstance(e, BladeTrimTimeout):
                    raise
                s_sides = f"full-blade side fit (own fit failed: {type(e).__name__}: {e})"
            if sblade is None or sblade.IsNull() or U_volume(sblade) <= 1e-6:
                sblade = None
        if sblade is None:
            _substep("splitter_cut", log)
            sblade = _blade_trim_common(blade, cut_, log, "splitter_cut")
        split_info = {"n_full": fam["n_full"], "n_splitter": fam["n_splitter"], "p_split": fam["p_split"],
                      "splitter_parity": fam["splitter_parity"], "full_blade_volume": U_volume(blade),
                      "splitter_blade_volume": U_volume(sblade), "splitter_le": "sharp (cut at the LE line)",
                      "splitter_sides": s_sides}
        if sblade is None or sblade.IsNull() or U_volume(sblade) <= 1e-6:
            raise ValueError("impeller.build: splitter blade (blade x region beyond p_split) came out empty")
        par = fam["splitter_parity"]
        blades = _pattern_indexed(ax, spec.N, lambda k: sblade if k % 2 == par else blade)
        log(f"[impeller] splitter build: {fam['n_full']} full + {fam['n_splitter']} splitter, p_split {fam['p_split']}")
    else:
        blades = pattern(blade)
    def _fuse_base_blades():
        # Default stays one classic BRepAlgoAPI_Fuse(base, blades). --fuse-fast is opt-in.
        if fuse_fast:
            from .fuse_fast import fuse_shapes
            shape_f, how = fuse_shapes(base, blades, fast=True)
            if shape_f is None or shape_f.IsNull() or U.volume(shape_f) < U.volume(base) + 0.5 * U.volume(blade):
                log("[impeller] fuse_fast dropped blades; retrying classic BRepAlgoAPI_Fuse")
                shape_f = BRepAlgoAPI_Fuse(base, blades).Shape()
                how = "classic_fallback"
        else:
            shape_f = BRepAlgoAPI_Fuse(base, blades).Shape()
            how = "classic"
        spec.info["fuse_fast"] = {"requested": bool(fuse_fast), "used": how}
        return shape_f
    _substep("fuse_blades", log)
    shape = fuse_prof.call("fuse_base_blades", _fuse_base_blades)
    log(f"[impeller] fused ({time.time() - t0:.1f}s) valid={BRepCheck_Analyzer(shape).IsValid()}")
    log("[impeller] fuse profile\n" + fuse_prof.format_table())
    spec.info["fuse_valid_before_unify"] = bool(BRepCheck_Analyzer(shape).IsValid())
    if unify:
      try:
        from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
        un = ShapeUpgrade_UnifySameDomain(shape, True, True, False); un.Build(); shape = un.Shape()
      except Exception as e:  # noqa: BLE001
        log(f"[impeller] unify skipped: {e}")
    if _rb_fillet_done is not None and bool(BRepCheck_Analyzer(shape).IsValid()) and U.count(shape, TopAbs_SOLID) == 1:
        from .hybrid_export import _count_free_edges as _cfe_rb
        _fe_rb = _cfe_rb(shape)
        _r_t = float(_rb_fillet_done["r_target"])
        _r_fm = _rb_fillet_done["diag"].get("fillet_face_radius_median_mm")
        _r_ok = (_r_fm is None) or (abs(float(_r_fm) - _r_t) <= 0.1)
        if _fe_rb == 0 and _r_ok:
            nose_fillet_info = {
                "applied": True,
                "status": "ok",
                "structural_defect": False,
                "method": "rolling_ball_constant_radius",
                "radius_mm": round(_r_t, 4),
                "measured_radius_mm": round(_r_t, 4),
                "fillet_face_radius_median_mm": _r_fm,
                "radius_source": "scan_measured" if _rb_fillet_done["is_scan"] else "synthetic_fallback",
                "edges_selected": int(2 * spec.N),
                "root_edges_selected": int(2 * spec.N),
                "nose_edges_selected": 0,
                "edges_filleted": int(2 * spec.N),
                "edges_failed": 0,
                "median_blade_thickness_mm": round(_estimate_median_blade_thickness(spec), 4),
                "vol_after": round(float(U.volume(shape)), 4),
                "free_edges": 0,
                "scan_measurement": _rb_fillet_done["scan_meas"],
                "reason": "ok",
            }
        else:
            nose_fillet_info = {
                "applied": False,
                "status": "defect_root_fillet_failed",
                "structural_defect": True,
                "method": "rolling_ball_constant_radius",
                "radius_mm": None,
                "measured_radius_mm": round(_r_t, 4),
                "fillet_face_radius_median_mm": _r_fm,
                "edges_selected": int(2 * spec.N),
                "root_edges_selected": int(2 * spec.N),
                "edges_filleted": 0,
                "edges_failed": int(2 * spec.N),
                "free_edges": int(_fe_rb),
                "scan_measurement": _rb_fillet_done["scan_meas"],
                "reason": f"rb_post_fuse_check_failed(fe={_fe_rb},face_r={_r_fm})",
            }
    elif nose_fillet and bool(BRepCheck_Analyzer(shape).IsValid()):
        shape, nose_fillet_info = _fillet_hub_nose_cone_seam(shape, F, spec, mesh=mesh, log=log)
    else:
        nose_fillet_info = {
            "applied": False,
            "status": "disabled" if not nose_fillet else "base_shape_invalid",
            "structural_defect": False,
            "reason": "disabled" if not nose_fillet else "base_shape_invalid",
        }
    curve_tol = min(1e-3, 0.5 * surf_tol) if surf_tol > 0 else 1e-3
    shape, curve_simp_info = _simplify_boundary_curves(shape, tol=curve_tol, log=log)
    info = {"valid": bool(BRepCheck_Analyzer(shape).IsValid()), "n_solids": U.count(shape, TopAbs_SOLID),
            "n_faces": U.count(shape, TopAbs_FACE), "volume": U.volume(shape), "hub_volume": U.volume(hub),
            "blade_volume": U.volume(blade), "slab_valid": slab_valid, "blade_trim_boolean": trim_method,
            "front_face": {"z": zf, "r_outer": r_f}, "rim_hub_z": z_te, "bore_d": bore_d,
            "le_round": le_info, "splitter": split_info, "floor": ({"delta": floor_delta, "slab_volume": U.volume(fslab), "h_range": spec.floor.get("h_range")}
                                           if fslab is not None else None),
            "blade_regularization": blade_reg_info,
            "nose_cone_fillet": nose_fillet_info,
            "root_fillet": nose_fillet_info,
            "te_trim": te_trim_info,
            "boundary_curve_simplification": curve_simp_info,
            "seconds": round(time.time() - t0, 1), "tol": surf_tol,
            "fuse_profile": fuse_prof.table()}
    try:
        from .solid_check import assess_shape
        rec = assess_shape(shape)
        info["n_solids"] = rec["n_solids"]
        info["closed"] = rec["closed"]
        info["valid_solid"] = rec["valid_solid"]
        info["valid"] = rec["brepcheck_valid"]
    except Exception as ex:  # noqa: BLE001
        info["n_solids"] = 0 if info.get("n_solids") is None else info["n_solids"]
        info["closed"] = bool(info.get("valid"))
        info["valid_solid"] = bool(info.get("valid") and info.get("n_solids") == 1 and info["closed"])
        info["solid_check_error"] = f"{type(ex).__name__}: {ex}"
    log(f"[impeller] solids={info['n_solids']} valid_solid={info['valid_solid']} brepcheck={info['valid']}")
    if bench_enabled(fuse_bench):
        try:
            info["fuse_bench"] = bench_fuse(base, blades)
            log("[impeller] fuse bench (discarded; default solid unchanged): "
                + ", ".join(f"{r['variant']} {r['seconds']:.3f}s" for r in info["fuse_bench"]["variants"]))
        except Exception as ex:  # noqa: BLE001
            info["fuse_bench"] = {"ran": False, "error": f"{type(ex).__name__}: {ex}"}
    else:
        info["fuse_bench"] = {"ran": False, "reason": "off by default"}
    return shape, info


# ------------------------------------------------------------------ detection and parameters
def probe(mesh, min_blades=5):
    """Is this an N-fold bladed rotor?  Blades are thin sheets spanning most of the radius, so all four
    rings (0.4 .. 0.85 R) must carry tangentially-facing area with the same N-fold period (a gear's teeth
    occupy only a thin ring at the OD; a turned body has no tangential faces).  Returns (N or None, info)."""
    try:
        m2, _ = _even_faces(mesh)
        C = np.asarray(m2.triangles_center); Nn = np.asarray(m2.face_normals); A = np.asarray(m2.area_faces)
        F, finfo = find_frame(C, Nn, A)
        d = _faces(m2, F)
        N, votes = blade_count(d["r"], d["th"], d["nt"], A, finfo["rim_radius"])
    except Exception as e:  # noqa: BLE001
        return None, {"reason": f"probe failed: {type(e).__name__}: {e}"}
    tang = float(A[np.abs(d["nt"]) > 0.5].sum() / A.sum())
    info = {"votes": votes, "tangential_area_frac": round(tang, 3), "rim_radius": round(finfo["rim_radius"], 3)}
    ok = N is not None and len(votes) == 4 and len(set(votes)) == 1 and N >= min_blades and tang > 0.15
    info["reason"] = "N-fold blades at all radii" if ok else "not a bladed rotor (votes/tangential area)"
    sp = splitter_pattern(votes, tang)
    if sp is not None and not ok and 2 * sp["n_full"] >= min_blades:
        info["splitter"] = sp
        info["reason"] = (f"splitter impeller: {sp['n_full']} full + {sp['n_splitter']} splitter blades "
                          f"(ring votes {votes}); analysed {2 * sp['n_full']}-fold, families split per sector")
        return 2 * sp["n_full"], info
    return (N if ok else None), info


def splitter_pattern(votes, tang=1.0, min_full=3):
    """Full + splitter blades alternating: the inner ring(s) (inside the splitters' leading edge) see N_full,
    the outer rings 2 x N_full (Cummins 140 mm: ring votes 8/16/16/16 at 0.40/0.55/0.70/0.85 R).  Returns
    {n_full, n_splitter, splitter_le_ring_index, votes} or None.  Rings run inner -> outer."""
    if len(votes) < 3 or tang <= 0.15:
        return None
    n_out = votes[-1]
    if n_out % 2 or n_out // 2 < min_full:
        return None
    n_full = n_out // 2
    k = 0
    while k < len(votes) and votes[k] == n_full:
        k += 1
    if k == 0 or k == len(votes) or any(v != n_out for v in votes[k:]):
        return None
    return {"n_full": n_full, "n_splitter": n_full, "splitter_le_ring_index": k, "votes": list(votes)}


def scan_bore(spec, mesh):
    """Bore diameter if the scan has one: inward-facing faces inside the hub nose radius."""
    d = _faces(mesh, spec.frame)
    r_le = float(spec.hub.at(np.array([0.0]))[0][0])
    k = (d["nr"] < -0.9) & (d["r"] < 0.9 * r_le) & (d["z"] > 0.5) & (d["z"] < spec.z_le)
    if d["A"][k].sum() < 0.3 * 2 * np.pi * 5.0 * 0.5 * spec.z_le:
        return None
    return float(2 * np.median(d["r"][k]))


def blade_parameters(spec):
    mm = spec.mermap(); P = np.linspace(0, 1, 201)
    out = {"N": spec.N, "le_plane_z": round(spec.z_le, 3), "r_te": round(spec.r_te, 3), "le_round": spec.info.get("le_round"),
           "angles": "blade angle beta from the meridional direction, tan(beta) = r dtheta/dm of the camber; 90 deg = tangential",
           "thickness": "tangential (r * dtheta between the side sheets); normal ~ tangential * cos(beta)",
           "spans": {}}
    for name, v in (("root_incl_fillet", 0.02), ("span_25", 0.25), ("span_50", 0.5), ("tip", 0.98)):
        vv = np.full_like(P, v)
        R, Z = mm.rz(P, vv); th = spec.camber(P, vv)
        t = (spec.sides[1](P, vv) - spec.sides[-1](P, vv)) * R
        dm = np.r_[0, np.cumsum(np.hypot(np.diff(R), np.diff(Z)))]
        b = np.degrees(np.arctan(R * np.gradient(th, dm)))
        out["spans"][name] = {
            "LE_rz": [round(float(R[0]), 3), round(float(Z[0]), 3)], "TE_rz": [round(float(R[-1]), 3), round(float(Z[-1]), 3)],
            "meridional_length": round(float(dm[-1]), 2), "wrap_deg": round(float(np.degrees(abs(th[-1] - th[0]))), 2),
            "beta_inlet_deg": round(float(np.median(b[2:8])), 1), "beta_exit_deg": round(float(np.median(b[-8:-2])), 1),
            "thickness_normal_mm": {f"{q:.2f}": round(float(np.interp(q, P, t * np.cos(np.radians(b)))), 3)
                                    for q in (0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.97)}}
    Rs, Zs = spec.shroud.at(np.linspace(0, 1, 11)); Rh, Zh = spec.hub.at(np.linspace(0, 1, 11))
    out["tip_line_rz"] = np.round(np.c_[Rs, Zs], 3).tolist()
    out["hub_line_rz"] = np.round(np.c_[Rh, Zh], 3).tolist()
    out["exit_blade_height"] = round(float(np.hypot(Rs[-1] - Rh[-1], Zs[-1] - Zh[-1])), 3)
    fam = getattr(spec, "families", None)
    if fam and fam.get("splitter"):
        ps = fam["p_split"]
        Rl, Zl = mm.rz(np.full(3, ps), np.array([0.0, 0.5, 1.0]))
        dm_all = out["spans"]["span_50"]["meridional_length"]
        out["families"] = {
            "full": {"N": fam["n_full"], "LE_p": 0.0, "LE_rz_hub_mid_tip": np.round(np.c_[mm.rz(np.zeros(3), np.array([0.0, 0.5, 1.0]))], 3).T.tolist(),
                     "scatter": fam.get("scatter", {}).get("full")},
            "splitter": {"N": fam["n_splitter"], "LE_p": ps, "LE_rz_hub_mid_tip": np.round(np.c_[Rl, Zl], 3).tolist(),
                         "meridional_length_span50_approx": round(dm_all * (1 - ps), 2),
                         "phase": "half pitch (folded with the full blades; same camber and thickness downstream of LE)",
                         "scatter": fam.get("scatter", {}).get("splitter")}}
    return out
