"""Synthetic forward simulator for the Phase-2 PINN proof-of-concept.

IMPORTANT — this is a SIMULATION to validate the reconstruction *algorithm*.
Phases showed real MotoGP timing carries no recoverable wind signal (bikes are
insensitive anemometers). Here we inject a KNOWN wind field with a
wind–time coupling strong enough to be detectable, generate noisy distributed
"sensor" timings, and later check the PINN recovers the injected field. It
proves the method works when signal exists; it is NOT a claim about real data.

Design
------
* Circuit = closed loop of ``n_segments`` timing sections, each with a 2D
  position, travel tangent and normal.
* Wind field ``W(x, y, t)`` is analytically **divergence-free** (uniform
  rotating flow + a Gaussian vortex, both from stream functions), and varies
  over ``n_windows`` time windows.
* Forward physics: a tailwind reduces a segment's time (linear, the fixed
  "physics branch") and a crosswind adds a quadratic drag penalty (the
  nonlinear part the residual MLP must learn).
* Confounders: per-rider skill offsets + a whole-lap common-mode pace swing
  (tyre/fuel/track), plus per-observation noise at the real ~95 ms floor.
* Sensors: ``n_riders`` × ``laps_per_window`` noisy replicates per segment per
  window are averaged; the whole-lap common mode is removed by per-window
  cross-segment centering, isolating the spatial (wind) signal — mirroring the
  real pipeline's common-mode/differential split.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class SimConfig:
    n_segments: int = 12
    n_windows: int = 6
    n_riders: int = 24
    laps_per_window: int = 3
    kappa: float = 0.03          # s per (m/s) along-track drag sensitivity (fixed physics)
    beta_cross: float = 0.004    # s per (m/s)^2 crosswind quadratic (residual-branch target)
    noise_ms: float = 95.0       # per-observation segment-time noise (real floor)
    pace_ms: float = 300.0       # whole-lap common-mode pace swing amplitude
    seed: int = 0


def circuit(n_segments: int, a: float = 1.0, b: float = 0.7):
    """Oval loop: return (positions, tangents, normals), each (M, 2)."""
    phi = 2 * np.pi * np.arange(n_segments) / n_segments
    pos = np.column_stack([a * np.cos(phi), b * np.sin(phi)])
    tang = np.column_stack([-a * np.sin(phi), b * np.cos(phi)])
    tang /= np.linalg.norm(tang, axis=1, keepdims=True)
    normal = np.column_stack([-tang[:, 1], tang[:, 0]])   # left normal
    return pos, tang, normal


def load_outline(key: str = "sepang") -> tuple[np.ndarray, str]:
    """Real track outline (lon/lat) normalised to ~unit scale.

    ``key`` names a cached file in package data (``data/<key>_outline.json``;
    e.g. sepang, silverstone, cota, redbullring, catalunya, portimao, losail).
    Returns (points (N,2) in normalised local coords, circuit name). Source:
    f1-circuits geojson, cached with provenance keys inside each json.
    """
    import json
    from pathlib import Path

    raw = json.loads((Path(__file__).parent / "data" / f"{key}_outline.json").read_text())
    lonlat = np.asarray(raw["coordinates_lonlat"], dtype=float)
    lat0 = np.deg2rad(lonlat[:, 1].mean())
    xy = np.column_stack([lonlat[:, 0] * np.cos(lat0) * 111_320.0,
                          lonlat[:, 1] * 110_540.0])        # equirectangular, metres
    xy -= xy.mean(axis=0)
    xy /= np.abs(xy).max()                                   # aspect-preserving unit scale
    return xy, raw["name"]


def circuit_from_polyline(points: np.ndarray, n_segments: int):
    """Place ``n_segments`` equal-arc-length sensors on a closed polyline.

    Same return contract as :func:`circuit`: (positions, tangents, normals).
    Positions are segment mid-arc points; tangents follow traversal order.
    """
    pts = np.asarray(points, dtype=float)
    if not np.allclose(pts[0], pts[-1]):
        pts = np.vstack([pts, pts[0]])                       # close the loop
    seg = np.diff(pts, axis=0)
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(seg, axis=1))])
    total = arc[-1]
    mid_s = (np.arange(n_segments) + 0.5) / n_segments * total
    idx = np.searchsorted(arc, mid_s, side="right") - 1
    frac = (mid_s - arc[idx]) / np.linalg.norm(seg[idx], axis=1)
    pos = pts[idx] + frac[:, None] * seg[idx]
    tang = seg[idx] / np.linalg.norm(seg[idx], axis=1, keepdims=True)
    normal = np.column_stack([-tang[:, 1], tang[:, 0]])
    return pos, tang, normal


def wind_field(pos: np.ndarray, tfrac: float) -> np.ndarray:
    """Divergence-free wind (m/s) at positions ``pos`` (N,2), time ``tfrac``∈[0,1].

    Uniform rotating flow + a moving Gaussian vortex. Both are curls of stream
    functions, so ``div W = 0`` exactly (verified analytically).
    """
    ang = np.pi * tfrac + 0.3                       # slow direction rotation
    speed = 4.0 + 1.5 * np.sin(2 * np.pi * tfrac)   # 2.5–5.5 m/s
    uniform = np.array([speed * np.cos(ang), speed * np.sin(ang)])

    cx, cy = 0.3 * np.cos(2 * np.pi * tfrac), 0.2 * np.sin(2 * np.pi * tfrac)
    dx, dy = pos[:, 0] - cx, pos[:, 1] - cy
    g = 3.0 * np.exp(-(dx ** 2 + dy ** 2) / 0.5)    # vortex strength envelope
    vortex = np.column_stack([g * dy, -g * dx])     # curl -> divergence-free

    return uniform[None, :] + vortex


def simulate(cfg: SimConfig | None = None, geometry=None) -> dict:
    """Generate the synthetic dataset. Returns a dict of arrays (see keys below).

    ``geometry`` optionally overrides the default oval with a (pos, tang,
    normal) triple, e.g. from :func:`circuit_from_polyline` on a real track.
    """
    cfg = cfg or SimConfig()
    rng = np.random.default_rng(cfg.seed)
    pos, tang, normal = geometry if geometry is not None else circuit(cfg.n_segments)
    M, T = pos.shape[0], cfg.n_windows
    tfrac = np.arange(T) / max(T - 1, 1)

    Wtrue = np.stack([wind_field(pos, tf) for tf in tfrac], axis=1)   # (M, T, 2)
    along = np.einsum("mtc,mc->mt", Wtrue, tang)
    cross = np.einsum("mtc,mc->mt", Wtrue, normal)
    speedfac = 1.0 + 0.5 * np.abs(tang[:, 0])                         # fake "straights" faster

    dt_phys = -cfg.kappa * speedfac[:, None] * along                 # tailwind -> faster
    dt_resid = cfg.beta_cross * speedfac[:, None] * cross ** 2       # crosswind quad penalty
    dt_wind = dt_phys + dt_resid                                     # (M, T) true wind effect, s

    # Distributed noisy sensors: average riders×laps after removing rider baseline.
    R, Lw = cfg.n_riders, cfg.laps_per_window
    base = rng.normal(0, 0.5, size=(R, M))                          # per-rider skill (removed)
    pace = cfg.pace_ms / 1000.0 * np.sin(2 * np.pi * tfrac + 1.0)   # whole-lap common mode (T,)
    noise_s = cfg.noise_ms / 1000.0

    D = np.zeros((M, T))
    for t in range(T):
        acc = np.zeros(M)
        for i in range(R):
            for _ in range(Lw):
                seg = base[i] + dt_wind[:, t] + pace[t] + rng.normal(0, noise_s, size=M)
                acc += seg - base[i]                               # remove known rider baseline
        D[:, t] = acc / (R * Lw)

    # Remove whole-lap common mode (per-window cross-segment centering) -> spatial signal.
    D = D - D.mean(axis=0, keepdims=True)
    dt_wind_c = dt_wind - dt_wind.mean(axis=0, keepdims=True)

    return {
        "pos": pos, "tang": tang, "normal": normal, "tfrac": tfrac,
        "Wtrue": Wtrue, "along": along, "cross": cross, "speedfac": speedfac,
        "D": D, "dt_wind_true": dt_wind_c,
        "kappa": cfg.kappa, "noise_averaged_ms": cfg.noise_ms / np.sqrt(R * Lw),
        "cfg": cfg,
    }
