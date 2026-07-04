"""Bayesian linear inverse: sector-time deltas -> wind vector (wx, wy).

Model (per time window), pooling all riders as a distributed sensor network:

    delta_ms_{rider, sector} = b0 + b1 * sin θ_sector + b2 * cos θ_sector + noise

fit with :class:`sklearn.linear_model.BayesianRidge`. Because a tailwind
*reduces* time, the recovered wind is ``(wx, wy) = -(b1, b2)``. An unknown
positive aero constant is absorbed into the coefficients, so magnitude is in
arbitrary units — direction and relative magnitude are what validate.

``BayesianRidge.sigma_`` gives the posterior covariance of ``(b1, b2)``, which
(negated indices aside) is the covariance of ``(wx, wy)`` for uncertainty
ellipses.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import BayesianRidge

from .geometry import wind_bearing


@dataclass
class WindEstimate:
    window: int
    center: pd.Timestamp
    wx: float
    wy: float
    cov: np.ndarray          # 2x2 posterior covariance of (wx, wy)
    n_obs: int

    @property
    def bearing_deg(self) -> float:
        return wind_bearing(self.wx, self.wy)

    @property
    def speed_au(self) -> float:
        """Relative magnitude (arbitrary units; see module docstring)."""
        return float(np.hypot(self.wx, self.wy))

    @property
    def significance(self) -> float:
        """Mahalanobis distance of zero-wind from the estimate, in sigmas.

        <2 means the estimate is statistically indistinguishable from "no
        wind"; the direction is then noise and should not be trusted.
        """
        w = np.array([self.wx, self.wy])
        return float(np.sqrt(w @ np.linalg.inv(self.cov) @ w))

    @property
    def is_significant(self) -> bool:
        return self.significance >= 2.0

    @property
    def bearing_reported(self):
        """Bearing only when significant; otherwise None (abstain)."""
        return self.bearing_deg if self.is_significant else None


def _features(headings_deg: np.ndarray, sectors: np.ndarray) -> np.ndarray:
    """Design rows [sin θ, cos θ] for each observation's sector (1-indexed)."""
    theta = np.deg2rad(headings_deg[sectors - 1])
    return np.column_stack([np.sin(theta), np.cos(theta)])


def fit_window(delta_ms: np.ndarray, sectors: np.ndarray,
               headings_deg: np.ndarray) -> tuple[float, float, np.ndarray]:
    """Fit one window. Returns (wx, wy, 2x2 covariance)."""
    X = _features(headings_deg, sectors)
    br = BayesianRidge(fit_intercept=True)
    br.fit(X, delta_ms)
    wx, wy = -br.coef_          # tailwind reduces time -> negate
    cov = br.sigma_             # covariance of coef; sign flip leaves it unchanged
    return float(wx), float(wy), np.asarray(cov)


def reconstruct(delta_df: pd.DataFrame, headings_deg) -> list[WindEstimate]:
    """Reconstruct wind per time window from confounder-free sector deltas."""
    headings = np.asarray(headings_deg, dtype=float)
    estimates: list[WindEstimate] = []
    for window, g in delta_df.groupby("window"):
        g = g.dropna(subset=["delta_ms"])
        if g["sector"].nunique() < 2 or len(g) < 4:
            continue  # need >=2 distinct headings to identify a 2-vector
        wx, wy, cov = fit_window(
            g["delta_ms"].to_numpy(float), g["sector"].to_numpy(int), headings
        )
        estimates.append(
            WindEstimate(window=int(window), center=g["window_center"].iloc[0],
                         wx=wx, wy=wy, cov=cov, n_obs=len(g))
        )
    return estimates


def estimates_to_frame(estimates: list[WindEstimate]) -> pd.DataFrame:
    return pd.DataFrame(
        [{"window": e.window, "center": e.center, "wx": e.wx, "wy": e.wy,
          "bearing_deg": e.bearing_deg, "bearing_reported": e.bearing_reported,
          "speed_au": e.speed_au, "significance": e.significance,
          "detectable": e.is_significant, "n_obs": e.n_obs}
         for e in estimates]
    )


# ===================================================================
# Phase 2: two-branch Physics-Informed Neural Network (synthetic PoC)
# ===================================================================
# Physics branch = FIXED drag map (tailwind reduces time), not trained.
# Residual branch = trained MLP learning the nonlinear (crosswind) correction.
# The wind field itself is a trainable coordinate network W(x, y, t); a
# divergence-free physics loss regularises it. MC-Dropout gives the posterior.

import torch
import torch.nn as nn


class WindFieldNet(nn.Module):
    """Coordinate MLP (x, y, t) -> wind (wx, wy). Dropout enables MC sampling."""

    def __init__(self, hidden: int = 64, p_drop: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3, hidden), nn.Tanh(), nn.Dropout(p_drop),
            nn.Linear(hidden, hidden), nn.Tanh(), nn.Dropout(p_drop),
            nn.Linear(hidden, hidden), nn.Tanh(), nn.Dropout(p_drop),
            nn.Linear(hidden, 2),
        )

    def forward(self, x, y, t):
        w = self.net(torch.stack([x, y, t], dim=-1))
        return w[..., 0], w[..., 1]


class ResidualNet(nn.Module):
    """3-layer MLP learning the correction the fixed physics branch misses."""

    def __init__(self, hidden: int = 32, p_drop: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3, hidden), nn.Tanh(), nn.Dropout(p_drop),
            nn.Linear(hidden, hidden), nn.Tanh(), nn.Dropout(p_drop),
            nn.Linear(hidden, 1),
        )

    def forward(self, along, cross, speedfac):
        return self.net(torch.stack([along, cross, speedfac], dim=-1)).squeeze(-1)


def _tensors(sim: dict, device="cpu") -> dict:
    """Pack the simulator output into torch tensors for training."""
    t = lambda a: torch.tensor(a, dtype=torch.float32, device=device)
    return {"pos": t(sim["pos"]), "tang": t(sim["tang"]), "normal": t(sim["normal"]),
            "speedfac": t(sim["speedfac"]), "tfrac": t(sim["tfrac"]),
            "D": t(sim["D"]), "kappa": float(sim["kappa"])}


def _predict_D(windnet, resnet, S):
    """Predicted (centered) sector-time deltas + the wind field at segments."""
    M, T = S["pos"].shape[0], S["tfrac"].shape[0]
    xs = S["pos"][:, 0:1].expand(M, T)
    ys = S["pos"][:, 1:2].expand(M, T)
    ts = S["tfrac"][None, :].expand(M, T)
    wx, wy = windnet(xs, ys, ts)
    along = wx * S["tang"][:, 0:1] + wy * S["tang"][:, 1:2]
    cross = wx * S["normal"][:, 0:1] + wy * S["normal"][:, 1:2]
    sf = S["speedfac"][:, None].expand(M, T)
    dt_phys = -S["kappa"] * sf * along               # FIXED physics branch
    pred = dt_phys + resnet(along, cross, sf)        # + trained residual
    pred = pred - pred.mean(dim=0, keepdim=True)     # per-window common-mode removal
    return pred, wx, wy


def _divergence_loss(windnet, n_coll=256, device="cpu"):
    """Mean squared divergence of the wind field at random collocation points."""
    x = (torch.rand(n_coll, device=device) * 2 - 1).requires_grad_(True)
    y = (torch.rand(n_coll, device=device) * 1.4 - 0.7).requires_grad_(True)
    t = torch.rand(n_coll, device=device)
    wx, wy = windnet(x, y, t)
    dwx_dx = torch.autograd.grad(wx.sum(), x, create_graph=True)[0]
    dwy_dy = torch.autograd.grad(wy.sum(), y, create_graph=True)[0]
    return ((dwx_dx + dwy_dy) ** 2).mean()


def train_pinn(sim: dict, lam: float = 1.0, epochs: int = 4000, lr: float = 3e-3,
               p_drop: float = 0.1, seed: int = 0, segment_mask=None, device="cpu"):
    """Fit the two-branch PINN. ``lam`` weights the divergence-free physics loss;
    ``p_drop`` is the dropout rate (also the MC-Dropout posterior width).

    ``segment_mask`` (optional bool array over segments) trains on a subset of
    sensors — held-out segments get no data term, so the field there is filled
    in only by the physics prior + network smoothness. Loss rows are re-centered
    over the observed subset (centering a subset of already-centered data equals
    centering the raw subset, so the common-mode nuisance stays consistent).
    """
    torch.manual_seed(seed)
    S = _tensors(sim, device)
    mask = None if segment_mask is None else torch.as_tensor(segment_mask, device=device)
    windnet = WindFieldNet(p_drop=p_drop).to(device)
    resnet = ResidualNet(p_drop=p_drop).to(device)
    opt = torch.optim.Adam(list(windnet.parameters()) + list(resnet.parameters()), lr=lr)
    history = []
    for ep in range(epochs):
        windnet.train(); resnet.train()
        opt.zero_grad()
        pred, _, _ = _predict_D(windnet, resnet, S)
        if mask is not None:
            p, d = pred[mask], S["D"][mask]
            p = p - p.mean(dim=0, keepdim=True)
            d = d - d.mean(dim=0, keepdim=True)
            data_loss = ((p - d) ** 2).mean()
        else:
            data_loss = ((pred - S["D"]) ** 2).mean()
        phys_loss = _divergence_loss(windnet, device=device) if lam > 0 else torch.tensor(0.0)
        (data_loss + lam * phys_loss).backward()
        opt.step()
        if ep % 500 == 0 or ep == epochs - 1:
            history.append((ep, float(data_loss.detach()), float(phys_loss.detach())))
    return windnet, resnet, history


@torch.no_grad()
def mc_field(windnet, pos, tvals, n_samples: int = 100, device="cpu"):
    """MC-Dropout wind field at positions ``pos`` (M,2) and arbitrary times
    ``tvals`` (F,) in [0, 1] — the coordinate network is continuous in t, so it
    can be rendered between/beyond the trained windows.

    Returns (mean (M,F,2), samples (K,M,F,2)).
    """
    pos_t = torch.tensor(np.asarray(pos), dtype=torch.float32, device=device)
    tv = torch.tensor(np.asarray(tvals), dtype=torch.float32, device=device)
    M, F = pos_t.shape[0], tv.shape[0]
    xs = pos_t[:, 0:1].expand(M, F)
    ys = pos_t[:, 1:2].expand(M, F)
    ts = tv[None, :].expand(M, F)
    windnet.train()                                  # keep dropout active
    samples = []
    for _ in range(n_samples):
        wx, wy = windnet(xs, ys, ts)
        samples.append(torch.stack([wx, wy], dim=-1))
    samples = torch.stack(samples)                   # (K, M, F, 2)
    return samples.mean(0).cpu().numpy(), samples.cpu().numpy()


@torch.no_grad()
def mc_predict(windnet, resnet, sim: dict, n_samples: int = 200, device="cpu"):
    """MC-Dropout posterior over the wind field at segment locations.

    Returns (mean (M,T,2), samples (K,M,T,2)). Dropout stays ON to sample.
    """
    S = _tensors(sim, device)
    windnet.train(); resnet.train()                  # keep dropout active
    samples = []
    for _ in range(n_samples):
        _, wx, wy = _predict_D(windnet, resnet, S)
        samples.append(torch.stack([wx, wy], dim=-1))
    samples = torch.stack(samples)                   # (K, M, T, 2)
    return samples.mean(0).cpu().numpy(), samples.cpu().numpy()
