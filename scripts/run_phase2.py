"""Phase 2 synthetic proof-of-concept: does the two-branch PINN recover a known
divergence-free wind field from noisy distributed timing sensors?

    python scripts/run_phase2.py

SIMULATION ONLY. Real MotoGP timing lacks this signal (Phase-1 finding); this
validates the algorithm, not real-world applicability.
"""

from __future__ import annotations

import numpy as np

from wind_reconstruction import model, visualise
from wind_reconstruction.simulate import SimConfig, simulate


def vector_angular_error(Wtrue, West, min_speed=1.0):
    """Mean angle (deg) between true and recovered wind, weighted to real wind."""
    mask = np.linalg.norm(Wtrue, axis=-1) >= min_speed
    a, b = Wtrue[mask], West[mask]
    cos = (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + 1e-9)
    return float(np.degrees(np.arccos(np.clip(cos, -1, 1))).mean())


def main() -> None:
    sim = simulate(SimConfig(seed=0))
    Wtrue = sim["Wtrue"]
    print(f"[sim] {sim['pos'].shape[0]} segments x {sim['tfrac'].shape[0]} windows | "
          f"averaged sensor noise {sim['noise_averaged_ms']:.1f} ms | "
          f"true wind {np.linalg.norm(Wtrue, axis=-1).mean():.1f} m/s mean")

    # Ablation: divergence-free physics prior ON vs OFF.
    results = {}
    for lam, tag in [(0.0, "no physics (lam=0)"), (1e-3, "div-free PINN (lam=1e-3)")]:
        windnet, resnet, hist = model.train_pinn(sim, lam=lam, epochs=4000,
                                                 p_drop=0.3, seed=0)
        mean_W, samples = model.mc_predict(windnet, resnet, sim, n_samples=200)
        ang = vector_angular_error(Wtrue, mean_W)
        rmse = float(np.sqrt(((mean_W - Wtrue) ** 2).mean()))
        corr = float(np.corrcoef(mean_W.ravel(), Wtrue.ravel())[0, 1])
        results[tag] = (mean_W, samples, ang, rmse, corr)
        print(f"[{tag:24s}] vector angular err {ang:4.1f}° | RMSE {rmse:.2f} m/s | "
              f"corr {corr:.3f} | final data-loss {hist[-1][1]:.2e}")

    # MC-Dropout calibration for the full PINN.
    mean_W, samples, ang, rmse, corr = results["div-free PINN (lam=1e-3)"]
    std = samples.std(axis=0)                                  # (M,T,2)
    within = (np.abs(mean_W - Wtrue) <= 1.96 * std).mean()
    print(f"[uncertainty] MC-Dropout 95% interval covers {within*100:.0f}% of true "
          f"components (target ~95%); mean 1σ = {std.mean():.2f} m/s")

    visualise.plot_field(sim, mean_W, samples, "assets/phase2_field.png")
    print("\n[plot] wrote assets/phase2_field.png")
    print("NOTE: synthetic PoC — proves the inversion works when signal exists.")


if __name__ == "__main__":
    main()
