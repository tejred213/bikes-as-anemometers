"""Phase-2 hardening: stress-test the synthetic PINN proof-of-concept.

    python scripts/run_phase2_hardening.py

Experiment A — SNR sweep. Scale the wind->time coupling down and show recovery
degrading from the working regime toward chance (90° = random direction).
Places the MEASURED real-MotoGP bound on the same axis, tying the synthetic
PoC to the Phase-1 null result.

Experiment B — held-out sensors. Train with a contiguous arc of segments
masked out and test whether the divergence-free prior reconstructs the field
at unobserved locations better than network smoothness alone (lam=0).

SIMULATION ONLY (see run_phase2.py).
"""

from __future__ import annotations

import numpy as np

from wind_reconstruction import model
from wind_reconstruction.simulate import SimConfig, simulate

# Real-data anchor for Experiment A, from the Phase-1 Phillip Island 2023
# analysis (7.7 m/s wind): per-sector window-mean wind signal was consistent
# with zero, standard errors 4.6-7.7 ms -> 95% upper bound ~= 1.96 * 7.7.
REAL_SIGNAL_UB_MS = 15.0
SEEDS = (0, 1, 2)
LAM = 1e-3
P_DROP = 0.3
EPOCHS = 4000


def ang_err(Wtrue: np.ndarray, West: np.ndarray, min_speed: float = 1.0) -> float:
    """Mean angle (deg) between true and recovered vectors where wind is real."""
    m = np.linalg.norm(Wtrue, axis=-1) >= min_speed
    a, b = Wtrue[m], West[m]
    cos = (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + 1e-9)
    return float(np.degrees(np.arccos(np.clip(cos, -1, 1))).mean())


def snr_sweep():
    """Experiment A: recovery quality vs signal strength in the sensors."""
    base = SimConfig()
    scales = (1.0, 0.5, 0.25, 0.12, 0.06, 0.03)
    rows = []
    for s in scales:
        errs, corrs, sigs = [], [], []
        for seed in SEEDS:
            sim = simulate(SimConfig(kappa=base.kappa * s,
                                     beta_cross=base.beta_cross * s, seed=seed))
            sigs.append(float(sim["dt_wind_true"].std() * 1000))
            wn, rn, _ = model.train_pinn(sim, lam=LAM, epochs=EPOCHS,
                                         p_drop=P_DROP, seed=seed)
            mean_W, _ = model.mc_predict(wn, rn, sim, n_samples=50)
            errs.append(ang_err(sim["Wtrue"], mean_W))
            corrs.append(float(np.corrcoef(mean_W.ravel(), sim["Wtrue"].ravel())[0, 1]))
        rows.append({"scale": s, "signal_ms": np.mean(sigs),
                     "err_mean": np.mean(errs), "err_sd": np.std(errs),
                     "corr_mean": np.mean(corrs), "corr_sd": np.std(corrs)})
        r = rows[-1]
        print(f"  coupling x{s:<5.2f} signal {r['signal_ms']:6.1f} ms | "
              f"angular err {r['err_mean']:5.1f}±{r['err_sd']:4.1f}° | "
              f"corr {r['corr_mean']:+.2f}±{r['corr_sd']:.2f}")
    noise_ms = simulate(SimConfig()).get("noise_averaged_ms")
    print(f"  (averaged sensor noise = {noise_ms:.1f} ms; chance angular err = 90°; "
          f"real-MotoGP 95% UB ~= {REAL_SIGNAL_UB_MS:.0f} ms)")
    return rows, noise_ms


def holdout():
    """Experiment B: field recovery at held-out sensors, lam=0 vs div-free."""
    cfg = SimConfig()
    held = np.zeros(cfg.n_segments, dtype=bool)
    held[3:6] = True                      # contiguous arc of 3 of 12 segments
    observed = ~held
    results = {}
    for lam, tag in [(0.0, "no physics (lam=0)"), (LAM, f"div-free (lam={LAM:g})")]:
        rin, rout, ein, eout = [], [], [], []
        for seed in SEEDS:
            sim = simulate(SimConfig(seed=seed))
            wn, rn, _ = model.train_pinn(sim, lam=lam, epochs=EPOCHS, p_drop=P_DROP,
                                         seed=seed, segment_mask=observed)
            mean_W, _ = model.mc_predict(wn, rn, sim, n_samples=50)
            W = sim["Wtrue"]
            rin.append(float(np.sqrt(((mean_W - W)[observed] ** 2).mean())))
            rout.append(float(np.sqrt(((mean_W - W)[held] ** 2).mean())))
            ein.append(ang_err(W[observed], mean_W[observed]))
            eout.append(ang_err(W[held], mean_W[held]))
        results[tag] = {"rmse_in": (np.mean(rin), np.std(rin)),
                        "rmse_out": (np.mean(rout), np.std(rout)),
                        "ang_in": (np.mean(ein), np.std(ein)),
                        "ang_out": (np.mean(eout), np.std(eout))}
        r = results[tag]
        print(f"  {tag:22s} RMSE in {r['rmse_in'][0]:.2f}±{r['rmse_in'][1]:.2f} | "
              f"HELD-OUT {r['rmse_out'][0]:.2f}±{r['rmse_out'][1]:.2f} m/s | "
              f"ang in {r['ang_in'][0]:4.1f}° | HELD-OUT {r['ang_out'][0]:4.1f}°")
    # one representative run for the field picture
    sim = simulate(SimConfig(seed=0))
    wn, rn, _ = model.train_pinn(sim, lam=LAM, epochs=EPOCHS, p_drop=P_DROP,
                                 seed=0, segment_mask=observed)
    mean_W, _ = model.mc_predict(wn, rn, sim, n_samples=50)
    return results, held, sim, mean_W


def plot(rows, noise_ms, results, held, sim, mean_W):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(17, 5))

    # A: SNR sweep
    ax = axes[0]
    x = [r["signal_ms"] for r in rows]
    y = [r["err_mean"] for r in rows]
    yerr = [r["err_sd"] for r in rows]
    ax.errorbar(x, y, yerr=yerr, fmt="o-", color="tab:blue", capsize=3)
    ax.axhline(90, color="k", ls=":", lw=1)
    ax.text(x[0], 91.5, "chance (90°)", fontsize=8, ha="right")
    ax.axvline(noise_ms, color="0.5", ls="--", lw=1)
    ax.text(noise_ms * 1.08, 15, "sensor noise\n(averaged)", fontsize=8, color="0.4")
    ax.axvspan(min(min(x), 1) * 0.5, REAL_SIGNAL_UB_MS, color="tab:red", alpha=0.10)
    ax.text(0.62, 25, "real MotoGP\n(95% upper bound,\nPhillip Is. 7.7 m/s)",
            fontsize=8, color="tab:red", ha="left")
    ax.set_xscale("log")
    ax.set_xlabel("true wind signal in averaged sensors, std (ms)")
    ax.set_ylabel("vector angular error (deg)")
    ax.set_title("A — recovery vs signal strength")

    # B: holdout bars
    ax = axes[1]
    tags = list(results)
    width = 0.35
    for i, (key, label, color) in enumerate([
            ("rmse_in", "observed segments", "tab:blue"),
            ("rmse_out", "HELD-OUT segments", "tab:orange")]):
        means = [results[t][key][0] for t in tags]
        sds = [results[t][key][1] for t in tags]
        ax.bar(np.arange(len(tags)) + (i - 0.5) * width, means, width,
               yerr=sds, capsize=4, label=label, color=color)
    ax.set_xticks(range(len(tags)))
    ax.set_xticklabels(tags, fontsize=9)
    ax.set_ylabel("wind RMSE (m/s)")
    ax.set_title("B — interpolation at unobserved sensors")
    ax.legend()

    # B: field picture with held-out arc highlighted (middle window)
    ax = axes[2]
    pos, Wtrue = sim["pos"], sim["Wtrue"]
    w = sim["tfrac"].shape[0] // 2
    AS = 0.06
    qkw = dict(angles="xy", scale_units="xy", scale=1 / AS, width=0.005)
    ax.plot(*np.vstack([pos, pos[:1]]).T, "-", color="0.85", lw=1, zorder=0)
    ax.quiver(pos[:, 0], pos[:, 1], Wtrue[:, w, 0], Wtrue[:, w, 1],
              color="tab:green", label="true", **qkw)
    ax.quiver(pos[:, 0], pos[:, 1], mean_W[:, w, 0], mean_W[:, w, 1],
              color="tab:blue", label="recovered", **qkw)
    ax.scatter(pos[held, 0], pos[held, 1], s=260, facecolors="none",
               edgecolors="tab:red", lw=1.6, label="held-out sensors", zorder=3)
    ax.set_xlim(-1.5, 1.5); ax.set_ylim(-1.2, 1.2); ax.set_aspect("equal")
    ax.set_title(f"B — field at window {w} (div-free PINN)")
    ax.legend(loc="upper right", fontsize=8)

    fig.tight_layout()
    fig.savefig("assets/phase2_hardening.png", dpi=130)
    plt.close(fig)


def main() -> None:
    print("[A] SNR sweep — coupling scaled down toward the real-data regime")
    rows, noise_ms = snr_sweep()
    print("\n[B] held-out sensors (segments 3-5 of 12, contiguous arc)")
    results, held, sim, mean_W = holdout()
    plot(rows, noise_ms, results, held, sim, mean_W)
    print("\n[plot] wrote assets/phase2_hardening.png")
    print("NOTE: synthetic PoC hardening — see module docstring.")


if __name__ == "__main__":
    main()
