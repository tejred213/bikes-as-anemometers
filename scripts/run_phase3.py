"""Phase 3: the synthetic PoC on REAL circuit geometries — 7 MotoGP tracks.

    python scripts/run_phase3.py

Controlled comparison: the SAME injected wind field, seed and sensor count on
every circuit, so recovery differences are attributable purely to geometry
(sensor heading diversity). Per track we report a design-anisotropy score
sqrt(lam_min/lam_max) of the heading Gram matrix (1.0 = isotropic headings —
best-conditioned inverse). Also renders the continuous-time Sepang animation.

SIMULATION ONLY (see run_phase2.py): the injected wind field is known; real
MotoGP timing carries no recoverable wind signal (Phase-1 finding).
"""

from __future__ import annotations

import numpy as np

from wind_reconstruction import model, visualise
from wind_reconstruction.simulate import (SimConfig, circuit_from_polyline,
                                          load_outline, simulate, wind_field)

TRACKS = ["sepang", "silverstone", "cota", "redbullring",
          "catalunya", "portimao", "losail"]
N_SENSORS = 12


def ang_err(Wtrue, West, min_speed=1.0):
    m = np.linalg.norm(Wtrue, axis=-1) >= min_speed
    a, b = Wtrue[m], West[m]
    cos = (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + 1e-9)
    return float(np.degrees(np.arccos(np.clip(cos, -1, 1))).mean())


def heading_anisotropy(tang: np.ndarray) -> float:
    """sqrt(lam_min/lam_max) of the sensor-heading Gram matrix, in (0, 1].

    1.0 means headings cover directions isotropically (well-conditioned
    inverse); near 0 means sensors are nearly parallel (ill-posed).
    """
    lam = np.linalg.eigvalsh(tang.T @ tang)
    return float(np.sqrt(lam[0] / lam[-1]))


def run_track(key: str) -> dict:
    outline, name = load_outline(key)
    geometry = circuit_from_polyline(outline, n_segments=N_SENSORS)
    sim = simulate(SimConfig(seed=0), geometry=geometry)
    windnet, resnet, _ = model.train_pinn(sim, lam=1e-3, epochs=4000,
                                          p_drop=0.3, seed=0)
    mean_W, samples = model.mc_predict(windnet, resnet, sim, n_samples=200)
    Wtrue = sim["Wtrue"]
    return {"key": key, "name": name, "outline": outline, "sim": sim,
            "mean_W": mean_W, "samples": samples,
            "aniso": heading_anisotropy(geometry[1]),
            "err": ang_err(Wtrue, mean_W),
            "rmse": float(np.sqrt(((mean_W - Wtrue) ** 2).mean())),
            "corr": float(np.corrcoef(mean_W.ravel(), Wtrue.ravel())[0, 1]),
            "windnet": windnet, "geometry": geometry}


def plot_multitrack(results: list[dict], out_path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 4, figsize=(19, 9.5))
    AS = 0.06
    qkw = dict(angles="xy", scale_units="xy", scale=1 / AS, width=0.006)
    for ax, r in zip(axes.flat, results):
        sim, mean_W = r["sim"], r["mean_W"]
        pos, Wtrue = sim["pos"], sim["Wtrue"]
        w = sim["tfrac"].shape[0] // 2
        ax.plot(*r["outline"].T, "-", color="0.8", lw=1.4, zorder=0)
        ax.quiver(pos[:, 0], pos[:, 1], Wtrue[:, w, 0], Wtrue[:, w, 1],
                  color="tab:green", **qkw)
        ax.quiver(pos[:, 0], pos[:, 1], mean_W[:, w, 0], mean_W[:, w, 1],
                  color="tab:blue", **qkw)
        ax.set_xlim(-1.45, 1.45); ax.set_ylim(-1.45, 1.45)
        ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"{r['name']}\nerr {r['err']:.1f}° | corr {r['corr']:.3f} | "
                     f"aniso {r['aniso']:.2f}", fontsize=9)

    # summary panel: angular error per track (bars) + anisotropy (dots)
    ax = axes.flat[len(results)]
    keys = [r["key"] for r in results]
    errs = [r["err"] for r in results]
    ax.bar(keys, errs, color="tab:blue", alpha=0.75, label="angular err (deg)")
    ax2 = ax.twinx()
    ax2.plot(keys, [r["aniso"] for r in results], "o--", color="tab:red",
             label="heading anisotropy")
    ax2.set_ylim(0, 1.05); ax2.set_ylabel("anisotropy (1 = isotropic)", fontsize=8)
    ax.set_ylabel("vector angular error (deg)")
    ax.tick_params(axis="x", rotation=45, labelsize=8)
    ax.set_title("Recovery vs heading diversity", fontsize=10)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8)

    fig.suptitle("Synthetic PoC on 7 real MotoGP circuit geometries — same wind "
                 "field, same seed; green = true, blue = recovered (mid-race window)",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def main() -> None:
    results = []
    print(f"[multi-track] {N_SENSORS} sensors, same wind field + seed everywhere")
    for key in TRACKS:
        r = run_track(key)
        results.append(r)
        print(f"  {r['name']:38s} err {r['err']:5.1f}° | RMSE {r['rmse']:.2f} m/s "
              f"| corr {r['corr']:.3f} | heading-aniso {r['aniso']:.2f}")
    errs = [r["err"] for r in results]
    print(f"  => err across tracks: mean {np.mean(errs):.1f}°, "
          f"range {min(errs):.1f}–{max(errs):.1f}°")

    plot_multitrack(results, "assets/phase3_multitrack.png")
    print("[plot] wrote assets/phase3_multitrack.png")

    # Static field figure for Sepang (the anchor circuit).
    sep = next(r for r in results if r["key"] == "sepang")
    visualise.plot_field(sep["sim"], sep["mean_W"], sep["samples"],
                         "assets/phase3_sepang_field.png", outline=sep["outline"])
    print("[plot] wrote assets/phase3_sepang_field.png")

    # Continuous-time animations for EVERY track (trained on 6 windows,
    # rendered at 40 frames via the coordinate network).
    tvals = np.linspace(0, 1, 40)
    anim_data = []
    for r in results:
        pos = r["geometry"][0]
        mean_F, samples_F = model.mc_field(r["windnet"], pos, tvals, n_samples=100)
        anim_data.append({"name": r["name"], "err": r["err"], "outline": r["outline"],
                          "pos": pos, "mean_F": mean_F, "samples_F": samples_F})
        gif = f"assets/phase3_{r['key']}_wind.gif"
        visualise.animate_field(
            pos, r["outline"], wind_field, mean_F, samples_F, tvals,
            out_path=gif,
            title=f"Synthetic wind field over {r['name']} — true vs PINN-recovered",
            race_minutes=40.0,
        )
        print(f"[anim] wrote {gif}")

    # All 7 circuits in one shared-timeline GIF.
    visualise.animate_multitrack(anim_data, wind_field, tvals,
                                 out_path="assets/phase3_all_tracks_wind.gif",
                                 race_minutes=40.0)
    print("[anim] wrote assets/phase3_all_tracks_wind.gif")
    print("NOTE: synthetic PoC on real circuit geometry — not real MotoGP wind.")


if __name__ == "__main__":
    main()
