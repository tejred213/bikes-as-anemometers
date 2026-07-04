"""Phase 1 validation plot: reconstructed wind vs Open-Meteo reference.

The full vector-field-over-circuit view with uncertainty ellipses is Phase 3.
Here we show the direction comparison over the race, since magnitude is only
recovered up to an unknown aero scale.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .geometry import wind_bearing


def plot_validation(recon: pd.DataFrame, reference: pd.DataFrame, out_path: str) -> None:
    """Save a 2-panel figure: wind-direction over time, and reconstructed vs
    reference unit-vectors (quiver). ``reference`` has wx/wy/speed columns
    interpolated to each window centre.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    t = recon["center"]
    ax1.plot(t, recon["bearing_deg"], "o-", label="reconstructed (blows toward)")
    ax1.plot(t, reference["ref_bearing_deg"], "s--", label="Open-Meteo reference")
    ax1.set_ylabel("wind bearing (deg, blows toward)")
    ax1.set_xlabel("race time (UTC)")
    ax1.set_title("Wind direction over the race")
    ax1.set_ylim(0, 360)
    ax1.legend()
    fig.autofmt_xdate()

    # Unit-vector quiver comparison (direction only).
    def _unit(wx, wy):
        n = np.hypot(wx, wy)
        n = np.where(n == 0, 1, n)
        return wx / n, wy / n
    rx, ry = _unit(recon["wx"].to_numpy(), recon["wy"].to_numpy())
    fx, fy = _unit(reference["wx"].to_numpy(), reference["wy"].to_numpy())
    y = np.arange(len(recon))
    ax2.quiver(np.zeros_like(y), y, rx, ry, color="tab:blue", scale=12,
               width=0.008, label="reconstructed")
    ax2.quiver(np.zeros_like(y), y, fx, fy, color="tab:orange", scale=12,
               width=0.008, label="reference")
    ax2.set_yticks(y)
    ax2.set_yticklabels([f"win {w}" for w in recon["window"]])
    ax2.set_xlim(-1.5, 1.5)
    ax2.set_title("Direction (unit vectors)")
    ax2.legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def reference_bearings(reference: pd.DataFrame) -> pd.DataFrame:
    """Attach a compass bearing column to a reference wind frame."""
    ref = reference.copy()
    ref["ref_bearing_deg"] = [wind_bearing(x, y) for x, y in zip(ref["wx"], ref["wy"])]
    return ref


def plot_field(sim: dict, mean_W: np.ndarray, samples: np.ndarray,
               out_path: str, window: int | None = None,
               outline: np.ndarray | None = None) -> None:
    """Phase-2/3 view: recovered vs true wind field on the circuit + MC-Dropout
    uncertainty ellipses (left), and recovered-vs-true scatter over all
    windows (right). ``samples`` is (K, M, T, 2) from MC-Dropout. ``outline``
    optionally draws a real track polyline instead of connecting the sensors.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Ellipse

    pos, Wtrue = sim["pos"], sim["Wtrue"]
    M, T = pos.shape[0], sim["tfrac"].shape[0]
    w = T // 2 if window is None else window

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 6))
    AS = 0.06  # single consistent scale: data-units per m/s (arrows AND ellipses)
    qkw = dict(angles="xy", scale_units="xy", scale=1 / AS, width=0.005)
    track = outline if outline is not None else np.vstack([pos, pos[:1]])
    ax1.plot(*track.T, "-", color="0.8", lw=1.5, zorder=0)
    ax1.quiver(pos[:, 0], pos[:, 1], Wtrue[:, w, 0], Wtrue[:, w, 1],
               color="tab:green", label="true wind", **qkw)
    ax1.quiver(pos[:, 0], pos[:, 1], mean_W[:, w, 0], mean_W[:, w, 1],
               color="tab:blue", label="PINN recovered", **qkw)
    for m in range(M):
        c = np.cov(samples[:, m, w, :].T)
        vals, vecs = np.linalg.eigh(c)
        ang = np.degrees(np.arctan2(vecs[1, -1], vecs[0, -1]))
        width, height = 2 * 1.96 * np.sqrt(np.maximum(vals, 0)) * AS   # 95% ellipse
        ax1.add_patch(Ellipse(pos[m] + mean_W[m, w] * AS, width, height, angle=ang,
                              fc="tab:blue", alpha=0.15, ec="none"))
    ax1.set_xlim(-1.5, 1.5); ax1.set_ylim(-1.2, 1.2)
    ax1.set_aspect("equal"); ax1.set_title(f"Wind field, window {w}  (95% ellipses)")
    ax1.legend(loc="upper right")

    ax2.scatter(Wtrue[..., 0].ravel(), mean_W[..., 0].ravel(), s=14, alpha=0.6, label="wx")
    ax2.scatter(Wtrue[..., 1].ravel(), mean_W[..., 1].ravel(), s=14, alpha=0.6, label="wy")
    lim = np.abs(Wtrue).max() * 1.1
    ax2.plot([-lim, lim], [-lim, lim], "k--", lw=1)
    ax2.set_xlabel("true (m/s)"); ax2.set_ylabel("recovered (m/s)")
    ax2.set_title("Recovery over all windows"); ax2.legend()
    fig.tight_layout(); fig.savefig(out_path, dpi=130); plt.close(fig)


def animate_field(pos: np.ndarray, outline: np.ndarray, true_fn,
                  mean_W: np.ndarray, samples: np.ndarray, tvals: np.ndarray,
                  out_path: str, title: str, race_minutes: float = 45.0,
                  fps: int = 8) -> None:
    """Animated GIF of the wind field evolving over the race.

    ``true_fn(pos, t) -> (M,2)`` gives the ground-truth field; ``mean_W`` /
    ``samples`` are (M,F,2) / (K,M,F,2) from :func:`model.mc_field` at frame
    times ``tvals``. The PINN is trained on a few windows but rendered
    continuously in t — a property of the coordinate network.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.animation as animation
    import matplotlib.pyplot as plt
    from matplotlib.patches import Ellipse

    M, F = mean_W.shape[0], mean_W.shape[1]
    AS = 0.06
    qkw = dict(angles="xy", scale_units="xy", scale=1 / AS, width=0.005)

    fig, ax = plt.subplots(figsize=(8, 7))
    ax.plot(*outline.T, "-", color="0.8", lw=1.5, zorder=0)
    Wt0 = true_fn(pos, float(tvals[0]))
    q_true = ax.quiver(pos[:, 0], pos[:, 1], Wt0[:, 0], Wt0[:, 1],
                       color="tab:green", label="true wind", **qkw)
    q_rec = ax.quiver(pos[:, 0], pos[:, 1], mean_W[:, 0, 0], mean_W[:, 0, 1],
                      color="tab:blue", label="PINN recovered", **qkw)
    ellipses: list = []
    pad = 0.45
    ax.set_xlim(pos[:, 0].min() - pad, pos[:, 0].max() + pad)
    ax.set_ylim(pos[:, 1].min() - pad, pos[:, 1].max() + pad)
    ax.set_aspect("equal")
    ax.legend(loc="upper right", fontsize=9)
    ax.set_xticks([]); ax.set_yticks([])

    def draw(frame: int):
        t = float(tvals[frame])
        Wt = true_fn(pos, t)
        q_true.set_UVC(Wt[:, 0], Wt[:, 1])
        q_rec.set_UVC(mean_W[:, frame, 0], mean_W[:, frame, 1])
        for e in ellipses:
            e.remove()
        ellipses.clear()
        for m in range(M):
            c = np.cov(samples[:, m, frame, :].T)
            vals, vecs = np.linalg.eigh(c)
            ang = np.degrees(np.arctan2(vecs[1, -1], vecs[0, -1]))
            width, height = 2 * 1.96 * np.sqrt(np.maximum(vals, 0)) * AS
            e = Ellipse(pos[m] + mean_W[m, frame] * AS, width, height, angle=ang,
                        fc="tab:blue", alpha=0.15, ec="none")
            ax.add_patch(e)
            ellipses.append(e)
        ax.set_title(f"{title}\nrace time ≈ {t * race_minutes:4.1f} min "
                     f"(trained on 6 windows, rendered continuously)")
        return [q_true, q_rec, *ellipses]

    anim = animation.FuncAnimation(fig, draw, frames=F, blit=False)
    anim.save(out_path, writer=animation.PillowWriter(fps=fps))
    plt.close(fig)
