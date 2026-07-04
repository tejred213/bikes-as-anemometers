"""Phase 1 end-to-end: reconstruct Sepang race wind and validate vs Open-Meteo.

    python scripts/run_phase1.py --year 2023 --event sepang --session race
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from wind_reconstruction import model, pipeline, visualise, weather
from wind_reconstruction.geometry import angular_error_deg, get_circuit


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, default=2023)
    ap.add_argument("--event", default="sepang")
    ap.add_argument("--session", default="race")
    ap.add_argument("--window-min", type=int, default=15)
    ap.add_argument("--out", default="assets/phase1_validation.png")
    args = ap.parse_args()

    circuit = get_circuit(args.event)

    # 1-4. pipeline: raw laps -> confounder-free sector deltas.
    delta_df, session = pipeline.build_dataset(
        args.year, args.event, args.session, window_min=args.window_min
    )
    print(f"[pipeline] {delta_df['rider_number'].nunique()} riders, "
          f"{len(delta_df)} sector-lap deltas, "
          f"{delta_df['window'].nunique()} time window(s)")

    # 5. Bayesian linear inverse per window.
    estimates = model.reconstruct(delta_df, circuit.sector_headings_deg)
    recon = model.estimates_to_frame(estimates)
    if recon.empty:
        raise SystemExit("No windows had enough data to reconstruct.")

    # 6. Ground truth: Open-Meteo interpolated to each window centre.
    ref_day = pd.Timestamp(session.metadata.date).tz_convert("UTC").date()
    reference = weather.fetch_wind(circuit.latitude, circuit.longitude, ref_day)
    ref_rows = [weather.wind_at(reference, c) for c in recon["center"]]
    ref_df = visualise.reference_bearings(pd.DataFrame(ref_rows))

    # Report: per-window direction + angular error, plus component correlation.
    print("\n[validation] reconstructed vs Open-Meteo (direction is the metric; "
          "magnitude is arbitrary units)")
    ang_errs = []
    for i, r in recon.iterrows():
        ref_b = ref_df["ref_bearing_deg"].iloc[i]
        err = angular_error_deg(r["bearing_deg"], ref_b)
        ang_errs.append(err)
        print(f"  win {int(r['window'])} @ {r['center']:%H:%M}  "
              f"recon {r['bearing_deg']:5.0f}deg  ref {ref_b:5.0f}deg  "
              f"| angular err {err:4.0f}deg  (n_obs={int(r['n_obs'])})")

    rec = np.concatenate([recon["wx"], recon["wy"]])
    ref = np.concatenate([ref_df["wx"], ref_df["wy"]])
    corr = np.corrcoef(rec, ref)[0, 1] if len(recon) > 1 else float("nan")
    print(f"\n  mean angular error : {np.mean(ang_errs):.0f} deg")
    print(f"  component Pearson r : {corr:.2f}  ({len(recon)} window(s))")
    print("  NOTE: light, steady wind (~1-2 m/s) + placeholder headings + no "
          "GPS => low SNR. This validates the harness, not final accuracy.")

    visualise.plot_validation(recon, ref_df, args.out)
    print(f"\n[plot] wrote {args.out}")


if __name__ == "__main__":
    main()
