"""Phase 1 data pipeline: raw laps -> confounder-free sector residuals.

Steps
-----
1. ``load_session``        thin wrapper over ``motogp.load``.
2. ``tidy_laps``           dedup, flag-filter, MAD outlier removal; long format
                           with an estimated wall-clock timestamp per lap.
3. ``sector_residuals``    Δt = observed - per-rider rolling-median baseline.
4. ``strip_confounders``   remove the lap-number progression trend (fuel burn +
                           tyre wear + track evolution, which are collinear and
                           unseparable in this data) leaving wind + noise.
5. ``add_time_windows``    bucket laps into fixed wall-clock windows.

Data reality (pymotogp 0.1.0): ``tyre_compound``, ``fuel_load`` and
``avg_speed`` are always null, so those confounders are folded into the
lap-number term. Rider/field position is a per-rider constant and is removed by
the per-rider baseline, so it is not a separate regressor.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

SECTOR_COLS = ["sector1_ms", "sector2_ms", "sector3_ms", "sector4_ms"]


def load_session(year: int, event: str, session: str = "race", prefer: str = "cache"):
    """Load a MotoGP session via pymotogp (import name: ``motogp``)."""
    import motogp

    return motogp.load(year, event, session, prefer=prefer)


def tidy_laps(session, mad_k: float = 5.0) -> pd.DataFrame:
    """Return one clean row per (rider, lap, sector) with a UTC timestamp.

    * Averages duplicate (rider, lap) rows (the PDF parse yields ~2 per lap).
    * Drops pit / cancelled / invalid laps (defensive; often a no-op).
    * Removes per-rider, per-sector outliers beyond ``mad_k`` MADs — the
      proxy for yellow-flag / traffic-compromised laps, since no flag exists.
    * Estimates each lap's wall-clock time from the session start + the rider's
      cumulative lap time (mid-lap).
    """
    df = session.laps.to_dataframe()
    df = df[df["is_valid"] & ~df["is_cancelled"] & ~df["is_pit"]].copy()

    # Average duplicate (rider, lap) rows across all numeric columns we need.
    keep = ["rider_number", "rider_name", "lap_number", "lap_time_ms", *SECTOR_COLS]
    df = df[keep].groupby(["rider_number", "lap_number"], as_index=False).agg(
        {"rider_name": "first", "lap_time_ms": "mean",
         **{c: "mean" for c in SECTOR_COLS}}
    )

    # Wide -> long over sectors.
    long = df.melt(
        id_vars=["rider_number", "rider_name", "lap_number", "lap_time_ms"],
        value_vars=SECTOR_COLS, var_name="sector", value_name="time_ms",
    )
    long["sector"] = long["sector"].str.extract(r"(\d)").astype(int)

    # Robust per-(rider, sector) outlier filter (MAD), index-aligned via transform.
    grp = long.groupby(["rider_number", "sector"])["time_ms"]
    med = grp.transform("median")
    mad = (long["time_ms"] - med).abs().groupby(
        [long["rider_number"], long["sector"]]
    ).transform("median")
    dev = (long["time_ms"] - med).abs()
    keep_mask = (mad == 0) | (dev <= mad_k * 1.4826 * mad)
    long = long[keep_mask].copy()

    # Estimated wall-clock: session start + rider cumulative lap time (mid-lap).
    start = pd.Timestamp(session.metadata.date).tz_convert("UTC")
    lap_time_s = df.set_index(["rider_number", "lap_number"])["lap_time_ms"] / 1000.0
    cum = lap_time_s.groupby(level=0).cumsum()
    mid = cum - lap_time_s / 2.0
    long = long.merge(
        mid.rename("t_mid_s").reset_index(), on=["rider_number", "lap_number"], how="left"
    )
    long["timestamp"] = start + pd.to_timedelta(long["t_mid_s"], unit="s")
    return long.drop(columns="t_mid_s").reset_index(drop=True)


def sector_residuals(long: pd.DataFrame, min_laps: int = 4) -> pd.DataFrame:
    """Δt = time - per-(rider, sector) rolling-median baseline (centered w=5)."""
    long = long.sort_values(["rider_number", "sector", "lap_number"]).copy()
    counts = long.groupby(["rider_number", "sector"])["time_ms"].transform("size")
    long = long[counts >= min_laps].copy()
    long["baseline_ms"] = long.groupby(["rider_number", "sector"])["time_ms"].transform(
        lambda s: s.rolling(5, center=True, min_periods=3).median()
    )
    long["residual_ms"] = long["time_ms"] - long["baseline_ms"]
    return long.dropna(subset=["residual_ms"]).reset_index(drop=True)


def strip_confounders(resid: pd.DataFrame) -> pd.DataFrame:
    """Remove the shared lap-number trend (fuel/tyre/evolution) per sector.

    Fits ``residual ~ lap_number + lap_number^2`` per sector (a global trend
    across the field) and subtracts the fit. What remains, ``delta_ms``, is the
    wind-bearing signal plus noise.
    """
    from sklearn.linear_model import LinearRegression

    out = resid.copy()
    out["delta_ms"] = np.nan
    for sector, g in out.groupby("sector"):
        x = g["lap_number"].to_numpy(float)
        X = np.column_stack([x, x ** 2])
        y = g["residual_ms"].to_numpy(float)
        fit = LinearRegression().fit(X, y)
        out.loc[g.index, "delta_ms"] = y - fit.predict(X)
    return out


def add_time_windows(df: pd.DataFrame, window_min: int = 15) -> pd.DataFrame:
    """Bucket rows into fixed wall-clock windows from the first timestamp."""
    df = df.copy()
    t0 = df["timestamp"].min()
    idx = ((df["timestamp"] - t0) / pd.Timedelta(minutes=window_min)).astype(int)
    df["window"] = idx
    df["window_center"] = t0 + (idx + 0.5) * pd.Timedelta(minutes=window_min)
    return df


def build_dataset(year: int, event: str, session: str = "race",
                  prefer: str = "cache", window_min: int = 15):
    """Full Phase 1 pipeline. Returns (delta_df, session)."""
    s = load_session(year, event, session, prefer=prefer)
    long = tidy_laps(s)
    resid = sector_residuals(long)
    clean = strip_confounders(resid)
    clean = add_time_windows(clean, window_min=window_min)
    return clean, s
