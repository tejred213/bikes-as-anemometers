"""Ground-truth wind from the Open-Meteo ERA5 archive (free, no API key).

``pymotogp`` exposes no weather data (``session.metadata.weather`` is always
None), so we fetch historical 10 m wind for the circuit's coordinates and
session date to validate the reconstruction against. Responses are cached on
disk to avoid repeat calls.

Meteorological convention note: Open-Meteo ``wind_direction_10m`` is the
direction the wind blows *from*. We convert to (East, North) components of the
direction the wind blows *toward*, matching :mod:`wind_reconstruction.geometry`.
"""

from __future__ import annotations

import json
import urllib.request
from datetime import date as _date
from pathlib import Path

import numpy as np
import pandas as pd

_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
_CACHE_DIR = Path(__file__).resolve().parents[2] / ".cache" / "openmeteo"


def _cache_path(lat: float, lon: float, day: _date) -> Path:
    return _CACHE_DIR / f"{lat:.4f}_{lon:.4f}_{day.isoformat()}.json"


def _fetch_raw(lat: float, lon: float, day: _date) -> dict:
    cache = _cache_path(lat, lon, day)
    if cache.exists():
        return json.loads(cache.read_text())
    url = (
        f"{_ARCHIVE_URL}?latitude={lat:.4f}&longitude={lon:.4f}"
        f"&start_date={day.isoformat()}&end_date={day.isoformat()}"
        "&hourly=wind_speed_10m,wind_direction_10m,temperature_2m"
        "&timezone=UTC&wind_speed_unit=ms"
    )
    with urllib.request.urlopen(url, timeout=30) as resp:
        payload = json.load(resp)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(payload))
    return payload


def met_to_components(speed: np.ndarray, direction_from_deg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert (speed, met direction-from) to (E, N) blows-toward components."""
    d = np.deg2rad(np.asarray(direction_from_deg, dtype=float))
    # toward direction = from + 180  ->  sin(d+pi) = -sin(d), cos(d+pi) = -cos(d)
    wx = -np.asarray(speed, dtype=float) * np.sin(d)
    wy = -np.asarray(speed, dtype=float) * np.cos(d)
    return wx, wy


def fetch_wind(lat: float, lon: float, day: _date) -> pd.DataFrame:
    """Hourly reference wind for one day.

    Returns a DataFrame indexed by UTC timestamp with columns
    ``speed_ms, dir_from_deg, wx, wy, temp_c``.
    """
    raw = _fetch_raw(lat, lon, day)
    h = raw["hourly"]
    time = pd.to_datetime(h["time"], utc=True)
    speed = np.asarray(h["wind_speed_10m"], dtype=float)
    direction = np.asarray(h["wind_direction_10m"], dtype=float)
    wx, wy = met_to_components(speed, direction)
    return pd.DataFrame(
        {"speed_ms": speed, "dir_from_deg": direction, "wx": wx, "wy": wy,
         "temp_c": h["temperature_2m"]},
        index=time,
    )


def wind_at(reference: pd.DataFrame, when: pd.Timestamp) -> pd.Series:
    """Linearly interpolate reference wind (component-wise) to a timestamp."""
    when = pd.Timestamp(when).tz_convert("UTC")
    t = reference.index.view("int64").astype(float)
    ti = float(when.value)
    wx = np.interp(ti, t, reference["wx"].to_numpy())
    wy = np.interp(ti, t, reference["wy"].to_numpy())
    return pd.Series({"wx": wx, "wy": wy,
                      "speed_ms": float(np.hypot(wx, wy))})
