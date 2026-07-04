"""Circuit geometry: coordinates and per-sector heading angles.

The wind-reconstruction inverse needs, for each timing sector, the mean
direction of travel (a compass bearing). ``pymotogp`` does not expose GPS
telemetry, so the Sepang sector headings below are hand-set placeholders and
are the single largest source of error in the reconstruction. Replace them
with GPS-derived bearings when telemetry becomes available.

Convention (used consistently across the package)
-------------------------------------------------
* Bearings are compass degrees: 0 = North, 90 = East, clockwise.
* Wind vectors ``(wx, wy)`` are (East, North) components of the direction the
  wind blows *toward* (m/s).
* A sector's travel direction unit vector is ``t = (sin θ, cos θ)`` in (E, N).
* Along-track (tail)wind = ``W · t``; a tailwind *reduces* sector time.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class Circuit:
    """A circuit: identity, anemometer location, and per-sector headings."""

    name: str
    latitude: float
    longitude: float
    # Mean compass bearing (deg) of travel for each timing sector I1..I4.
    sector_headings_deg: tuple[float, ...] = field(default=())

    @property
    def n_sectors(self) -> int:
        return len(self.sector_headings_deg)


# NOTE: placeholder headings, chosen to be well spread around the compass so the
# 2-column sensitivity matrix is well conditioned. NOT GPS-accurate — refine
# when telemetry is available. Sepang has 4 timing sectors (sector1_ms..sector4_ms).
SEPANG = Circuit(
    name="Sepang International Circuit",
    latitude=2.7608,
    longitude=101.7382,
    sector_headings_deg=(100.0, 250.0, 190.0, 340.0),
)

# Phillip Island (coastal, windy) — used to test the method where real wind
# exists. Headings are approximate/well-spread placeholders, NOT GPS-accurate;
# they gate direction precision, not detectability. Refine with telemetry.
PHILLIP_ISLAND = Circuit(
    name="Phillip Island Grand Prix Circuit",
    latitude=-38.3158,
    longitude=145.2350,
    sector_headings_deg=(300.0, 210.0, 100.0, 30.0),
)

CIRCUITS: dict[str, Circuit] = {
    "sepang": SEPANG,
    "phillip": PHILLIP_ISLAND,
    "australia": PHILLIP_ISLAND,
}


def get_circuit(event: str) -> Circuit:
    """Look up a circuit by a loose event key (substring, case-insensitive)."""
    key = event.strip().lower()
    for name, circuit in CIRCUITS.items():
        if name in key or key in name:
            return circuit
    raise KeyError(
        f"No circuit geometry for {event!r}. Known: {sorted(CIRCUITS)}. "
        "Add sector headings to geometry.CIRCUITS."
    )


def sensitivity_matrix(headings_deg: tuple[float, ...]) -> np.ndarray:
    """Map wind ``(wx, wy)`` (E, N) to expected sector-time deltas.

    Row ``k`` is ``[sin θ_k, cos θ_k]``. A tailwind reduces sector time, so the
    physical relation is ``Δt_k ≈ -k_aero * (row_k · [wx, wy])``. The unknown
    positive aero scale ``k_aero`` is absorbed into the regression coefficients,
    so the recovered wind is correct in *direction* and *relative* magnitude
    only (see :mod:`wind_reconstruction.model`).
    """
    theta = np.deg2rad(np.asarray(headings_deg, dtype=float))
    return np.column_stack([np.sin(theta), np.cos(theta)])


def wind_bearing(wx: float, wy: float) -> float:
    """Compass bearing (deg) the wind blows *toward*, from (E, N) components."""
    return float(np.rad2deg(np.arctan2(wx, wy)) % 360.0)


def angular_error_deg(bearing_a: float, bearing_b: float) -> float:
    """Smallest absolute difference between two compass bearings, in [0, 180]."""
    diff = abs(bearing_a - bearing_b) % 360.0
    return diff if diff <= 180.0 else 360.0 - diff
