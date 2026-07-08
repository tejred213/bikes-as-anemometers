# Wind-Field Reconstruction for MotoGP — a Physics-Informed Neural Network PoC

**Idea:** treat all bikes on track as a distributed sensor network. Wind adds a
heading-dependent perturbation to sector times, so in principle the sector-time
residuals of the whole field encode the wind vector over the circuit. This
project builds that inverse — first as a Bayesian linear model, then as a
two-branch PINN — and tests it honestly against real MotoGP data.

> **The honest headline, up front:** real MotoGP timing carries **no
> recoverable wind signal** — we falsified the idea on real data three
> independent ways (§3). The PINN itself **works**: on synthetic data with a
> known injected wind field it recovers the field to ~6° / 0.5 m/s, and a
> signal-strength sweep places real MotoGP quantitatively inside the method's
> failure zone (§5). A rigorous negative result on real data + a validated
> method on synthetic data is the complete story; nothing here claims to
> reconstruct actual race-day wind.

---

## 1. Quickstart

```bash
python3 -m venv .venv
.venv/bin/pip install -e .          # installs pymotogp, torch, sklearn, etc.

.venv/bin/python scripts/run_phase1.py            # real data → null result
.venv/bin/python scripts/run_phase2.py            # synthetic PINN PoC + ablation
.venv/bin/python scripts/run_phase2_hardening.py  # SNR sweep + sensor holdout (~3 min)
.venv/bin/python scripts/run_phase3.py            # real Sepang geometry + animation
```

All runs are deterministic (fixed seeds). External data (Open-Meteo, PulseLive
via `pymotogp`) is cached on first fetch (`.cache/`, `~/.motogp` per library
defaults); the Sepang outline ships inside the package.

| Script | What it shows | Output |
|---|---|---|
| `run_phase1.py` | Real Sepang 2023 race: pipeline + Bayesian inverse vs Open-Meteo | `assets/phase1_validation.png` |
| `run_phase2.py` | Synthetic PoC: two-branch PINN, physics ablation, MC-Dropout | `assets/phase2_field.png` |
| `run_phase2_hardening.py` | Recovery vs signal strength; interpolation at held-out sensors | `assets/phase2_hardening.png` |
| `run_phase3.py` | PoC on 7 real circuit geometries; continuous-time animations | `assets/phase3_multitrack.png`, `assets/phase3_sepang_field.png`, `assets/phase3_<track>_wind.gif` ×7, `assets/phase3_all_tracks_wind.gif` |

## 2. Data reality (`pymotogp 0.1.0`)

The project uses [`pymotogp`](https://pypi.org/project/pymotogp/) (import name
`motogp`) for timing data. What it actually provides differs from a
FastF1-style schema, and this shaped the whole design:

| Field | Status | Consequence |
|---|---|---|
| `sector1_ms … sector4_ms` | ✅ complete; sums to `lap_time_ms` exactly | **4** timing sectors, not 3 — the core observable |
| `lap_time_ms`, `top_speed`, rider identity | ✅ | usable |
| `session.metadata.weather`, `track_temp` | ❌ always `None` | wind ground truth must come from outside → **Open-Meteo ERA5** archive (free, no key) |
| `tyre_compound`, `fuel_load`, `avg_speed` | ❌ 100 % null | compound/fuel/tyre-age confounders not derivable — collapsed into one lap-number progression term (they are collinear anyway) |
| grid position, lap timestamps, GPS | ❌ | finishing order only; wall-clock estimated from session start + cumulative lap time |
| laps table | ⚠️ ~10–17 riders, duplicate `(rider, lap)` rows | dedup by averaging; MAD outlier filter stands in for missing flag data |

## 3. Phase 1 — the negative result on real data

**Pipeline** (`pipeline.py`): dedup → flag filter → per-(rider, sector) MAD
outlier removal → residuals vs a per-rider rolling-median baseline → strip the
shared lap-number progression trend → 15-minute windows.
**Inverse** (`model.py`): pooled Bayesian linear model per window,
`Δt_k = b₁ sin θ_k + b₂ cos θ_k`, wind `= −(b₁, b₂)`, with `BayesianRidge`
posterior covariance. Because the aero constant is unknown, magnitude is
relative — direction is the validated quantity.

Three independent falsifications:

1. **Calm race (Sepang 2023, ~1 m/s):** every window's estimate is
   statistically indistinguishable from *zero wind* (significance 0.0–1.2 σ).
   The one window that matched Open-Meteo to 5° was a 0.0 σ coincidence.
2. **Windy race (Phillip Island 2023, 7.7 m/s):** still 0.0 σ. The per-sector
   signal reaching the inverse is exactly ~0.00 ms (t ≈ 0.00 in all four
   sectors) against a **~95 ms** per-lap noise floor. 95 % upper bound on any
   per-sector wind signal: **≲ 15 ms**.
3. **Supervised pooling (39 sessions, 8 circuits, winds 0.9–7.7 m/s):** with
   *real wind labels*, within-circuit sector-time shape does not track wind
   (permutation p = 0.14–0.95, all four sectors), and neither does top speed
   (p = 0.19; its 7.9 km/h within-circuit spread is slipstream/setup, not
   weather).

**Why it fails structurally, not statistically:** a *steady* wind adds a
constant offset to each sector, which (a) is absorbed into every rider's
baseline and (b) is mathematically indistinguishable from that sector's
intrinsic length. Only *wind variation* is even in principle detectable, and
its effect (~ms) sits far below racing noise (~95 ms). MotoGP bikes are
grip/engine/rider-limited, not drag-limited: they are poor anemometers.

The estimator therefore **abstains honestly**: `WindEstimate.bearing_reported`
returns `None` whenever the estimate is < 2 σ from zero wind.

![Phase 1 validation](assets/phase1_validation.png)

## 4. Phase 2 — the synthetic proof of concept

Since real data cannot validate the method, a forward simulator
(`simulate.py`) generates data where the answer is known:

- **Wind field:** uniform rotating flow + a moving Gaussian vortex, both built
  from stream functions ⇒ **divergence-free by construction** (verified to
  ~1e-9). Mean speed ~4 m/s, varying over 6 windows.
- **Forward physics:** tailwind reduces segment time linearly (κ = 0.03 s per
  m/s, the *fixed* physics branch); crosswind adds a quadratic penalty
  (β = 0.004 s per (m/s)² — the nonlinearity the residual branch must learn).
- **Realistic nuisance:** per-rider skill offsets, a 300 ms whole-lap pace
  swing (tyre/fuel/track evolution), and per-observation noise at the real
  **95 ms** floor; 24 riders × 3 laps per window are averaged (→ 11.2 ms
  effective noise), and the per-window common mode is removed — mirroring the
  real pipeline.

**Model** (`model.py`): the wind is a coordinate network `W(x, y, t)`
(3×64 tanh + dropout). Predicted deltas = fixed drag physics + a 3-layer
residual MLP. Loss = data MSE + λ·⟨(∇·W)²⟩ at random collocation points
(autograd). MC-Dropout (kept active at inference) gives the posterior.
Adam 3e-3, 4000 epochs, λ = 1e-3, p_drop = 0.3.

| Model | Angular error | RMSE | corr |
|---|---|---|---|
| No physics (λ = 0) | 13.1° | 1.15 m/s | 0.919 |
| **Div-free PINN (λ = 1e-3)** | **5.7°** | **0.52 m/s** | **0.983** |

The divergence-free prior **halves** the error — the clean ablation justifying
the "PI" in PINN. MC-Dropout 95 % intervals cover 90 % of true components
(slightly overconfident; p_drop = 0.3 was selected by a calibration sweep over
{0.1, 0.2, 0.3} which improved both accuracy and coverage).

![Phase 2 field](assets/phase2_field.png)

## 5. Hardening — tying the PoC to the real-data null

**A — SNR sweep.** Scaling the wind→time coupling down (3 seeds per point):

| Signal in averaged sensors | Angular error | Verdict |
|---|---|---|
| 126.6 ms (nominal PoC) | 5.8° ± 0.7 | works |
| 63.3 ms | 8.3° ± 0.8 | works |
| 31.6 ms | 35.9° ± 33.9 | unstable transition |
| **15.2 ms ← real-MotoGP 95 % upper bound** | **55.2° ± 22.6** | **failing** |
| 7.6 ms | 53.8° ± 17.5 | failing |
| 3.8 ms | 84.6° ± 11.0 | ≈ chance (90°) |

One curve now contains the whole project: the synthetic PoC sits on the
working end; real MotoGP's *most optimistic* upper bound lands in the failure
zone (and the measured real signal — consistent with zero — sits deeper still).
Rule of thumb: the method needs signal ≳ 3–5× the averaged sensor noise.

**B — held-out sensors.** Training with a contiguous arc of 3/12 sensors
masked, the div-free prior improves field recovery at the unobserved locations
— but modestly: held-out RMSE 1.47 → 1.29 m/s (~12 %), angular 18.4° → 16.9°.
With 3 seeds the error bars overlap: the direction is consistent across all
metrics but this is suggestive, not decisive. Most interpolation is carried by
network smoothness; the prior's clear win remains the full-data ablation above.

![Hardening](assets/phase2_hardening.png)

## 6. Phase 3 — real circuit geometries, continuous-time rendering

**Controlled multi-track experiment:** sensors are placed by equal arc length
on **7 real MotoGP circuit outlines** (f1-circuits geojson, cached with
provenance in `src/wind_reconstruction/data/`), with the *same* injected wind
field, seed and sensor count everywhere — so recovery differences are
attributable purely to geometry. Per track we compute a heading-anisotropy
score √(λ_min/λ_max) of the sensor-heading Gram matrix (1 = isotropic).

| Circuit | Angular err | corr | heading anisotropy |
|---|---|---|---|
| Sepang | 5.8° | 0.986 | 0.79 |
| Red Bull Ring | 5.8° | 0.986 | 0.71 |
| Silverstone | 6.1° | 0.989 | 0.68 |
| Circuit of the Americas | 6.1° | 0.985 | 0.61 |
| Catalunya | 7.2° | 0.979 | 0.68 |
| Portimão | 7.9° | 0.986 | 0.68 |
| Losail | 10.0° | 0.959 | 0.98 |

- **Recovery works on every geometry** (mean 7.0°, range 5.8–10.0°; corr
  ≥ 0.959) — the inverse is not fragile to realistic track shapes.
- **Honest non-finding:** heading anisotropy does *not* predict recovery
  quality in this range — the most isotropic track (Losail, 0.98) is the
  worst, and the straight-dominated Red Bull Ring (0.71) ties for best. All
  real circuits have *sufficient* heading diversity (≥ 0.61); residual
  differences come from other factors (e.g. how the sensors spatially sample
  the vortex), not from ill-conditioning.
- Because `W(x, y, t)` is a coordinate network, a model trained on **6**
  windows renders **continuously in time**: each 40-frame animation below
  shows true vs recovered wind evolving over the race with live 95 % ellipses.

![Multi-track](assets/phase3_multitrack.png)

![Sepang field](assets/phase3_sepang_field.png)

### Animated wind fields — all 7 circuits

**Combined view** (one shared race clock):

![All circuits animated](assets/phase3_all_tracks_wind.gif)

Individually:

| | |
|---|---|
| **Sepang** (5.8°)<br>![Sepang animation](assets/phase3_sepang_wind.gif) | **Red Bull Ring** (5.8°)<br>![Red Bull Ring animation](assets/phase3_redbullring_wind.gif) |
| **Silverstone** (6.1°)<br>![Silverstone animation](assets/phase3_silverstone_wind.gif) | **Circuit of the Americas** (6.1°)<br>![COTA animation](assets/phase3_cota_wind.gif) |
| **Catalunya** (7.2°)<br>![Catalunya animation](assets/phase3_catalunya_wind.gif) | **Portimão** (7.9°)<br>![Portimão animation](assets/phase3_portimao_wind.gif) |
| **Losail** (10.0°)<br>![Losail animation](assets/phase3_losail_wind.gif) | |

## 7. Package layout

```
src/wind_reconstruction/
  pipeline.py    real-data pipeline: laps → clean residuals → windows
  geometry.py    circuit registry, heading→sensitivity matrix, bearing utils
  weather.py     Open-Meteo ERA5 ground truth (cached), met→(E,N) conversion
  model.py       BayesianRidge inverse (+ significance/abstention)
                 + two-branch PINN, div-free loss, MC-Dropout, mc_field
  simulate.py    forward simulator; oval or real-track geometry
  visualise.py   validation plots, field+ellipse figures, GIF animation
  data/          7 circuit outlines: sepang, silverstone, cota, redbullring,
                 catalunya, portimao, losail (provenance inside each json)
scripts/         run_phase1 / run_phase2 / run_phase2_hardening / run_phase3
```

## 8. Limitations & caveats

- **Phase 1 sector headings are hand-set placeholders** (no public GPS): they
  cap direction accuracy of the real-data harness. This does not affect the
  falsifications — those rest on significance vs zero, which is
  geometry-independent — nor the synthetic phases.
- **Wind magnitude on real data is only relative** (unknown aero constant);
  validation is by direction/angular error.
- `pymotogp` session timestamps appear timezone-shifted (Sepang race tagged
  14:00 UTC = 22:00 local); Open-Meteo labels carry corresponding alignment
  noise. The structural findings are label-independent.
- Hardening statistics use 3 seeds; the holdout comparison in particular is
  directionally consistent but not significant.
- The synthetic PoC deliberately uses a wind–time coupling strong enough to be
  detectable. That is its purpose: validate the *algorithm*, quantify the
  signal level it needs, and show — on one axis — why real MotoGP is below it.

## 9. Data sources

- Timing: [`pymotogp`](https://pypi.org/project/pymotogp/) (PulseLive API / cached JSON)
- Wind ground truth: [Open-Meteo ERA5 archive](https://open-meteo.com/) (10 m wind, hourly)
- Circuit outlines (×7): [f1-circuits](https://github.com/bacinger/f1-circuits) geojson
- METAR feasibility check: Iowa State ASOS archive (WMKK)
