# Temperature Projection: Methodology

This document describes how the dashboard's annual global temperature
prediction (the "2026 prediction" on the Global Temperature tab) is
constructed, how its uncertainty is estimated, and how it is updated and
tracked through the year — and, in the final section, how the **monthly
projection** (EC46 ensemble blend) works. The companion ENSO forecast methodology — whose
multi-model forecast feeds this prediction — is documented in
[`ENSO/METHODOLOGY.md`](ENSO/METHODOLOGY.md).

## Overview

Each day, the dashboard predicts the current calendar year's annual global
mean surface temperature anomaly (relative to 1850–1900 preindustrial) using
a linear regression trained on the historical relationship between
within-year observations, ENSO state, and the eventual annual mean. The
prediction is recomputed daily as new ERA5 data arrives and a snapshot is
appended to an immutable history file, so the evolution of the forecast over
the year — and the influence of ENSO forecast revisions on it — can be
audited after the fact.

## Input Data

| Input | Source | Role |
|-------|--------|------|
| Daily global 2 m temperature anomaly | ERA5 via ECMWF Climate Pulse (updated daily, ~2-day latency) | Predictand (annual mean) and within-year predictors |
| Observed ENSO (ONI) | NOAA CPC | Observed ENSO predictor for months already completed |
| Multi-model ENSO forecast | Dashboard's own multi-model system (CFSv2, NMME, C3S, CanSIPS — see ENSO methodology) | Forecast ENSO predictor for the remaining months of the year |

### Preindustrial baseline

ERA5 anomalies are published on a 1991–2020 baseline. They are converted to
the 1850–1900 preindustrial baseline the way Copernicus (C3S) converts its own
published values ([C3S method](https://climate.copernicus.eu/climate-bulletin-about-data-and-analysis)),
which differs by averaging period:

- **Days, annual and year-to-date means** use the C3S day-by-day offset, a
  single annual harmonic in day of year ranging from +0.79 °C in early August
  to +0.97 °C in early February, with an annual mean of +0.88 °C.
  `preindustrial_offset` in `src/models_vs_obs.py` reproduces the
  `offset_1850_1900` column of the Climate Pulse daily file to 0.0001 °C and
  also covers forecast dates. C3S's annual values are day-weighted means with a
  flat +0.88 °C offset; the dashboard's annual means match its annual file to
  0.0003 °C (2023 1.483, 2024 1.599, 2025 1.471 °C).
- **Calendar-month means** (the monthly projection and month card, the monthly
  blend, Models vs Obs ERA5) use C3S's stepped monthly offsets (+0.80 °C in
  Jul–Aug to +0.96 °C in Jan–Feb) plus a fixed per-month climatology term,
  `monthly_preindustrial_offset`. C3S computes monthly anomalies against a
  monthly 1991–2020 climatology, which differs from the month's mean of the
  daily climatology by −0.005 to +0.005 °C depending on the month. With that
  term, every complete month 1940–Oct 2026 matches the Climate Pulse monthly
  file's `anom_1850_1900` to a mean of 0.00003 °C (maximum 0.0012 °C, Jul
  2024, where the two files' absolute temperatures differ).

From 15 to 17 Nov 2026 monthly means used the daily offset, which put them up
to 0.009 °C from the C3S monthly values; before 15 Nov they used the stepped
offsets without the climatology term (up to 0.005 °C off).

## The Regression Model

A six-feature ordinary least squares regression (with standardized
features) predicts the annual mean anomaly:

| Feature | Description |
|---------|-------------|
| `year` | Calendar year (captures the secular warming trend) |
| `prior_year_anomaly` | Previous year's annual mean anomaly |
| `enso_obs` | Mean ONI over months of the year already completed |
| `enso_future` | Mean ONI over the remaining months (observed for training years; the model-weighted multi-model median forecast for the current year) |
| `trailing_anomaly` | Mean daily anomaly over the trailing 30 days |
| `ytd_anomaly` | Mean daily anomaly year-to-date |

Two design points worth noting:

- **Day-of-year consistency.** For every training year, `trailing_anomaly`,
  `ytd_anomaly`, and the observed/future ENSO split are computed *as of the
  same day-of-year as today*. The regression therefore learns "given what was
  knowable on day N of the year, what did the annual mean turn out to be?" —
  the model is effectively re-trained for each calendar day, and early-year
  predictions lean on ENSO and the prior year while late-year predictions are
  increasingly pinned by `ytd_anomaly`.
- **ENSO is split into observed and future components** so that the
  forecast part (with its larger uncertainty) can be perturbed independently
  in the Monte Carlo uncertainty analysis below.

### Training set

- Years **1950 to last complete year**, requiring all six features.
- **Volcanic years excluded**: 1982–83 (El Chichón) and 1991–93 (Pinatubo),
  whose stratospheric-aerosol cooling is not representable by these features.
- The current (incomplete) year is never used in training.

## Uncertainty

Two layers:

1. **Regression residual spread.** The standard deviation of in-sample
   residuals gives the baseline 1σ uncertainty, with a floor of 0.02 °C that
   shrinks in the last seven weeks of the year to 0.15 °C × the share of the
   year still unobserved (the most the remaining days can plausibly move the
   annual mean). This
   shrinks naturally through the year as the YTD features pin down the
   annual mean (≈0.09 °C in January, ≈0.04 °C by mid-year).

2. **Monte Carlo over the ENSO ensemble** (`src/annual_prediction_mc.py`).
   The central prediction uses the multi-model median ENSO trajectory, which
   collapses forecast spread. To restore it, 10,000 draws sample individual
   ENSO ensemble members (equal weight per model, so a 155-member ensemble
   doesn't drown out a 10-member one; only members covering every remaining
   month of the year are eligible), recompute `enso_future` for each draw,
   propagate it through the regression, and add Gaussian residual noise.
   The reported interval is the 2.5–97.5 percentile of the draws. If the
   ENSO ensemble is unavailable, the interval falls back to analytic ±2σ.

### December: the year is completed from the monthly projection

Once the latest ERA5 day is in December, the annual prediction no longer
comes from the regression. It is the day-weighted mean of the observed days
plus the remaining days implied by the December monthly projection (EC46
blend, below), each on the C3S daily preindustrial offset
(`final_month_annual` in `src/dashboard.py`). Its 1σ is the December
projection's 5–95 % range scaled by 31/365 and divided by 3.29, and the rank
probabilities are 10,000 normal draws around it. The regression has no
information about the forecast for the rest of the month, so the annual card
and rank table would otherwise disagree with the monthly panel. If no monthly
projection is available, or the daily record has gaps, the regression is used
with residual-only draws.

## Daily Update and Projection Tracking

The daily pipeline (`run.py update`, executed by the Render cron and GitHub
Actions at 6 AM UTC):

1. Fetches the latest ERA5 daily series and ENSO forecasts (monthly sources
   are re-fetched only when a new initialization is actually available,
   keyed off the `init_date` inside each source's latest file).
2. Recomputes the prediction for any calendar days missing from
   `data/projection_history_{year}.csv` and appends them. **Past rows are
   never modified** — the file is an append-only audit trail of what the
   model said on each day, with columns: `date`, `prediction`,
   `uncertainty` (1σ), `ytd_anomaly`, `trailing_30d_anomaly`,
   `days_elapsed`.
3. Snapshots the multi-model ENSO forecast. If any forecast month moved by
   ≥0.1 °C versus the previous snapshot, the date is recorded in
   `data/enso_forecast_updates.csv`.

The **Projection evolution** plot draws the prediction history with a ±2σ
band and overlays star markers on the dates ENSO forecast revisions landed —
making it visible when a change in the annual prediction was driven by new
ENSO information rather than by incoming temperature data.

Both CSVs are committed to git by the daily cron, so the full
projection-evolution record is reconstructable from repository history.

## Monthly Projection (EC46 ensemble blend)

Since August 2026 the monthly projection ("Projected August: …" panel and
card) is a **blend of month-to-date observations and the ECMWF EC46
extended-range ensemble**, replacing a purely statistical regression (which
remains as an automatic fallback). Method (`src/monthly_blend.py`):

- **Data.** Daily global-mean 2 m temperature from the 50-member EC46
  ensemble (46-day horizon), sampled via the Open-Meteo seasonal API on a
  10°×15° cos-lat-weighted grid, archived per init under
  `forecast_skill/archive_members/`. Fetch-quality gates (≥40 members,
  ≥90 % gridpoint success with every latitude band present) refuse partial
  fetches rather than publish a biased mean.
- **Estimator.** The freshest init that starts no later than the day after
  the ERA5 obs edge is chosen, so observed and forecast days tile the month
  with one coherent member set (coherence over freshness; at most ~3 days
  stale, ≤6 by hard guard). Per member, the projected monthly mean is the
  mean of observed daily anomalies plus that member's remaining-day
  anomalies. Forecast anomalies are computed against an ERA5 1991–2020
  climatology sampled **on the identical coarse grid**
  (`data/ec46_coarse_clim_doy.csv`), so the grid-sampling operator cancels,
  plus an anomaly-space **lead-dependent bias correction** estimated from
  the archive: the pooled (ERA5 − forecast) difference by lead day is fitted
  with a saturating exponential c(L) = a + b·(1 − e^(−L/τ)), with the lead
  counted from the model run's own init date. The run's lead-0 day sits
  about 0.2 °C warm of ERA5 (the analysis-step 2 m temperature versus the
  model's own first day), lead 1 about 0.06 °C and lead 2 about 0.01 °C;
  beyond that the pooled error is close to zero. (Until 2026-10-24 the
  fetch date stood in for the run date. Every fetch before October 2026
  had in fact retrieved the previous day's run, so the archive's "day 0"
  was lead 1 and the fitted lead-0 offset was only ~0.05 °C; from 1 Oct
  the later cron sometimes caught the same-day run, whose true lead-0 day
  was then under-corrected by ~0.15 °C. The archive was relabelled by run
  date and the fetch moved to its own 22:00 UTC cron. Until 2026-09-02 a
  constant lead-0 correction was applied at every lead, which made
  forecasts beyond ~5 days about 0.05 °C too cold.) The published central
  value is the member median.
- **Uncertainty.** Ensemble spread alone cannot represent common-mode model
  error (all members drift together), so the published 5–95 % and 25–75 %
  ranges come from a total variance with four parts: member month-mean
  spread; a **shared-per-month model-error term** estimated from verified
  months in the archive and shrunk toward the legacy regression's residual σ
  (an 85-year prior; ν₀ = 4 pseudo-months) while the archive is short; the
  bias-correction standard error at the leads actually used (scaled by the
  forecast fraction of the month); and ERA5T revision uncertainty (scaled by
  the observed fraction). Half-widths use a Student-t multiplier with df = ν + ν₀ − 1,
  and until **six independent months have verified** the 5–95 % width is
  hard-capped to never be narrower than half the regression's ±2σ.
- **Verification loop.** The daily cron recomputes, for every archived init
  and verified month: blend error, CRPS, PIT, and spread (member inits),
  plus the pooled ensemble-mean error by lead day, corrected and raw
  (`forecast_skill/monthly_blend_verification.csv`,
  `monthly_blend_lead_errors.csv`), and refreshes the calibration inputs
  (`monthly_blend_calibration.csv`). Verification applies the bias curve
  **leave-one-month-out** (an init is corrected with a curve fitted to the
  other months' inits), so the calibration is not flattered by in-sample
  bias removal; the live projection uses the full-archive curve. Interval widths tighten only as this
  archive demonstrates they should.
- **Fallback.** If no usable init exists, members are missing, or the
  sanity gate fails (|corrected lead-1 forecast − obs| > 0.15 °C, or
  > 0.30 °C on lead 0 when lead 1 has not verified yet), the panel reverts
  to persistence of the last seven observed days for the remaining days of
  the month, with the regression's residual band; the figure caption and
  the downloadable CSV record which method produced the displayed number.

Backtesting on June–July 2026 (56 archived inits) showed the blend matching
the regression's central accuracy overall (MAE 0.020 °C both) while
providing day-0 availability and flow-dependent, properly floored
uncertainties. The design was reviewed by independent statistics and
forecast-verification passes in August 2026; the shared-offset error term,
the t-multiplier, the narrowing cap, the coarse-grid climatology fix, and
the fetch gates all originate from that review.

## Experimental: projection from C3S seasonal forecasts

The annual panel also shows an open-circle marker labelled "C3S hybrid (experimental)". It is a second, independent projection that runs alongside the regression so the two can be compared. The 2027 value is computed and saved but not shown on the dashboard; that will be reviewed in early April 2027. It does not feed the summary card, the ranking probabilities or the projection history. Code: `src/gsat_hybrid.py` (projection), `src/c3s_gsat.py` (downloads), `data/gsat_forecast/` (inputs and outputs).

**Inputs.** Monthly forecasts of global-mean 2 m temperature and Niño 3.4 SST from five systems in the [Copernicus Climate Change Service seasonal multi-system](https://climate.copernicus.eu/seasonal-forecasts) (CDS dataset `seasonal-monthly-single-levels`): ECMWF SEAS5 (system 51), Météo-France (9), CMCC (4), ECCC GEM5.2-NEMO (5) and NCEP CFSv2 (2). Each gives six monthly leads from a start on the 1st; new starts are published around the 10th. Hindcast starts from 1993 are held as ensemble means.

**Method.** For each system:

1. *Calibrate the six forecast months.* Remove the hindcast drift for that start month and lead, then regress the observed anomaly on the model anomaly and on the observed anomaly of the month before the start. The fit uses target months up to December of the previous year only, so it is fixed within a calendar year.
2. *Complete the year.* Months after the sixth lead come from a statistical model fitted to ERA5 from 1950: quadratic trend, volcanic response and Niño 3.4 passed through an exponential kernel with an 8-month mean lag. The system's own calibrated Niño 3.4 forecast drives the ENSO term and is extended past the sixth lead by a lag regression on its last value and the value six months earlier. The gap between the last forecast months and this model is carried forward and decays on two timescales.
3. *Average.* The annual value is the day-weighted mean of observed months, forecast months and completion months, matching how the observed annual mean is computed.

The published value is the equal-weight mean over systems (at least three required).

**Interval.** ± twice the root-mean-square error of a walk-forward hindcast at the same issue month, pooled over a three-month window. In that hindcast every projection from 2005 on uses only data and calibration available at the time. The interval covered 94% of 323 hindcast projections; 13 of the 19 misses were for 2023.

**Hindcast skill.** Root-mean-square error of the annual mean, °C, anomalies relative to 1850–1900, against the same statistical model run without the dynamical forecasts:

| Projection issued | Target years | C3S hybrid | Statistical model alone |
|---|---|---|---|
| September–December of the year before | 2007–2025 | 0.065 | 0.082 |
| January–March | 2005–2025 | 0.053 | 0.071 |
| April–June | 2005–2025 | 0.036 | 0.062 |
| July–September | 2005–2025 | 0.025 | 0.033 |
| October–December | 2006–2025 | 0.010 | 0.014 |

Against a monthly-resolution emulation of the regression described above, the hybrid's error was 27–40% lower for January–June issues and about the same from July. That is the reason for trialling it.

**Caveats.**
- About 21 target years is a small sample, and 2023 dominates the pooled errors. Only the April–June gain is statistically clear.
- Hindcasts are re-forecasts made with today's systems, and ERA5, the verifying record, shares a model with ECMWF. Verifying against JRA-3Q weakens the gains by 3–13 percentage points.
- A system that changes version is dropped until its new hindcast is added.
- The choice of five systems was made after seeing results for a wider set. The NMME models diluted skill when averaged in; DWD's hindcast has almost no tropical warming trend; UKMO, JMA and BOM have no continuous record over 2017–2025 on CDS.
- The current start month is taken from the forecast systems until it has been fully observed.

Contains modified Copernicus Climate Change Service information; neither the European Commission nor ECMWF is responsible for any use made of it.

## Limitations

1. **Linearity.** The regression assumes linear feature–response
   relationships; nonlinear ENSO–temperature coupling (e.g. asymmetry
   between El Niño and La Niña impacts) is not captured.
2. **ENSO forecast skill.** The `enso_future` feature inherits the biases of
   the multi-model ENSO forecast (see the ENSO methodology's limitations,
   including the absence of amplitude bias correction). The Monte Carlo
   interval reflects ensemble *spread*, not structural error shared by all
   models.
3. **Volcanic and other forcing shocks.** A major eruption (or other abrupt
   forcing change) during the forecast year would invalidate the prediction;
   such years are excluded from training precisely because the features
   cannot represent them.
4. **Training-period trend assumption.** The `year` feature extrapolates the
   1950–present warming structure; a sustained acceleration or deceleration
   of the underlying trend is only absorbed gradually.
5. **ERA5 revisions.** Climate Pulse daily values for the most recent days
   are preliminary and occasionally revised; snapshots in the projection
   history are *not* recomputed when revisions occur (by design — the file
   records what was knowable at the time).
