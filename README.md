# Climate Dashboard

A real-time global temperature monitoring dashboard with ENSO forecasting and climate model evaluation. Built with Plotly Dash, updated daily with ERA5 reanalysis data.

**Live at**: [dashboard.theclimatebrink.com](https://dashboard.theclimatebrink.com)

## Dashboard Tabs

### Global Temperature

Tracks daily global mean temperature anomalies relative to preindustrial (1850-1900) using ERA5 reanalysis data from ECMWF Climate Pulse.

**Summary cards**: Latest data date and status, current daily anomaly, monthly projection with estimated historical rank, and annual prediction with estimated historical rank.

**Plots**:
- **Time series** -- Daily anomaly since 1940 with 365-day rolling mean and 1.5C reference line
- **Daily anomalies** -- Day-of-year traces with recent years highlighted and current month shaded
- **Daily temperatures** -- Absolute temperature version of the above
- **Monthly projection** -- Historical monthly averages for the current month with regression-based projection
- **Annual prediction** -- Historical annual means and current-year prediction from a 6-feature linear regression model (year, prior year anomaly, observed ENSO, forecast ENSO, trailing 30-day anomaly, YTD anomaly). Trained on 1950-present excluding volcanic years (1982-83, 1991-93). Uncertainty interval from a Monte Carlo over the multi-model ENSO forecast ensemble. See [PROJECTION_METHODOLOGY.md](PROJECTION_METHODOLOGY.md) for full details. An open-circle marker shows an experimental second projection built from five C3S seasonal forecast systems (`src/gsat_hybrid.py`), run alongside the regression for comparison.
- **Projection evolution** -- How the annual prediction has changed day by day, with uncertainty band and star markers for ENSO forecast updates
- **Anomaly heatmap** -- Year x day-of-year heatmap of temperature anomalies
- **Temperature heatmap** -- Year x day-of-year heatmap of absolute temperatures
- **Ridgeline plot** -- Temperature anomaly distributions by year with gradient fill

### ENSO Forecast

Multi-model ENSO (El Nino-Southern Oscillation) forecast system combining 13 distinct physical models (~650 ensemble members) from four operational sources (CFSv2, NMME, C3S, CanSIPS), with duplicate physical models de-duplicated across sources and every model weighted equally in multi-model statistics. Supports both the standard Nino3.4 anomaly (ONI) and the Relative ONI (rONI), which subtracts tropical-mean warming for fairer cross-decade comparison. Full details in [ENSO/METHODOLOGY.md](ENSO/METHODOLOGY.md).

**Summary cards**: Current ENSO state (daily Nino3.4 from OISSTv2.1), peak forecast anomaly with model spread, probability of a very strong event, and the atmosphere's monthly coupling state (SOI and central-Pacific trade winds, linked to section 05). A pill sub-nav under the cards jumps to each numbered section.

**Plots** (each in ONI and rONI variants):
- **Mega plume** -- Individual ensemble members as thin lines, per-model means as thick lines, and multi-model mean as dashed line, with observed Nino3.4 and El Nino/La Nina background shading
- **Box distribution** -- Model-weighted box plots per target month with jittered dots colored by source model
- **Historical context** -- Observed Nino3.4 since 1990 with El Nino/La Nina fills and multi-model forecast overlay
- **Strength probabilities** -- Model-weighted probability of each ENSO strength category (La Nina through Very Strong El Nino) by 3-month season
- **Daily year-lines** -- This year's daily index against every year since 1982 (era-relative anomalies), switchable between Nino 1+2 / 3 / 3.4 / 4 and the 20S-20N tropical belt that rONI subtracts
- **Is it coupled?** (section 05, interactive-only, *monthly, not real-time*) -- Southern Oscillation Index with 850 hPa trade-wind anomalies, and PMEL warm water volume against observed Nino3.4. Stacked panels on a shared time axis (no dual axes); each panel is tagged with the last month available. Proposed in [PR #2](https://github.com/hausfath/climate-dashboard/pull/2)

### El Niño Impacts

An interactive map of where the 2026–27 El Niño is most likely to shift rainfall. It covers 26 regions, each checked against the 8 strong El Niños since 1957 (GPCC v2025) and this year's 13 seasonal forecast systems (NMME + Copernicus C3S), refreshed monthly as new initializations post. The full regeneration pipeline (fetch → process → region checks → export) lives in [elnino_map/pipeline/](elnino_map/pipeline/README.md); the page itself is described in [elnino_map/README.md](elnino_map/README.md).

- **Region cards**: click a region, or zoom in until one opens. Each card shows the observed record (bars and checks), the La Niña specificity check, one tile per forecast model and literature text with links.
- **Click anywhere**: a raw model readout for that 1° grid cell.
- **Season timeline**: the 3-month seasons the current initialization covers (Oct–Dec through Mar–May for the October 2026 start), with the multi-model rainfall field and an agreement stipple.
- **Replay a past El Niño**: colour every region by whether it went the expected way in 1957–2023.
- **Guided tour**, plus zoom chips that appear as you zoom in.

The topbar sheds detail step by step to stay on one row (`assets/topbar_fit.js`): first the source subtitle, then spacing, then the "Updated" text, then the short tab names, and finally it wraps to two rows.

The bundle is static (`elnino_map/`). It is served at `/elnino-map/` and embedded in an iframe that loads on the first visit (`assets/impacts_embed.js`).

### Models vs. Observations

Compares CMIP climate model projections against six temperature records (four observational datasets plus the ERA5 and JRA-3Q reanalyses) to assess model performance.

**Summary cards**: model vs. observed warming level (20-year LOWESS endpoint), and observed vs. model warming trends since 1970, over the past 30 years and over the past 15 years (windows end in the latest year with data). The hero gauge shows where the observed since-1970 trend ranks among single model runs, with a 90% bootstrap interval.

**Controls**: Model generation selector (CMIP6/5/3) and smoothing toggle (monthly or 12-month rolling average).

**Plots**:
- **Timeseries** -- Model 5-95th percentile envelope and ensemble mean vs. the six temperature records (1900-2040) with range slider
- **Trend explorer** -- Warming trend (C/decade) from each start year (1970 onward, minimum 15 years) to the present: weighted model median with 17-83% and 5-95% bands across all runs vs. observations
- **Trend distributions** -- Violins of all-run model trends for CMIP3, CMIP5 and CMIP6 side by side over three windows (since 1970, past 30 years, past 15 years), with each model's ensemble-mean trend as a dot and the six observed trends
- **Rolling 15-year rank** -- For every 15-year window ending 1984 onward, the share of CMIP3, CMIP5 and CMIP6 runs warming more slowly than observed

In static mode (the default on phones) the pre-rendered images cover the default controls only; choosing another generation, baseline or smoothing swaps the affected panel to its interactive chart.

## Data Sources

| Source | Provider | Usage |
|--------|----------|-------|
| ERA5 daily global 2m temperature | ECMWF Climate Pulse | Global temperature tab |
| CFS v2 ensemble plume | NOAA CPC | ENSO forecasts (40 rolling ensemble members) |
| NMME multi-model ensemble | NOAA CPC | ENSO forecasts (6 models) |
| C3S seasonal forecasts | Copernicus CDS | ENSO forecasts (9 models) |
| C3S seasonal forecasts, global-mean 2 m temperature (5 systems, hindcasts from 1993) | Copernicus CDS | Experimental annual projection |
| CanSIPS forecasts | ECCC MSC Datamart | ENSO forecasts (2 models, 12-month leads) |
| ONI (Oceanic Nino Index) | NOAA CPC | Observed ENSO state |
| RONI (Relative ONI) | NOAA CPC | Observed ENSO state, warming-adjusted |
| Nino3.4 SST anomaly | NOAA CPC / PSL | Observed ENSO monitoring |
| SOI + 850 hPa trade-wind indices | NOAA CPC | ENSO coupling section (monthly) |
| Warm water volume | NOAA/PMEL | ENSO coupling section (monthly, in arrears) |
| CMIP3/5/6 monthly ensembles, one run per model (KNMI Climate Explorer) | PCMDI/ESGF via KNMI | Models vs. Obs scorecard (monthly time series, warming-level card) |
| CMIP3/5/6 annual global-mean tas, every joined historical + scenario run (24/43/48 models, 57/125/409 runs) | ESGF, with Pangeo copies where the version is identical | Models vs. Obs trend cards, trend explorer and trend distributions |
| HadCRUT5 | Met Office Hadley Centre | Observational record |
| GISTEMP v4 | NASA GISS | Observational record |
| NOAAGlobalTemp | NOAA NCEI | Observational record |
| Berkeley Earth | Berkeley Earth | Observational record |
| Copernicus/ERA5 | C3S | Reanalysis, Models vs. Obs tab |
| JRA-3Q monthly statistics (NSF NCAR GDEX d640002, [doi:10.5065/PH0D-MH18](https://doi.org/10.5065/PH0D-MH18)) | Japan Meteorological Agency | Reanalysis, Models vs. Obs tab (CC BY-NC-SA 4.0) |

**Model trends on the Models vs. Obs tab.** Trend statistics use every available run rather than one run per model: CMIP3 (20C3M + SRES A1B), CMIP5 (historical + RCP4.5) and CMIP6 (historical + SSP2-4.5) runs joined at the scenario start, reduced to annual global-mean near-surface air temperature (`data/cmip/esgf/`, 1850-2030). Trends are OLS slopes on annual means. A run enters a window only if it has every year, and run *r* of model *i* is weighted 1/(n_i x K), where n_i is the model's run count and K the number of models in the window, so each model counts equally and percentiles are weighted. The statistics reproduce the trend summary of the source analysis (an IPCC AR7 WGI Chapter 2 draft figure pipeline) to within 0.00004 degC/decade; the residual is the four-decimal rounding of the vendored files. Observed trends are OLS on annual means of each of the six records; the current year enters as a year-to-date mean once nine months are available, and before that the windows end in the last complete year. The violin and band widths for models combine differences between models with internal variability, whereas the spread across observational records reflects dataset differences only, so the two are not like-for-like. The observed rank among model runs carries a 90% interval from a two-stage bootstrap (models, then runs within each model); it is a rank among single realizations and not a test of model bias. The monthly scorecard chart and the warming-level card still use the one-run-per-model KNMI files, because the all-runs archive was reduced to annual means only.

All temperature anomalies are rebaselined to 1850-1900 preindustrial. On the Global Temperature tab ERA5 uses the C3S offsets. On the Models vs. Obs tab the two reanalyses, which do not reach back to 1850-1900, are each taken relative to their own 1981-2010 monthly climatology and shifted by the mean 1850-1900-referenced level of the four observational records over 1981-2010 (0.66 °C), following the AR7 blend convention; this puts ERA5 0.027 °C lower in the annual mean there than on the C3S basis. The JRA-3Q global mean follows JMA's method (analysis over land, background over ocean; [Kosaka et al. 2024](https://doi.org/10.2151/jmsj.2024-004)) and is computed in `src/jra3q.py`; a month is added once both streams are posted on GDEX.

## Key Features

- **Dark/light mode** toggle with full theme support across all plots and cards
- **Static/interactive rendering** -- each plot has a pre-rendered PNG (fast loading) and an interactive Plotly version, toggled via switch. Defaults to static on mobile.
- **Daily automated updates** via Render cron job and GitHub Actions. Monthly forecast sources are re-fetched only when a new initialization is actually available (detected from the init date inside each source's latest file)
- **Projection tracking** -- daily snapshots of the annual prediction stored in `projection_history_{year}.csv` (append-only), with ENSO forecast change markers. See [PROJECTION_METHODOLOGY.md](PROJECTION_METHODOLOGY.md)
- **Forecast verification** -- past EC46 temperature forecasts and monthly ENSO plumes are replayed against observations in `forecast_skill/` (committed by the daily cron; not shown on the dashboard)

## Methodology

- [ENSO/METHODOLOGY.md](ENSO/METHODOLOGY.md) -- the multi-model ENSO forecast system: sources, baseline harmonization, rONI scaling, model deduplication, equal-weight statistics, update detection, and verification
- [PROJECTION_METHODOLOGY.md](PROJECTION_METHODOLOGY.md) -- the annual temperature projection: regression model, training set, Monte Carlo uncertainty, and daily projection tracking

## Local Development

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python run.py
```

The dashboard will be available at http://127.0.0.1:8050

To update data before starting:

```bash
python run.py update --force
```

## Deployment

Deployed on [Render](https://render.com) with automated daily updates:

1. **Render web service** (starter plan) runs via Gunicorn with `render.yaml` blueprint
2. **Render cron job** runs `python run.py update --force` daily
3. **GitHub Actions** (`.github/workflows/update-data.yml`) runs daily at 16:30 UTC (after the day's ERA5 and OISST source refreshes), commits updated data to git
4. **GitHub Actions** (`.github/workflows/update-ec46.yml`) fetches the ECMWF EC46 forecast daily at 22:00 UTC, after Open-Meteo's ~20:30 UTC rollout of the same-day run (`python run.py update-ec46`), and commits the forecast, its archive and the daily-anomaly images
4. CDS API credentials stored as GitHub secrets (`CDS_URL`, `CDS_KEY`)

## Project Structure

```
climate-dashboard/
├── app.py                          # Production entry point (Gunicorn)
├── run.py                          # CLI: data updates + dev server
├── config.py                       # Data sources, paths, settings
├── requirements.txt                # Python dependencies
├── render.yaml                     # Render deployment blueprint
├── src/
│   ├── dashboard.py                # Dash app: layout, callbacks, global tab plots
│   ├── scraper.py                  # ERA5 daily CSV fetch/cache
│   ├── enso.py                     # ENSO data: ONI, HadISST, IRI fetch
│   ├── enso_plots.py               # ENSO Plotly plots + cards + multi-model integration
│   ├── enso_obs.py                 # Monthly SOI / trade-wind / warm-water-volume fetch + parse
│   ├── annual_prediction_mc.py     # Monte Carlo over ENSO ensemble for prediction CI
│   ├── gsat_hybrid.py              # Experimental annual projection from C3S seasonal forecasts
│   ├── c3s_gsat.py                 # Monthly C3S global-mean 2 m temperature download (CDS)
│   ├── ec46_skill.py               # EC46 forecast-vs-observed skill plot
│   ├── enso_skill.py               # ENSO plume forecast-vs-observed skill plots
│   ├── models_vs_obs.py            # CMIP ensemble loading, obs fetching, plots, cards
│   ├── gridded_map.py              # ERA5 spatial maps (retained for future use)
│   ├── era5_api.py                 # CDS API client for ERA5 gridded downloads
│   └── precompute_monthly_stats.py # Spatial pre-computation pipeline
├── ENSO/
│   ├── METHODOLOGY.md              # Multi-model ENSO forecast methodology
│   ├── main.py                     # CLI: fetch + plot commands
│   └── enso_forecast/
│       ├── config.py               # URLs, model metadata, dedup maps
│       ├── normalize.py            # Forecast normalization + multi-model mean
│       ├── visualize.py            # Matplotlib-based diagnostic plots
│       └── fetchers/               # CFS, NMME, C3S, CanSIPS, IRI, observed fetchers
├── assets/
│   ├── mobile.css                  # Mobile-responsive styles
│   └── images/                     # Pre-rendered static PNGs (dark + light per plot)
├── elnino_map/                     # El Niño Impacts tab: static interactive map + data (see its README)
│   └── pipeline/                   # Regenerates data/ from NMME + C3S forecasts (fetch, process, region checks, export)
├── forecast_skill/                 # Forecast verification (committed, off-dashboard)
│   ├── ec46_skill.png              # EC46 inits vs observed temperature
│   ├── enso_skill_*.png            # Past ENSO plumes vs observed (ONI/rONI x 3 styles)
│   ├── enso_archive/               # Frozen monthly plume snapshots
│   └── archive/                    # Archived EC46 forecast CSVs
└── data/
    ├── cmip/                       # CMIP3/5/6 text files + cached obs CSV (committed)
    │   └── esgf/                   # All-runs annual global-mean tas per generation, 1850-2030 (committed)
    ├── era5/                       # ERA5 NetCDF + precomputed maps (git-ignored)
    ├── projection_history_*.csv    # Daily projection snapshots (committed)
    ├── enso_forecast_updates.csv   # ENSO forecast change dates (committed)
    └── *.csv                       # Runtime data files (git-ignored)
```

## License

MIT
