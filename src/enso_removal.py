"""ENSO removal for the global temperature series.

Fits monthly preindustrial-adjusted ERA5 anomalies (1950-present) against a
quadratic time trend, a prescribed volcanic response and ONI passed through
an exponential (one-box) lag kernel, then returns the de-meaned ENSO
component per month so it can be subtracted from the daily series without
shifting the long-run mean or trend.

Method (December 2026; full comparison in
temp_files/enso_removal_methods/METHODS.md):
- The ENSO response is ONI convolved with an exponential kernel over lags
  0-36 months with a fixed 8-month mean lag (a one-box response, as in
  Thompson et al. 2009); only its amplitude is fitted. This replaced the
  single 3-month lag of Foster & Rahmstorf (2011). In a pseudo-truth test on
  seven climate-model large ensembles this specification closed 90% of the gap
  between no removal and the best possible linear removal, against 83% for
  the single lag, and was ahead in every model. The fitted equilibrium
  response is ~0.19 degC per unit ONI (single lag: ~0.10).
- The mean lag is fixed rather than refitted: refits on data ending 2015 to
  2026 (ERSSTv6 Nino 3.4) all selected 8 months, and fixing it keeps past
  values stable.
- A volcanic regressor (volcanic ERF through a 1-year box) is included in
  the FIT only. Without it the cooling after El Chichon and Pinatubo, which
  both coincided with El Nino, biases the ENSO response low (0.165 instead of
  0.19). Volcanic cooling is NOT removed from the output; the dips in
  1964/1983/1992 remain and captions should say so.
- ONI enters linearly; an asymmetric El Nino / La Nina response added about
  one point in the ensemble test and is not used.
- Months newer than the last observed ONI use the last observed value
  (persistence); they are revised when ONI is published. The effect on the
  newest month is of order 0.01 degC.

``method='single_lag'`` reproduces the previous approach for comparison.
"""
import logging
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from config import DATA_DIR

logger = logging.getLogger(__name__)

ONI_FILE = Path(DATA_DIR) / 'enso_combined.csv'
VOLC_FILE = Path(DATA_DIR) / 'cmip' / 'volcanic_erf_monthly.csv'
FIT_START_YEAR = 1950
MEAN_LAG_MONTHS = 8.0      # e-folding time of the exponential kernel
MAX_LAG_MONTHS = 36
VOLC_TAU_YEARS = 1.0
LAG_MONTHS = 3             # legacy single-lag method only


def _kernel() -> np.ndarray:
    """Exponential lag weights for lags 0..MAX_LAG_MONTHS, summing to 1."""
    k = np.arange(MAX_LAG_MONTHS + 1) + 0.5
    g = np.exp(-k / MEAN_LAG_MONTHS)
    return g / g.sum()


def _month_index(year, month) -> np.ndarray:
    return np.asarray(year, dtype=int) * 12 + (np.asarray(month, dtype=int) - 1)


def _oni_series(last_index: int) -> pd.Series:
    """Observed ONI on a gap-free month index, persisted forward to
    ``last_index`` so the newest temperature months have an index value."""
    oni = pd.read_csv(ONI_FILE)
    oni = oni[~oni['is_forecast']].dropna(subset=['oni'])
    s = pd.Series(oni['oni'].to_numpy(float),
                  index=_month_index(oni['year'], oni['month']))
    s = s[~s.index.duplicated(keep='last')].sort_index()
    full = np.arange(s.index.min(), max(s.index.max(), last_index) + 1)
    return s.reindex(full).interpolate(limit_area='inside').ffill()


def _volcanic_response(index: np.ndarray) -> np.ndarray:
    """Volcanic ERF through a one-box response, aligned to ``index``
    (month index). Held at its last value beyond the end of the file."""
    v = pd.read_csv(VOLC_FILE, comment='#')
    s = pd.Series(v['erf_volc'].to_numpy(float),
                  index=_month_index(v['year'], v['month'])).sort_index()
    a = np.exp(-(1 / 12) / VOLC_TAU_YEARS)
    resp, state = np.empty(len(s)), 0.0
    for i, f in enumerate(s.to_numpy()):
        state = a * state + (1 - a) * f
        resp[i] = state
    r = pd.Series(resp, index=s.index)
    return r.reindex(index).ffill().bfill().to_numpy()


@lru_cache(maxsize=2)
def _fit_enso(anom_key: tuple, method: str = 'kernel') -> tuple:
    """Fit the ENSO response.

    anom_key is a hashable tuple of (year, month, anomaly) rows so the fit
    is cached across callbacks for the lifetime of the loaded data.
    Returns (response in degC per unit ONI, monthly DataFrame with the
    ENSO regressor ``enso_x`` attached). For the kernel method the response
    is the equilibrium (summed-over-lags) value.
    """
    mo = pd.DataFrame(list(anom_key), columns=['year', 'month', 'anom'])
    idx = _month_index(mo['year'], mo['month'])
    oni = _oni_series(int(idx.max()))

    if method == 'single_lag':
        x = oni.reindex(idx - LAG_MONTHS).to_numpy()
    else:
        h = _kernel()
        x = np.zeros(len(idx))
        for k, w in enumerate(h):
            x = x + w * oni.reindex(idx - k).to_numpy()   # NaN if any lag missing
    mo['enso_x'] = x

    t = (mo['year'] + (mo['month'] - 0.5) / 12).to_numpy()
    ok = (mo['year'].to_numpy() >= FIT_START_YEAR) & np.isfinite(x) \
        & np.isfinite(mo['anom'].to_numpy())
    tc = t - t[ok].mean()
    cols = [np.ones(len(t)), tc, tc ** 2]
    if method != 'single_lag':
        cols.append(_volcanic_response(idx))
    X = np.column_stack(cols + [x])
    beta, *_ = np.linalg.lstsq(X[ok], mo['anom'].to_numpy()[ok], rcond=None)
    coef = float(beta[-1])
    logger.info("ENSO removal fit (%s): %.3f °C per unit ONI, %d monthly obs",
                method, coef, int(ok.sum()))
    return coef, mo


def enso_component_by_month(df_adj: pd.DataFrame, method: str = 'kernel') -> tuple:
    """De-meaned monthly ENSO component for a preindustrial-adjusted daily df.

    Returns (component keyed by (year, month), response coefficient). Months
    without a full ONI history get component 0.
    """
    d = df_adj[['date', 'anomaly']].copy()
    d['year'] = d['date'].dt.year
    d['month'] = d['date'].dt.month
    mo = (d.groupby(['year', 'month'], as_index=False)['anomaly'].mean()
          .rename(columns={'anomaly': 'anom'}))
    key = tuple(mo.itertuples(index=False, name=None))
    coef, merged = _fit_enso(key, method)

    comp = coef * merged['enso_x']
    comp = comp - comp[merged['year'] >= FIT_START_YEAR].mean()
    merged = merged.assign(component=comp.fillna(0.0))
    lookup = merged.set_index(['year', 'month'])['component']
    return lookup, coef


def remove_enso(df_adj: pd.DataFrame, method: str = 'kernel') -> pd.DataFrame:
    """Return a copy of the daily preindustrial-adjusted df with the ENSO
    component subtracted from ``anomaly``."""
    lookup, _ = enso_component_by_month(df_adj, method)
    out = df_adj.copy()
    idx = pd.MultiIndex.from_arrays([out['date'].dt.year, out['date'].dt.month])
    out['anomaly'] = out['anomaly'].values - lookup.reindex(idx).fillna(0.0).values
    return out
