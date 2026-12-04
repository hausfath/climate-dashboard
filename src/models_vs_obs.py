"""
Models vs. Observations module.

Loads CMIP3/5/6 model ensembles and observational temperature records,
computes statistics, and creates Plotly visualizations for the dashboard.
"""

import re
import ssl
import calendar
import logging
from pathlib import Path
from datetime import datetime
from functools import reduce

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.stats import linregress
from statsmodels.nonparametric.smoothers_lowess import lowess

logger = logging.getLogger(__name__)

# ── Paths ─────────────────────────────────────────────────────────────────────
DATA_DIR = Path(__file__).parent.parent / 'data' / 'cmip'
CMIP_FILES = {
    'cmip3': DATA_DIR / 'cmip3_global.txt',
    'cmip5': DATA_DIR / 'cmip5_global.txt',
    'cmip6': DATA_DIR / 'cmip6_global.txt',
}
OBS_CACHE = DATA_DIR / 'combined_obs_1981_2010.csv'

# ── Observational data source URLs ────────────────────────────────────────────
GISTEMP_URL = 'https://data.giss.nasa.gov/gistemp/tabledata_v4/GLB.Ts+dSST.txt'
def _noaa_url():
    return f'https://www.ncei.noaa.gov/access/monitoring/climate-at-a-glance/global/time-series/globe/land_ocean/tavg/1/0/1850-{datetime.today().year}/data.csv'
HADCRUT5_URL = 'https://www.metoffice.gov.uk/hadobs/hadcrut5/data/HadCRUT.5.2.0.0/analysis/diagnostics/HadCRUT.5.2.0.0.analysis.summary_series.global.monthly.csv'
BERKELEY_URL = 'https://storage.googleapis.com/berkeley-earth-temperature-hr/global/Global_TAVG_monthly.txt'

# ── Rebaseline offsets: shift from 1981-2010 baseline to 1850-1900 ────────────
# Computed from existing combined_obs_1981_2010.csv (mean of 1850-1900 period).
# The reanalyses are absent: they have no 1850-1900 data and are anchored to
# these four instead (REANALYSIS_PI_ANCHOR below).
PREINDUSTRIAL_OFFSETS = {
    'hadcrut5': -0.7126,   # HadCRUT.5.2.0.0 (was -0.7021 for 5.1.0.0)
    'gistemp':  -0.6398,
    'noaa':     -0.5991,
    'berkeley': -0.6903,
}

# The six records shown on the Models vs. Obs tab.
OBS_COLS = ('hadcrut5', 'gistemp', 'noaa', 'berkeley', 'copernicus', 'jra3q')

# Reanalyses on this tab (AR7 blend convention, 2026-12-04). Neither reanalysis
# reaches back to 1850-1900, so each is expressed relative to its own 1981-2010
# monthly climatology and shifted by one scalar: the mean 1850-1900-referenced
# level of the four self-baselining records over 1981-2010. Those four are
# zero-mean over 1981-2010 in the cache, so that level is the mean of their
# offsets (0.6605 degC). This applies to the Models vs. Obs tab only; the
# Global Temperature tab keeps the C3S offsets for ERA5.
REANALYSIS_COLS = ('copernicus', 'jra3q')
REANALYSIS_ANCHOR_YEARS = (1981, 2010)
REANALYSIS_PI_ANCHOR = -float(np.mean(list(PREINDUSTRIAL_OFFSETS.values())))

# C3S day-by-day offset from the 1991-2020 to the 1850-1900 baseline: a single
# annual harmonic in day number n = 1..365, with Feb 29 the mean of Feb 28 and
# Mar 1 (https://climate.copernicus.eu/climate-bulletin-about-data-and-analysis).
# Coefficients fit to the offset_1850_1900 column of the Climate Pulse 2.0
# daily file; they reproduce all 365 published values to 0.0001 degC and are
# identical for every year 1940-2026. The annual mean is C3S's 0.88.
#
# C3S uses this offset for daily values, the stepped per-month table below for
# monthly values and a flat 0.88 for day-weighted annual values; the dashboard
# follows the same split so its numbers match what Copernicus reports.
# preindustrial_offset: days, annual and year-to-date means (its day-weighted
# annual mean is 0.88; complete years match the C3S annual file to 0.0003).
# monthly_preindustrial_offset: anything averaged to calendar months (monthly
# projection and card, Models vs Obs). Monthly means on the two bases differed
# by up to 0.009 before 2026-11-17, when the monthly basis was restored.
DAILY_PI_OFFSET_COEFS = (0.88, 0.06957, 0.05060)

# C3S monthly offsets (Jan..Dec), identical to the offset_1850_1900 column of
# the Climate Pulse 2.0 monthly file.
MONTHLY_PI_OFFSETS = (0.96, 0.96, 0.95, 0.91, 0.87, 0.83,
                      0.80, 0.80, 0.81, 0.85, 0.89, 0.93)

# C3S monthly anomalies are monthly-mean t2m minus a monthly 1991-2020
# climatology, which is not the month's mean of the (smoothed) daily
# climatology the daily anomalies use. The difference is fixed per calendar
# month (Feb also depends on leap years): mean daily clim - monthly clim (degC),
# from the Climate Pulse 2.0 daily and monthly files (2026-11-17). Adding it
# makes a complete month reproduce the published monthly anomaly (to the
# files' 4-decimal rounding) while a month in progress keeps the day-by-day
# seasonal cycle removal. Without it monthly means were off by up to 0.005.
MONTHLY_CLIM_ADJ = (0.00118, -0.00536, -0.00364, -0.00012, 0.00469, -0.00067,
                    -0.00085, -0.00058, 0.00478, 0.00018, -0.00246, 0.00126)
FEB_LEAP_CLIM_ADJ = 0.00385


def preindustrial_offset(dates) -> np.ndarray:
    """1991-2020 -> 1850-1900 offset (degC) for each date (any year)."""
    dates = pd.DatetimeIndex(pd.to_datetime(dates))
    a0, a1, b1 = DAILY_PI_OFFSET_COEFS

    def f(n):
        w = 2 * np.pi * n / 365
        return a0 + a1 * np.cos(w) + b1 * np.sin(w)

    doy = dates.dayofyear.to_numpy().astype(float)
    leap = dates.is_leap_year
    n = np.where(leap & (doy > 59), doy - 1, doy)   # skip Feb 29 in leap years
    out = f(n)
    feb29 = leap & (dates.month == 2) & (dates.day == 29)
    out[feb29] = (f(59) + f(60)) / 2                 # mean of Feb 28 and Mar 1
    return out


def monthly_preindustrial_offset(dates) -> np.ndarray:
    """C3S monthly 1991-2020 -> 1850-1900 offset (degC) for each date's month.

    Includes MONTHLY_CLIM_ADJ, so a complete month's mean of
    (daily anomaly + this) equals the C3S monthly anomaly vs 1850-1900.
    Per-day values on this basis are only meant to be averaged."""
    dates = pd.DatetimeIndex(pd.to_datetime(dates))
    months = dates.month.to_numpy()
    adj = np.asarray(MONTHLY_CLIM_ADJ)[months - 1]
    adj = np.where(dates.is_leap_year & (months == 2), FEB_LEAP_CLIM_ADJ, adj)
    return np.asarray(MONTHLY_PI_OFFSETS)[months - 1] + adj

# Forcing scenarios used to splice the historical period to a future
# extension for each CMIP generation. These come from the source ensemble
# files under data/cmip/ (see header line of each .txt file).
SCENARIO_LABELS = {
    'cmip3': 'SRES A1B',
    'cmip5': 'RCP4.5',
    'cmip6': 'SSP2-4.5',
}


def scenario_for(gen: str) -> str:
    """Return the future-extension scenario label for a CMIP generation
    (lowercase 'cmip3' / 'cmip5' / 'cmip6')."""
    return SCENARIO_LABELS.get(gen.lower(), '')

# ── Theme colors for this tab ─────────────────────────────────────────────────
OBS_COLORS = {
    'light': {
        'hadcrut5':   '#d62728',   # red
        'gistemp':    '#ff7f0e',   # orange
        'noaa':       '#2ca02c',   # green
        'berkeley':   '#9467bd',   # purple
        'copernicus': '#8c564b',   # brown
        'jra3q':      '#17becf',   # cyan
        'era5_daily': '#1f77b4',   # blue (daily ERA5 extension)
    },
    'dark': {
        'hadcrut5':   '#ff6b6b',   # coral
        'gistemp':    '#ff9f43',   # amber
        'noaa':       '#2ed573',   # green
        'berkeley':   '#a29bfe',   # lavender
        'copernicus': '#fd79a8',   # pink
        'jra3q':      '#48dbfb',   # cyan
        'era5_daily': '#74b9ff',   # sky blue
    }
}

MODEL_COLORS = {
    'light': {
        'mean': '#1f77b4',
        'band': 'rgba(31, 119, 180, 0.15)',
        'band_outline': 'rgba(31, 119, 180, 0.0)',
    },
    'dark': {
        'mean': '#4ecdc4',
        'band': 'rgba(78, 205, 196, 0.15)',
        'band_outline': 'rgba(78, 205, 196, 0.0)',
    }
}

HIST_COLORS = {
    'light': 'rgba(214, 39, 40, 0.65)',
    'dark':  'rgba(255, 107, 107, 0.65)',
}

# Consolidated observations: one warm-hued median line + min–max band across
# the six datasets, against the teal model ensemble.
OBS_MEDIAN_COLORS = {'light': '#d64541', 'dark': '#ff6b6b'}
OBS_BAND_COLORS = {'light': 'rgba(214, 69, 65, 0.22)',
                   'dark': 'rgba(255, 107, 107, 0.25)'}


# ── CMIP data loading ─────────────────────────────────────────────────────────

def _decimal_year_to_date(val: str) -> pd.Timestamp:
    """Convert decimal-year string (e.g. '1850.0417') to pd.Timestamp."""
    year = int(val.split('.')[0])
    frac = float('0.' + val.split('.')[1])
    month = min(12, max(1, round(frac * 12) + 1))
    return pd.Timestamp(year, month, 1)


def load_cmip_ensemble(gen: str) -> pd.DataFrame:
    """
    Parse a CMIP text file into a wide DataFrame.

    Returns DataFrame with columns ['date', 'ens_0', 'ens_1', ...].
    The anomalies are in their original baseline (approximately 1961-1990 for
    CMIP; the exact baseline varies by model but is consistent within a file).
    """
    path = CMIP_FILES.get(gen)
    if path is None or not path.exists():
        logger.warning(f"CMIP file not found: {path}")
        return pd.DataFrame()

    members = []
    current = []
    with open(path, 'r') as fh:
        for line in fh:
            if re.match(r"# ensemble member", line):
                if current:
                    members.append(current)
                    current = []
            elif re.match(r"^\s*\d{4}\.\d+\s+-?\d+\.\d+", line):
                parts = line.strip().split()
                current.append(parts)
    if current:
        members.append(current)

    if not members:
        return pd.DataFrame()

    dfs = []
    for i, member in enumerate(members):
        dates = [_decimal_year_to_date(row[0]) for row in member]
        vals  = [float(row[1]) for row in member]
        dfs.append(pd.DataFrame({'date': dates, f'ens_{i}': vals}))

    df = dfs[0]
    for d in dfs[1:]:
        df = df.merge(d, on='date', how='outer')

    df = df.sort_values('date').reset_index(drop=True)
    logger.info(f"Loaded {gen}: {len(df)} months, {len(members)} members")
    return df


def compute_ensemble_stats(df: pd.DataFrame,
                            baseline_start: int = 1850,
                            baseline_end: int = 1900) -> pd.DataFrame:
    """
    Rebaseline ensemble to 1850-1900 mean and compute mean/p05/p95.

    Returns DataFrame with columns: date, mean, p05, p95.
    """
    if df.empty:
        return pd.DataFrame(columns=['date', 'mean', 'p05', 'p95'])

    ens_cols = [c for c in df.columns if c.startswith('ens_')]
    data = df[ens_cols].copy()

    # Rebaseline each member to 1850-1900
    mask = (df['date'].dt.year >= baseline_start) & (df['date'].dt.year <= baseline_end)
    for col in ens_cols:
        base_mean = data.loc[mask, col].mean()
        if not np.isnan(base_mean):
            data[col] = data[col] - base_mean

    result = pd.DataFrame({'date': df['date']})
    result['mean'] = data.mean(axis=1)
    result['p05']  = data.quantile(0.05, axis=1)
    result['p95']  = data.quantile(0.95, axis=1)
    return result


# ── Observational data ────────────────────────────────────────────────────────

def _import_gistemp() -> pd.DataFrame:
    """Import NASA GISTEMP v4."""
    df = pd.read_csv(GISTEMP_URL, sep=r'\s+', skiprows=7)
    df = df[~df['Year'].isin(['Year'])]
    long = pd.melt(df, id_vars=['Year'], var_name='Month', value_name='Anomaly')
    long = long[long['Month'].str.match(r'^(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)$')]
    long['Anomaly'] = pd.to_numeric(long['Anomaly'], errors='coerce') / 100.0
    month_map = {'Jan':1,'Feb':2,'Mar':3,'Apr':4,'May':5,'Jun':6,
                 'Jul':7,'Aug':8,'Sep':9,'Oct':10,'Nov':11,'Dec':12}
    long['month'] = long['Month'].map(month_map)
    long['year'] = pd.to_numeric(long['Year'], errors='coerce')
    long = long.dropna(subset=['year','month','Anomaly']).sort_values(['year','month'])
    return long[['year','month']].assign(gistemp=long['Anomaly'].values).reset_index(drop=True)


def _import_noaa() -> pd.DataFrame:
    """Import NOAA GlobalTemp."""
    df = pd.read_csv(_noaa_url(), skiprows=5, names=['date', 'noaa'])
    df['year']  = df['date'].astype(str).str[:4].astype(int)
    df['month'] = df['date'].astype(str).str[4:6].astype(int)
    df['noaa']  = pd.to_numeric(df['noaa'], errors='coerce')
    return df[['year','month','noaa']].dropna().reset_index(drop=True)


def _import_hadcrut5() -> pd.DataFrame:
    """Import HadCRUT5."""
    df = pd.read_csv(HADCRUT5_URL)
    df = df.rename(columns={'Time': 'date', 'Anomaly (deg C)': 'hadcrut5'})
    df['date']  = pd.to_datetime(df['date'], format='%Y-%m')
    df['year']  = df['date'].dt.year
    df['month'] = df['date'].dt.month
    return df[['year','month','hadcrut5']].reset_index(drop=True)


def _import_berkeley() -> pd.DataFrame:
    """Import Berkeley Earth."""
    df = pd.read_csv(BERKELEY_URL, comment='%', sep=r'\s+', header=None,
                     usecols=[0,1,2], names=['year','month','berkeley'])
    df = df[pd.to_numeric(df['year'], errors='coerce').notna()]
    df['year']    = df['year'].astype(int)
    df['month']   = df['month'].astype(int)
    df['berkeley'] = pd.to_numeric(df['berkeley'], errors='coerce')
    return df[['year','month','berkeley']].dropna().reset_index(drop=True)


def _import_copernicus() -> pd.DataFrame:
    """Derive monthly Copernicus/ERA5 anomalies on the 1850-1900 baseline.

    Takes monthly means of the local daily ERA5 CSV (1991-2020 baseline,
    back to 1940) and adds the C3S monthly offset, so each value matches the
    monthly anomaly Copernicus publishes on 1850-1900. This skips the
    1981-2010 intermediate baseline
    used for the other obs records — ERA5 has no data before 1940 to compute
    its own 1850-1900 mean from.
    """
    from config import DATA_SOURCES
    from src.scraper import ERA5_COLUMNS
    era5_csv = DATA_SOURCES["era5_global"]["local_file"]
    try:
        df = pd.read_csv(era5_csv, comment='#').rename(columns=ERA5_COLUMNS)
        df['date'] = pd.to_datetime(df['date'])
        df['year']  = df['date'].dt.year
        df['month'] = df['date'].dt.month
        df['anomaly'] = (pd.to_numeric(df['anomaly'], errors='coerce')
                         + monthly_preindustrial_offset(df['date']))
        agg = df.groupby(['year', 'month']).agg(
            copernicus=('anomaly', 'mean'),
            days=('date', 'nunique'),
        ).reset_index()
        # Only keep months where every calendar day is present (no partial months).
        expected = agg.apply(
            lambda r: calendar.monthrange(int(r['year']), int(r['month']))[1], axis=1
        )
        complete = agg[agg['days'] >= expected].copy()
        return complete[['year', 'month', 'copernicus']].dropna().reset_index(drop=True)
    except Exception as e:
        logger.warning(f"Copernicus/ERA5 daily import failed: {e}")
        return pd.DataFrame(columns=['year', 'month', 'copernicus'])


def _import_jra3q() -> pd.DataFrame:
    """JRA-3Q monthly anomalies vs its own 1981-2010 monthly climatology
    (JMA-method global mean; see src/jra3q.py). Extends the stored history
    from NSF NCAR GDEX when a new complete month is posted."""
    from src.jra3q import import_jra3q
    try:
        return import_jra3q(update=True)
    except Exception as e:
        logger.warning(f"JRA-3Q import failed: {e}")
        return pd.DataFrame(columns=['year', 'month', 'jra3q'])


def _anchor_reanalysis(df: pd.DataFrame, col: str) -> pd.Series:
    """Reanalysis column -> anomaly vs its own 1981-2010 monthly climatology,
    plus REANALYSIS_PI_ANCHOR (see the note at that constant)."""
    a0, a1 = REANALYSIS_ANCHOR_YEARS
    base = df[df['year'].between(a0, a1)].groupby('month')[col]
    if base.count().reindex(range(1, 13)).fillna(0).min() < (a1 - a0 + 1):
        raise ValueError(f"incomplete {a0}-{a1} climatology for {col}")
    return df[col] - df['month'].map(base.mean()) + REANALYSIS_PI_ANCHOR


def _rebaseline(df: pd.DataFrame, col: str, start: int = 1981, end: int = 2010) -> pd.DataFrame:
    """Subtract mean anomaly over [start, end] from column col."""
    mask = df['year'].between(start, end)
    mean = df.loc[mask, col].mean()
    df = df.copy()
    df[col] = df[col] - mean
    return df


def fetch_obs_data(cache_path: Path = OBS_CACHE, force: bool = False) -> pd.DataFrame:
    """
    Fetch the six temperature records, merge and cache them. The four
    observational records and JRA-3Q are stored relative to 1981-2010; ERA5 is
    stored on the C3S 1850-1900 basis and re-anchored in load_obs_data.
    Falls back to cached file if any fetch fails.
    """
    cache_path = Path(cache_path)

    # Check if cache is fresh (updated this month)
    if not force and cache_path.exists():
        mtime = datetime.fromtimestamp(cache_path.stat().st_mtime)
        today = datetime.today()
        if mtime.year == today.year and mtime.month == today.month:
            logger.info("Obs cache is current, skipping fetch")
            return load_obs_data(cache_path)

    ssl._create_default_https_context = ssl._create_unverified_context
    try:
        logger.info("Fetching observational temperature datasets...")
        dfs = [
            _rebaseline(_import_hadcrut5(), 'hadcrut5'),
            _rebaseline(_import_gistemp(),  'gistemp'),
            _rebaseline(_import_noaa(),     'noaa'),
            _rebaseline(_import_berkeley(), 'berkeley'),
            _import_copernicus(),  # C3S 1850-1900 basis; re-anchored in load_obs_data
            _import_jra3q(),       # vs own 1981-2010 monthly climatology
        ]
        merged = reduce(
            lambda l, r: pd.merge(l, r, on=['year','month'], how='outer'), dfs
        ).sort_values(['year','month']).reset_index(drop=True)
        merged = merged.round(4)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        merged.to_csv(cache_path, index=False)
        logger.info(f"Obs data saved to {cache_path}: {len(merged)} rows")
        return merged
    except Exception as e:
        logger.error(f"Failed to fetch obs data: {e}. Using cache.")
        if cache_path.exists():
            return load_obs_data(cache_path)
        raise


def load_obs_data(csv_path: Path = OBS_CACHE) -> pd.DataFrame:
    """
    Load cached observational CSV and shift each series to the 1850-1900 baseline.

    HadCRUT5/GISTEMP/NOAA/Berkeley are stored on a 1981-2010 baseline and shifted
    via PREINDUSTRIAL_OFFSETS (their own 1850-1900 means). The two reanalyses
    (ERA5 as 'copernicus', JRA-3Q) are put on their own 1981-2010 monthly
    climatology and shifted by REANALYSIS_PI_ANCHOR, the mean 1850-1900-referenced
    level of those four over 1981-2010. ERA5 therefore differs here from the
    C3S-offset values on the Global Temperature tab.

    Returns DataFrame with columns: date, hadcrut5, gistemp, noaa, berkeley,
    copernicus, jra3q
    All values are anomalies relative to the 1850-1900 preindustrial mean.
    """
    df = pd.read_csv(csv_path)
    # Drop any unnamed index column
    df = df.loc[:, ~df.columns.str.startswith('Unnamed')]
    df['year']  = df['year'].astype(int)
    df['month'] = df['month'].astype(int)

    # Guard against a stale cache that contains a partial-month copernicus value:
    # if the daily ERA5 file's last date is before the end of its month, that
    # month's copernicus mean is incomplete and must be dropped.
    if 'copernicus' in df.columns:
        from config import DATA_SOURCES
        era5_csv = DATA_SOURCES["era5_global"]["local_file"]
        try:
            daily = pd.read_csv(era5_csv, comment='#', usecols=['date'])
            last_day = pd.to_datetime(daily['date']).max()
            month_end = (pd.Timestamp(last_day.year, last_day.month, 1)
                         + pd.offsets.MonthEnd(0))
            if last_day < month_end:
                partial = (df['year'] == last_day.year) & (df['month'] == last_day.month)
                df.loc[partial, 'copernicus'] = np.nan
        except Exception as e:
            logger.warning(f"Could not validate copernicus tail against daily ERA5: {e}")

    # Shift each series from 1981-2010 baseline to 1850-1900 baseline
    for col, offset in PREINDUSTRIAL_OFFSETS.items():
        if col in df.columns:
            df[col] = df[col] - offset  # offset is already negative, so subtract adds ~0.7

    for col in REANALYSIS_COLS:
        if col in df.columns:
            df[col] = _anchor_reanalysis(df, col)
    for col in OBS_COLS:          # e.g. a cache written before JRA-3Q was added
        if col not in df.columns:
            df[col] = np.nan

    df['date'] = pd.to_datetime(df[['year','month']].assign(day=1))
    return df


def bridge_with_daily_era5(obs_df: pd.DataFrame,
                            era5_daily: pd.DataFrame) -> pd.Series:
    """
    Aggregate daily ERA5 to monthly means and return as a Series indexed by date,
    using the same preindustrial baseline as obs_df.

    era5_daily must have columns: date (datetime), anomaly (already preindustrial-referenced).
    """
    if era5_daily is None or era5_daily.empty:
        return pd.Series(dtype=float)

    df = era5_daily.copy()
    df['date'] = pd.to_datetime(df['date'])
    df['year']  = df['date'].dt.year
    df['month'] = df['date'].dt.month

    monthly = df.groupby(['year','month'])['anomaly'].mean().reset_index()
    monthly['date'] = pd.to_datetime(monthly[['year','month']].assign(day=1))

    # Only return months not already in the copernicus column of obs_df
    last_obs = obs_df['date'].max() if 'date' in obs_df.columns else pd.Timestamp('1900-01-01')
    return monthly[monthly['date'] > last_obs].set_index('date')['anomaly']


# ── Trend calculations ─────────────────────────────────────────────────────────

def _trend_cdecade(x_dates: pd.Series, y_vals: pd.Series) -> float:
    """Compute linear trend in °C/decade via linregress."""
    x = (x_dates - x_dates.iloc[0]).dt.days.values.astype(float)
    slope, *_ = linregress(x, y_vals.values)
    return slope * 365.25 * 10   # °C/decade


def calculate_member_trends(cmip_df: pd.DataFrame,
                             start: str, end: str) -> np.ndarray:
    """Return array of per-member warming trends (°C/decade)."""
    if cmip_df.empty:
        return np.array([])
    mask = (cmip_df['date'] >= start) & (cmip_df['date'] <= end)
    sub  = cmip_df[mask].dropna(subset=['date'])
    ens_cols = [c for c in sub.columns if c.startswith('ens_')]

    # Rebaseline to 1850-1900 before trend
    stats = compute_ensemble_stats(cmip_df)
    stats_sub = stats[mask]

    trends = []
    for col in ens_cols:
        s = sub[col].dropna()
        if len(s) < 12:
            continue
        trends.append(_trend_cdecade(sub.loc[s.index, 'date'], s))
    return np.array(trends)


def calculate_obs_trends(obs_df: pd.DataFrame,
                          start: str, end: str) -> dict:
    """Compute trend (°C/decade) for each observational dataset."""
    obs_cols = list(OBS_COLS)
    mask = (obs_df['date'] >= start) & (obs_df['date'] <= end)
    sub  = obs_df[mask]
    result = {}
    for col in obs_cols:
        if col not in sub.columns:
            continue
        s = sub[col].dropna()
        if len(s) < 24:
            result[col] = None
            continue
        result[col] = _trend_cdecade(sub.loc[s.index, 'date'], s)
    return result


def compute_variable_start_trends(cmip_df: pd.DataFrame,
                                   obs_df: pd.DataFrame,
                                   end_date: str = None,
                                   min_years: int = 15) -> dict:
    """
    For every start year from 1970 to (end_year - min_years), compute:
    - model mean, p05, p95 trend
    - obs trends for each dataset

    Returns dict with keys:
      start_years, model_mean, model_p05, model_p95, obs_{name}
    """
    if end_date is None:
        end_date = obs_df['date'].max().strftime('%Y-%m-%d')

    end_dt = pd.Timestamp(end_date)
    max_start_year = end_dt.year - min_years

    start_years = list(range(1970, max_start_year + 1))
    obs_cols = list(OBS_COLS)

    model_means, model_p05s, model_p95s = [], [], []
    obs_trends_by_col = {c: [] for c in obs_cols}

    ens_cols = [c for c in cmip_df.columns if c.startswith('ens_')]
    # Rebaseline cmip data once
    stats = compute_ensemble_stats(cmip_df)
    # Merge stats back onto cmip_df for individual member trends
    cmip_rebased = cmip_df.copy()
    for c in ens_cols:
        mask_bl = (cmip_df['date'].dt.year >= 1850) & (cmip_df['date'].dt.year <= 1900)
        base_mean = cmip_df.loc[mask_bl, c].mean()
        if not np.isnan(base_mean):
            cmip_rebased[c] = cmip_df[c] - base_mean

    for sy in start_years:
        start = f'{sy}-01-01'
        mask_m = (cmip_rebased['date'] >= start) & (cmip_rebased['date'] <= end_date)
        sub_m  = cmip_rebased[mask_m]

        member_trends = []
        for col in ens_cols:
            s = sub_m[col].dropna()
            if len(s) < 12:
                continue
            member_trends.append(_trend_cdecade(sub_m.loc[s.index, 'date'], s))

        if member_trends:
            model_means.append(np.mean(member_trends))
            model_p05s.append(np.percentile(member_trends, 5))
            model_p95s.append(np.percentile(member_trends, 95))
        else:
            model_means.append(np.nan)
            model_p05s.append(np.nan)
            model_p95s.append(np.nan)

        mask_o = (obs_df['date'] >= start) & (obs_df['date'] <= end_date)
        sub_o  = obs_df[mask_o]
        for col in obs_cols:
            if col not in sub_o.columns:
                obs_trends_by_col[col].append(np.nan)
                continue
            s = sub_o[col].dropna()
            if len(s) < 24:
                obs_trends_by_col[col].append(np.nan)
            else:
                obs_trends_by_col[col].append(
                    _trend_cdecade(sub_o.loc[s.index, 'date'], s)
                )

    result = {
        'start_years': start_years,
        'model_mean':  model_means,
        'model_p05':   model_p05s,
        'model_p95':   model_p95s,
    }
    for col in obs_cols:
        result[f'obs_{col}'] = obs_trends_by_col[col]
    return result


# ── Statistics card data ──────────────────────────────────────────────────────

def _trend_card(cmip_df, obs_df, start_year, last_date):
    """Compute obs mean trend, model mean trend, and model 5-95 range for a period."""
    start = f'{start_year}-01-01'
    end = last_date.strftime('%Y-%m-%d')
    obs_trends = calculate_obs_trends(obs_df, start, end)
    obs_vals = [v for v in obs_trends.values() if v is not None]
    obs_mean = np.mean(obs_vals) if obs_vals else None
    model_trends = calculate_member_trends(cmip_df, start, end)
    model_mean = np.mean(model_trends) if len(model_trends) > 0 else None
    model_p05 = np.percentile(model_trends, 5) if len(model_trends) > 0 else None
    model_p95 = np.percentile(model_trends, 95) if len(model_trends) > 0 else None
    return obs_mean, model_mean, model_p05, model_p95


def compute_model_obs_cards(cmip_df: pd.DataFrame, obs_df: pd.DataFrame,
                            cmip_label: str = 'CMIP6') -> dict:
    """Compute values for the 4 statistics cards.

    Cards:
      1. Model vs Observed warming since preindustrial (last 12 months)
      2. 1970-Present trend
      3. Past 25 years trend (dynamic start year)
      4. Past 15 years trend (dynamic start year)
    """
    stats = compute_ensemble_stats(cmip_df)
    current_year = datetime.today().year

    # Card 1: Current warming level via LOWESS smooth (20-year bandwidth)
    last_date = obs_df['date'].max()
    obs_cols = list(OBS_COLS)
    obs_mean_ts = obs_df[obs_cols].mean(axis=1)
    obs_time = obs_df['date'].dt.year + (obs_df['date'].dt.month - 0.5) / 12
    valid = obs_mean_ts.notna()
    t_valid = obs_time[valid].values
    y_valid = obs_mean_ts[valid].values
    span_years = t_valid[-1] - t_valid[0]
    frac = min(20.0 / span_years, 1.0) if span_years > 0 else 1.0
    smoothed = lowess(y_valid, t_valid, frac=frac, return_sorted=True)
    obs_recent_mean = smoothed[-1, 1]  # last smoothed value = current warming level

    # Model LOWESS — truncate to obs time range so endpoint matches present
    stats_trunc = stats[stats['date'] <= last_date].copy()
    model_time = stats_trunc['date'].dt.year + (stats_trunc['date'].dt.month - 0.5) / 12
    m_span = model_time.values[-1] - model_time.values[0] if len(model_time) > 1 else 1
    m_frac = min(20.0 / m_span, 1.0)
    model_smooth = lowess(stats_trunc['mean'].values, model_time.values, frac=m_frac, return_sorted=True)
    model_recent_mean = model_smooth[-1, 1]
    if 'p05' in stats_trunc.columns:
        p05_smooth = lowess(stats_trunc['p05'].values, model_time.values, frac=m_frac, return_sorted=True)
        model_p05_recent = p05_smooth[-1, 1]
    else:
        model_p05_recent = None
    if 'p95' in stats_trunc.columns:
        p95_smooth = lowess(stats_trunc['p95'].values, model_time.values, frac=m_frac, return_sorted=True)
        model_p95_recent = p95_smooth[-1, 1]
    else:
        model_p95_recent = None

    # Card 2: 1970-Present trend
    obs_1970, model_1970, m05_1970, m95_1970 = _trend_card(cmip_df, obs_df, 1970, last_date)

    # Card 3: Past 25 years trend
    start_25 = current_year - 25
    obs_25, model_25, m05_25, m95_25 = _trend_card(cmip_df, obs_df, start_25, last_date)

    # Card 4: Past 15 years trend
    start_15 = current_year - 15
    obs_15, model_15, m05_15, m95_15 = _trend_card(cmip_df, obs_df, start_15, last_date)

    def _fmt(v, suffix=''):
        return f'{v:.2f}{suffix}' if v is not None else 'N/A'

    def _fmt_range(lo, hi, suffix=''):
        if lo is not None and hi is not None:
            return f'{lo:.2f}–{hi:.2f}{suffix}'
        return 'N/A'

    return {
        'cmip_label': cmip_label,
        # Card 1
        'obs_warming': _fmt(obs_recent_mean, '°C'),
        'model_warming': _fmt(model_recent_mean, '°C'),
        'model_warming_range': _fmt_range(model_p05_recent, model_p95_recent, '°C'),
        # Card 2
        'obs_trend_1970': _fmt(obs_1970, '°C/dec'),
        'model_trend_1970': _fmt(model_1970, '°C/dec'),
        'model_range_1970': _fmt_range(m05_1970, m95_1970, '°C/dec'),
        # Card 3
        'start_25': start_25,
        'obs_trend_25': _fmt(obs_25, '°C/dec'),
        'model_trend_25': _fmt(model_25, '°C/dec'),
        'model_range_25': _fmt_range(m05_25, m95_25, '°C/dec'),
        # Card 4
        'start_15': start_15,
        'obs_trend_15': _fmt(obs_15, '°C/dec'),
        'model_trend_15': _fmt(model_15, '°C/dec'),
        'model_range_15': _fmt_range(m05_15, m95_15, '°C/dec'),
    }


def compute_running_scorecard(cmip_stats: pd.DataFrame,
                               obs_df: pd.DataFrame,
                               end_year: int) -> dict:
    """
    Compute running scorecard metrics through end_year:
    - pct_in_range: % of obs months inside model 5th-95th percentile
    - trend_diff: obs mean trend minus model mean trend (°C/decade)
    """
    obs_cols = list(OBS_COLS)
    mask_s = cmip_stats['date'].dt.year <= end_year
    mask_o = (obs_df['date'].dt.year >= 1970) & (obs_df['date'].dt.year <= end_year)

    s_sub = cmip_stats[mask_s]
    o_sub = obs_df[mask_o]

    merged = o_sub.merge(s_sub[['date','p05','p95']], on='date', how='inner')
    if merged.empty:
        return {'pct_in_range': 'N/A', 'trend_diff': 'N/A'}

    obs_mean = merged[obs_cols].mean(axis=1)
    in_range = ((obs_mean >= merged['p05']) & (obs_mean <= merged['p95'])).sum()
    total    = obs_mean.notna().sum()
    pct = int(round(in_range / total * 100)) if total > 0 else 0

    # Trend difference
    s_end = f'{end_year}-12-31'
    obs_t = calculate_obs_trends(o_sub, '1970-01-01', s_end)
    obs_t_vals = [v for v in obs_t.values() if v is not None]
    obs_trend_mean = np.mean(obs_t_vals) if obs_t_vals else None

    s_trend_sub = s_sub[s_sub['date'] >= '1970-01-01']
    if len(s_trend_sub) >= 12:
        model_trend = _trend_cdecade(s_trend_sub['date'], s_trend_sub['mean'])
    else:
        model_trend = None

    if obs_trend_mean is not None and model_trend is not None:
        diff = obs_trend_mean - model_trend
        trend_diff_str = f'{diff:+.2f}°C/dec'
    else:
        trend_diff_str = 'N/A'

    return {
        'pct_in_range': f'{pct}%',
        'trend_diff':   trend_diff_str,
    }


# ── Plot functions ─────────────────────────────────────────────────────────────

def _base_layout(theme: dict, title: str = None, height: int = 500) -> dict:
    """Shared layout. Figure titles live in the page DOM (panel headers), so
    the ``title`` argument is accepted but no longer rendered."""
    return dict(
        height=height,
        template=theme['template'],
        hovermode='x unified',
        hoverlabel=dict(bgcolor=theme['paper_color'],
                        bordercolor=theme['grid_color']),
    )


def create_models_vs_obs_timeseries(
    cmip_df: pd.DataFrame,
    obs_df: pd.DataFrame,
    rolling: bool = False,
    dark_mode: bool = False,
    gen_label: str = 'CMIP6',
    baseline: str = '1850-1900',
    scenario: str = 'SSP2-4.5',
) -> go.Figure:
    """
    Visualization 1: Model envelope vs. all observational datasets, 1900-2040.

    baseline: one of '1850-1900', '1951-1980', '1961-1990', '1971-2000', '1981-2010'.
    """
    from src.dashboard import get_theme
    theme = get_theme(dark_mode)
    mc    = MODEL_COLORS['dark' if dark_mode else 'light']
    oc    = OBS_COLORS['dark' if dark_mode else 'light']

    bl_start, bl_end = (int(x) for x in baseline.split('-'))

    stats = compute_ensemble_stats(cmip_df, baseline_start=bl_start, baseline_end=bl_end)

    # Filter to 1900-2040
    stats = stats[(stats['date'].dt.year >= 1900) & (stats['date'].dt.year <= 2040)]

    if rolling:
        # Require a full 12 months in the window so the line never extends
        # past available data for any series.
        stats = stats.set_index('date').rolling(12, min_periods=12).mean().reset_index()

    # Rebaseline obs from 1850-1900 to the selected baseline
    obs_cols_ordered = list(OBS_COLS)
    obs_to_plot = obs_df.copy()
    if baseline != '1850-1900':
        bl_mask = (obs_to_plot['date'].dt.year >= bl_start) & (obs_to_plot['date'].dt.year <= bl_end)
        for c in obs_cols_ordered:
            if c in obs_to_plot.columns:
                bl_mean = obs_to_plot.loc[bl_mask, c].mean()
                if not np.isnan(bl_mean):
                    obs_to_plot[c] = obs_to_plot[c] - bl_mean

    fig = go.Figure()

    # Model 5th-95th band
    fig.add_trace(go.Scatter(
        x=stats['date'], y=stats['p05'],
        mode='lines', line=dict(width=0), showlegend=False,
        hoverinfo='skip', name='_p05',
    ))
    fig.add_trace(go.Scatter(
        x=stats['date'], y=stats['p95'],
        mode='lines', line=dict(width=0),
        fill='tonexty', fillcolor=mc['band'],
        name=f'{gen_label} 5th–95th %ile',
        customdata=stats['p05'],
        hovertemplate='%{customdata:.2f} to %{y:.2f}°C'
                      '<extra>' + gen_label + ' 5–95%</extra>',
    ))

    # Model ensemble mean
    fig.add_trace(go.Scatter(
        x=stats['date'], y=stats['mean'],
        mode='lines', line=dict(color=mc['mean'], width=2),
        name=f'{gen_label} mean',
        hovertemplate='%{y:.2f}°C<extra>' + gen_label + ' mean</extra>',
    ))

    # Observations consolidated: the datasets agree closely, so draw their
    # min–max range as a band and the median as one line rather than six
    # near-identical traces.
    if rolling:
        for c in obs_cols_ordered:
            if c in obs_to_plot.columns:
                obs_to_plot[c] = obs_to_plot[c].rolling(12, min_periods=12).mean()

    obs_present = [c for c in obs_cols_ordered if c in obs_to_plot.columns]
    if obs_present:
        sub = obs_to_plot[obs_to_plot['date'].dt.year >= 1900].copy()
        vals = sub[obs_present]
        sub['obs_med'] = vals.median(axis=1)
        sub['obs_min'] = vals.min(axis=1)
        sub['obs_max'] = vals.max(axis=1)
        sub = sub.dropna(subset=['obs_med'])
        obs_line = OBS_MEDIAN_COLORS['dark' if dark_mode else 'light']
        obs_band = OBS_BAND_COLORS['dark' if dark_mode else 'light']
        fig.add_trace(go.Scatter(
            x=pd.concat([sub['date'], sub['date'][::-1]]),
            y=pd.concat([sub['obs_max'], sub['obs_min'][::-1]]),
            fill='toself', fillcolor=obs_band, line=dict(width=0),
            name=f'Obs range ({len(OBS_COLS)} datasets)', hoverinfo='skip',
        ))
        fig.add_trace(go.Scatter(
            x=sub['date'], y=sub['obs_med'],
            mode='lines', line=dict(color=obs_line, width=1.8),
            name=f'Observations (median of {len(OBS_COLS)})',
            hovertemplate='%{y:.2f}°C<extra>Obs median</extra>',
        ))

    # 1.5°C reference line (only meaningful for 1850-1900 baseline)
    if baseline == '1850-1900':
        fig.add_hline(y=1.5, line_dash='dash',
                      line_color=theme.get('threshold_color', 'orange'),
                      annotation_text='1.5°C', annotation_position='top left',
                      annotation_font_color=theme['text_color'])

    bl_label = f'{bl_start}\u2013{bl_end}'
    gen_title = f'{gen_label} \u2014 {scenario}' if scenario else gen_label
    layout = _base_layout(theme, f'Climate Models vs. Observations ({gen_title})', height=520)
    layout.update(
        yaxis_title=f'Temperature anomaly (\u00b0C, rel. {bl_label})',
        xaxis=dict(
            gridcolor=theme['grid_color'], showgrid=True,
            range=['1900-01-01', '2040-12-31'],
            # Monthly means: unified-hover header shows "Jul 2026", not "Jul 1, 2026"
            hoverformat='%b %Y',
        ),
    )
    fig.update_layout(layout)
    return fig


def create_trend_explorer(
    cmip_df: pd.DataFrame,
    obs_df: pd.DataFrame,
    dark_mode: bool = False,
    gen_label: str = 'CMIP6',
    scenario: str = 'SSP2-4.5',
) -> go.Figure:
    """
    Visualization 2: Warming trends by start year.
    X = start year (1970-2010), Y = trend to present (°C/decade).
    """
    from src.dashboard import get_theme
    theme = get_theme(dark_mode)
    mc    = MODEL_COLORS['dark' if dark_mode else 'light']
    oc    = OBS_COLORS['dark' if dark_mode else 'light']

    data = compute_variable_start_trends(cmip_df, obs_df)
    syears = data['start_years']

    fig = go.Figure()

    # Model band
    fig.add_trace(go.Scatter(
        x=syears, y=data['model_p05'],
        mode='lines', line=dict(width=0), showlegend=False,
        hoverinfo='skip', name='_p05',
    ))
    fig.add_trace(go.Scatter(
        x=syears, y=data['model_p95'],
        mode='lines', line=dict(width=0),
        fill='tonexty', fillcolor=mc['band'],
        name=f'{gen_label} 5th–95th %ile',
        customdata=data['model_p05'],
        hovertemplate='%{customdata:.3f} to %{y:.3f}°C/dec'
                      '<extra>' + gen_label + ' 5–95%</extra>',
    ))

    # Model mean
    fig.add_trace(go.Scatter(
        x=syears, y=data['model_mean'],
        mode='lines', line=dict(color=mc['mean'], width=2.5),
        name=f'{gen_label} mean',
        hovertemplate='%{y:.3f}°C/dec<extra>' + gen_label + ' mean</extra>',
    ))

    # Observed trends consolidated: min–max band + median across datasets
    obs_keys = [k for k in data if k.startswith('obs_')]
    if obs_keys:
        obs_mat = np.array([data[k] for k in obs_keys], dtype=float)
        obs_med = np.nanmedian(obs_mat, axis=0)
        obs_min = np.nanmin(obs_mat, axis=0)
        obs_max = np.nanmax(obs_mat, axis=0)
        obs_line = OBS_MEDIAN_COLORS['dark' if dark_mode else 'light']
        obs_band = OBS_BAND_COLORS['dark' if dark_mode else 'light']
        fig.add_trace(go.Scatter(
            x=list(syears) + list(syears)[::-1],
            y=list(obs_max) + list(obs_min)[::-1],
            fill='toself', fillcolor=obs_band, line=dict(width=0),
            name=f'Obs range ({len(OBS_COLS)} datasets)', hoverinfo='skip',
        ))
        fig.add_trace(go.Scatter(
            x=syears, y=obs_med,
            mode='lines', line=dict(color=obs_line, width=2, dash='dash'),
            name=f'Observations (median of {len(OBS_COLS)})',
            hovertemplate='%{y:.3f}°C/dec<extra>Obs median</extra>',
        ))

    gen_title = f'{gen_label} — {scenario}' if scenario else gen_label
    layout = _base_layout(theme,
                          f'Warming Trend by Start Year (to present) — {gen_title}',
                          height=500)
    layout.update(
        xaxis_title='Start Year of Trend',
        yaxis_title='Warming Trend (°C/decade)',
        xaxis=dict(gridcolor=theme['grid_color'], showgrid=True,
                   tickmode='linear', dtick=5),
    )
    fig.update_layout(layout)
    return fig


def create_trend_histogram_grid(
    cmip_df: pd.DataFrame,
    obs_df: pd.DataFrame,
    dark_mode: bool = False,
    gen_label: str = 'CMIP6',
    scenario: str = 'SSP2-4.5',
) -> go.Figure:
    """
    Visualization 3: 1×3 grid of trend histograms.
    Columns = three time periods for the selected CMIP generation.
    """
    from src.dashboard import get_theme
    theme = get_theme(dark_mode)
    oc    = OBS_COLORS['dark' if dark_mode else 'light']
    hist_color = HIST_COLORS['dark' if dark_mode else 'light']

    last_obs = obs_df['date'].max().strftime('%Y-%m-%d')
    periods = [
        ('1970-01-01', last_obs, '1970–present'),
        ('2001-01-01', last_obs, '2001–present'),
        ('2011-01-01', last_obs, '2011–present'),
    ]
    obs_labels = {
        'hadcrut5':   'HadCRUT5',
        'gistemp':    'GISTEMP',
        'noaa':       'NOAA',
        'berkeley':   'Berkeley',
        'copernicus': 'ERA5',
        'jra3q':      'JRA-3Q',
    }

    subplot_titles = [p[2] for p in periods]
    fig = make_subplots(
        rows=1, cols=3,
        subplot_titles=subplot_titles,
        horizontal_spacing=0.08,
    )

    obs_line = OBS_MEDIAN_COLORS['dark' if dark_mode else 'light']
    obs_band = OBS_BAND_COLORS['dark' if dark_mode else 'light']

    # Shared x-scale across the three panels so widths are comparable
    x_lo, x_hi = np.inf, -np.inf

    for col_i, (start, end, period_label) in enumerate(periods):
        c = col_i + 1
        obs_tr = calculate_obs_trends(obs_df, start, end)
        member_trends = calculate_member_trends(cmip_df, start, end)

        if len(member_trends) > 0:
            fig.add_trace(go.Histogram(
                x=member_trends, nbinsx=15,
                marker_color=hist_color,
                marker_line_color=theme['text_color'],
                marker_line_width=0.5,
                showlegend=False,
                hovertemplate='Trend: %{x:.3f}°C/dec<br>Count: %{y}<extra></extra>',
            ), row=1, col=c)
            x_lo = min(x_lo, float(np.min(member_trends)))
            x_hi = max(x_hi, float(np.max(member_trends)))

        # Observed trends as one band (min–max across datasets) + median line
        obs_vals = [v for v in obs_tr.values() if v is not None]
        if obs_vals:
            fig.add_vrect(
                x0=min(obs_vals), x1=max(obs_vals), row=1, col=c,
                fillcolor=obs_band, line_width=0, layer='below',
            )
            fig.add_vline(
                x=float(np.median(obs_vals)), row=1, col=c,
                line_dash='dash', line_color=obs_line, line_width=2,
            )
            x_lo = min(x_lo, min(obs_vals))
            x_hi = max(x_hi, max(obs_vals))

    fig.update_layout(
        height=380,
        template=theme['template'],
        showlegend=False,
        margin=dict(l=50, r=30, t=40, b=60),
        hovermode='closest',
    )
    fig.update_annotations(font_size=12)
    if np.isfinite(x_lo) and np.isfinite(x_hi):
        pad = (x_hi - x_lo) * 0.06
        for c in range(1, 4):
            fig.update_xaxes(title_text='°C/decade', row=1, col=c,
                             range=[x_lo - pad, x_hi + pad])
    else:
        for c in range(1, 4):
            fig.update_xaxes(title_text='°C/decade', row=1, col=c)
    return fig


def create_animated_scorecard(
    cmip_stats: pd.DataFrame,
    obs_df: pd.DataFrame,
    end_year: int = None,
    dark_mode: bool = False,
) -> go.Figure:
    """
    Visualization 4: Animated replay — obs line draws into model envelope.
    This returns the figure for the given end_year (used by the slider callback).
    """
    from src.dashboard import get_theme
    theme = get_theme(dark_mode)
    mc    = MODEL_COLORS['dark' if dark_mode else 'light']
    oc    = OBS_COLORS['dark' if dark_mode else 'light']

    if end_year is None:
        end_year = obs_df['date'].dt.year.max()

    # Full model stats (background)
    full_stats = cmip_stats[cmip_stats['date'].dt.year >= 1970]
    # Visible obs data (truncated to end_year)
    obs_cols = list(OBS_COLS)
    obs_visible = obs_df[
        (obs_df['date'].dt.year >= 1970) & (obs_df['date'].dt.year <= end_year)
    ].copy()
    obs_mean = obs_visible[obs_cols].mean(axis=1)
    obs_visible = obs_visible.assign(obs_mean=obs_mean)

    fig = go.Figure()

    # Static model band (always shown)
    fig.add_trace(go.Scatter(
        x=full_stats['date'], y=full_stats['p05'],
        mode='lines', line=dict(width=0), showlegend=False, hoverinfo='skip',
    ))
    fig.add_trace(go.Scatter(
        x=full_stats['date'], y=full_stats['p95'],
        mode='lines', line=dict(width=0),
        fill='tonexty', fillcolor=mc['band'],
        name='CMIP6 5th–95th %ile',
        hovertemplate='%{y:.2f}°C<extra>Model range</extra>',
    ))
    fig.add_trace(go.Scatter(
        x=full_stats['date'], y=full_stats['mean'],
        mode='lines', line=dict(color=mc['mean'], width=1.5, dash='dot'),
        name='CMIP6 mean', opacity=0.5,
        hovertemplate='%{y:.2f}°C<extra>Model mean</extra>',
    ))

    # Observed mean line (truncated)
    visible = obs_visible.dropna(subset=['obs_mean'])
    fig.add_trace(go.Scatter(
        x=visible['date'], y=visible['obs_mean'],
        mode='lines', line=dict(color=oc['berkeley'], width=2.5),
        name=f'Obs. mean ({len(OBS_COLS)} datasets)',
        hovertemplate='%{y:.2f}°C<extra>Obs. mean</extra>',
    ))

    # 1.5°C reference
    fig.add_hline(y=1.5, line_dash='dash',
                  line_color=theme.get('threshold_color', 'orange'),
                  annotation_text='1.5°C', annotation_position='top left',
                  annotation_font_color=theme['text_color'])

    # Key event markers (add_vline with date strings + annotations separately to avoid plotly bug)
    key_events = {
        1991: ('Pinatubo', -0.1),
        1998: ('El Niño', 0.8),
        2016: ('El Niño', 1.1),
        2023: ('Record warmth', 1.4),
    }
    for yr, (label, y_pos) in key_events.items():
        if yr <= end_year:
            fig.add_vline(x=f'{yr}-06-01', line_dash='dot',
                          line_color=theme['grid_color'], line_width=1)
            fig.add_annotation(
                x=f'{yr}-06-01', y=1.0, yref='paper',
                text=label, showarrow=False, xanchor='left',
                font=dict(size=9, color=theme['text_color']),
                bgcolor='rgba(0,0,0,0)',
            )

    layout = _base_layout(theme, f'Observations vs. Model Envelope (through {end_year})', height=480)
    layout.update(
        yaxis_title='Temperature anomaly (°C, rel. 1850–1900)',
        xaxis=dict(
            gridcolor=theme['grid_color'], showgrid=True,
            range=['1970-01-01', f'{max(end_year + 1, 2027)}-01-01'],
            hoverformat='%b %Y',
        ),
    )
    fig.update_layout(layout)
    return fig


# ── Static image generation ───────────────────────────────────────────────────

def generate_models_static_images(
    obs_df: pd.DataFrame,
    cmip3: pd.DataFrame,
    cmip5: pd.DataFrame,
    cmip6: pd.DataFrame,
    assets_dir: Path,
) -> None:
    """Pre-render all Models vs. Obs static images for dark and light modes."""
    import plotly.io as pio

    for dark_mode in [True, False]:
        mode = 'dark' if dark_mode else 'light'
        logger.info(f"Generating models static images ({mode})...")

        try:
            fig1 = create_models_vs_obs_timeseries(cmip6, obs_df, rolling=False, dark_mode=dark_mode)
            pio.write_image(fig1, assets_dir / f'models_timeseries_{mode}.png',
                            width=1200, height=520, scale=1.5)
        except Exception as e:
            logger.error(f"Failed to generate models_timeseries_{mode}: {e}")

        try:
            fig2 = create_trend_explorer(cmip6, obs_df, dark_mode=dark_mode)
            pio.write_image(fig2, assets_dir / f'models_trend_explorer_{mode}.png',
                            width=1200, height=500, scale=1.5)
        except Exception as e:
            logger.error(f"Failed to generate models_trend_explorer_{mode}: {e}")

        try:
            fig3 = create_trend_histogram_grid(cmip6, obs_df, dark_mode=dark_mode, gen_label='CMIP6')
            pio.write_image(fig3, assets_dir / f'models_histograms_{mode}.png',
                            width=1200, height=380, scale=1.5)
        except Exception as e:
            logger.error(f"Failed to generate models_histograms_{mode}: {e}")

    logger.info("Models static images generation complete")
