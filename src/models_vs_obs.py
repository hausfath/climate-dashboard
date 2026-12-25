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
from urllib.error import HTTPError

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
def _noaa_url(end_year: int):
    return f'https://www.ncei.noaa.gov/access/monitoring/climate-at-a-glance/global/time-series/globe/land_ocean/tavg/1/0/1850-{end_year}/data.csv'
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

# One hue per CMIP generation on the trend-distribution panel (validated for
# colour-vision deficiency on both surfaces; the x-axis labels carry identity
# too). CMIP6 keeps the teal used for the model ensemble elsewhere on the tab.
GEN_COLORS = {
    'light': {'cmip3': '#2e6fc9', 'cmip5': '#b97a12', 'cmip6': '#0f9d94'},
    'dark':  {'cmip3': '#5b9cf5', 'cmip5': '#d39a2e', 'cmip6': '#38c2a8'},
}

OBS_TITLES = {
    'hadcrut5': 'HadCRUT5', 'gistemp': 'GISTEMP', 'noaa': 'NOAA',
    'berkeley': 'Berkeley Earth', 'copernicus': 'ERA5', 'jra3q': 'JRA-3Q',
}


def _rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip('#')
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return f'rgba({r}, {g}, {b}, {alpha})'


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
    # NCEI returns 404 for an end year with no data yet, which lasts from 1
    # January until the January value posts in mid-February.
    year = datetime.today().year
    try:
        df = pd.read_csv(_noaa_url(year), skiprows=5, names=['date', 'noaa'])
    except HTTPError as e:
        if e.code != 404:
            raise
        logger.info(f"NOAA: nothing published for {year} yet, using {year - 1}")
        df = pd.read_csv(_noaa_url(year - 1), skiprows=5, names=['date', 'noaa'])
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
#
# Model trends use every joined historical + scenario run of every model
# (data/cmip/esgf/, annual global-mean tas from ESGF/Pangeo; same archive and
# estimator as the AR7 WGI Chapter 2 trend figure):
#   - OLS slope on annual means;
#   - whole-window rule: a run enters a window only if every year is present;
#   - run r of model i is weighted 1/(n_i * K), with n_i the model's run count
#     and K the number of models in that window, so each model carries equal
#     total weight however many runs it submitted; percentiles are weighted.
# Observed trends use annual means of each record. The current year enters as
# its year-to-date mean once MIN_YTD_MONTHS months are in; before that the
# windows end in the last complete year.

ESGF_DIR = DATA_DIR / 'esgf'
GEN_ORDER = ('cmip3', 'cmip5', 'cmip6')
GEN_LABELS = {'cmip3': 'CMIP3', 'cmip5': 'CMIP5', 'cmip6': 'CMIP6'}
TREND_START = 1970          # first start year for the long window / explorer
MIN_TREND_YEARS = 15        # shortest window shown
MIN_YTD_MONTHS = 9          # months needed before the current year is used
RANK_BOOT_N, RANK_BOOT_SEED = 2000, 26

_RUNS_CACHE: dict = {}


def load_cmip_runs(gen: str) -> pd.DataFrame:
    """Annual global-mean tas (°C) for every joined run of a generation:
    year index, one column per run named ``MODEL__member``."""
    gen = gen.lower()
    if gen not in _RUNS_CACHE:
        path = ESGF_DIR / f'{gen}_annual_tas.csv'
        if not path.exists():
            logger.warning(f"CMIP all-runs file not found: {path}")
            _RUNS_CACHE[gen] = pd.DataFrame()
        else:
            df = pd.read_csv(path, index_col='year')
            df.index = df.index.astype(int)
            _RUNS_CACHE[gen] = df.sort_index()
            logger.info(f"Loaded {gen} runs: {df.shape[1]} runs, "
                        f"{run_models(df.columns).nunique()} models")
    return _RUNS_CACHE[gen]


def run_models(runs) -> pd.Series:
    """Model name for each run label (``MODEL__member`` → ``MODEL``)."""
    runs = pd.Index(runs)
    return pd.Series([r.split('__')[0] for r in runs], index=runs)


def c_weights(models: pd.Series) -> pd.Series:
    """Run weights 1/(n_i * K): equal total weight per model."""
    n_i = models.map(models.value_counts())
    return 1.0 / (n_i * models.nunique())


def weighted_quantile(x, q, w=None) -> np.ndarray:
    """Weighted quantiles (q in 0–100) from the midpoint-interpolated weighted
    ECDF (Hazen positions when the weights are equal)."""
    x = np.asarray(x, float)
    w = np.ones_like(x) if w is None else np.asarray(w, float)
    o = np.argsort(x)
    x, w = x[o], w[o]
    c = (np.cumsum(w) - 0.5 * w) / w.sum()
    return np.interp(np.asarray(q, float) / 100.0, c, x)


def obs_annual_means(obs_df: pd.DataFrame) -> pd.DataFrame:
    """Annual means of each record (year index, OBS_COLS columns). A past year
    needs all 12 months; the latest year in the file is kept as a year-to-date
    mean when it has at least MIN_YTD_MONTHS months."""
    cols = [c for c in OBS_COLS if c in obs_df.columns]
    by_year = obs_df.groupby(obs_df['date'].dt.year)[cols]
    means, counts = by_year.mean(), by_year.count()
    last = int(means.index.max())
    need = pd.Series(12, index=means.index)
    need.loc[last] = MIN_YTD_MONTHS
    return means.where(counts.ge(need, axis=0))


def trend_end_year(obs_ann: pd.DataFrame) -> int:
    """Latest year for which at least half of the records have an annual
    (or sufficiently complete year-to-date) mean."""
    ok = obs_ann.notna().sum(axis=1) >= max(1, obs_ann.shape[1] // 2)
    return int(ok[ok].index.max())


def end_year_is_partial(obs_df: pd.DataFrame, end_year: int) -> bool:
    """True when the window end year is a year-to-date mean."""
    cols = [c for c in OBS_COLS if c in obs_df.columns]
    n = obs_df.loc[obs_df['date'].dt.year == end_year, cols].count()
    return bool((n < 12).any())


def annual_trends(annual_df: pd.DataFrame, y0: int, y1: int) -> pd.Series:
    """OLS trend (°C/decade) over y0..y1 inclusive for every column that has
    all years of the window."""
    years = np.arange(y0, y1 + 1)
    sub = annual_df.reindex(years)
    keep = sub.columns[sub.notna().all(axis=0)]
    if len(keep) == 0:
        return pd.Series(dtype=float)
    x = years - years.mean()
    v = sub[keep].values
    slope = (x[:, None] * (v - v.mean(0))).sum(0) / (x ** 2).sum()
    return pd.Series(slope * 10.0, index=keep)


def standard_windows(end_year: int) -> list:
    """The three windows shown on the cards and the distribution panel."""
    return [
        ('since_1970', 'Since 1970', TREND_START, end_year),
        ('past_30', 'Past 30 years', end_year - 29, end_year),
        ('past_15', 'Past 15 years', end_year - 14, end_year),
    ]


def obs_rank(trends, weights, obs_vals) -> float:
    """Weighted share of model runs warming more slowly than observed,
    averaged over the observational records (0–1)."""
    t, w = np.asarray(trends, float), np.asarray(weights, float)
    obs_vals = np.asarray(obs_vals, float)
    if t.size == 0 or obs_vals.size == 0:
        return np.nan
    below = (t[:, None] < obs_vals[None, :]).mean(axis=1)
    return float(np.sum(w * below) / np.sum(w))


def window_stats(runs: pd.DataFrame, obs_ann: pd.DataFrame,
                 y0: int, y1: int) -> dict:
    """Model and observed trend statistics for one window."""
    tr = annual_trends(runs, y0, y1)
    models = run_models(tr.index)
    w = c_weights(models) if len(tr) else pd.Series(dtype=float)
    obs_tr = annual_trends(obs_ann, y0, y1)
    out = {
        'y0': y0, 'y1': y1,
        'trends': tr, 'models': models, 'weights': w,
        'n_runs': int(len(tr)), 'n_models': int(models.nunique()),
        'obs': obs_tr.to_dict(),
        'obs_median': float(obs_tr.median()) if len(obs_tr) else np.nan,
        'obs_min': float(obs_tr.min()) if len(obs_tr) else np.nan,
        'obs_max': float(obs_tr.max()) if len(obs_tr) else np.nan,
    }
    if len(tr):
        q = weighted_quantile(tr.values, [5, 17, 50, 83, 95], w.values)
        out.update(p05=q[0], p17=q[1], p50=q[2], p83=q[3], p95=q[4],
                   mean=float(np.average(tr.values, weights=w.values)),
                   model_means=tr.groupby(models).mean(),
                   model_counts=models.value_counts(),
                   rank=obs_rank(tr.values, w.values, obs_tr.values))
    else:
        out.update(p05=np.nan, p17=np.nan, p50=np.nan, p83=np.nan, p95=np.nan,
                   mean=np.nan, model_means=pd.Series(dtype=float),
                   model_counts=pd.Series(dtype=int), rank=np.nan)
    return out


def obs_rank_interval(stats: dict, n_boot: int = RANK_BOOT_N,
                      seed: int = RANK_BOOT_SEED) -> tuple:
    """90% interval on the observed rank from a two-stage bootstrap: resample
    models with replacement, then each drawn model's runs. Covers which
    models exist and the internal variability within each; the observational
    records are held fixed."""
    tr, models = stats['trends'], stats['models']
    obs_vals = np.array(list(stats['obs'].values()), float)
    if len(tr) == 0 or obs_vals.size == 0:
        return (np.nan, np.nan)
    below = (tr.values[:, None] < obs_vals[None, :]).mean(axis=1)
    groups = [below[(models == m).values] for m in pd.unique(models)]
    K = len(groups)
    rng = np.random.default_rng(seed)
    reps = np.empty(n_boot)
    for b in range(n_boot):
        tot = 0.0
        for k in rng.integers(0, K, K):
            g = groups[k]
            tot += g[rng.integers(0, g.size, g.size)].mean()
        reps[b] = tot / K
    lo, hi = np.percentile(reps, [5, 95])
    return (float(lo), float(hi))


def _trend_cdecade(x_dates: pd.Series, y_vals: pd.Series) -> float:
    """Linear trend in °C/decade from dated (monthly) values."""
    x = (x_dates - x_dates.iloc[0]).dt.days.values.astype(float)
    slope, *_ = linregress(x, y_vals.values)
    return slope * 365.25 * 10


def calculate_obs_trends(obs_df: pd.DataFrame,
                          start: str, end: str) -> dict:
    """Trend (°C/decade) of each record from monthly data between two dates.
    Used by the running scorecard only; the trend panels use annual means."""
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


def compute_variable_start_trends(runs: pd.DataFrame,
                                   obs_df: pd.DataFrame) -> dict:
    """Trend to the present for every start year from TREND_START to the last
    one leaving MIN_TREND_YEARS years: weighted model median, mean, 5–95% and
    17–83% across all runs, and the trend of each observational record."""
    obs_ann = obs_annual_means(obs_df)
    end_year = trend_end_year(obs_ann)
    start_years = list(range(TREND_START, end_year - MIN_TREND_YEARS + 2))
    keys = ('p05', 'p17', 'p50', 'p83', 'p95', 'mean', 'rank')
    acc = {k: [] for k in keys}
    obs_by_col = {c: [] for c in obs_ann.columns}
    n_models, n_runs = [], []
    for sy in start_years:
        st = window_stats(runs, obs_ann, sy, end_year)
        for k in keys:
            acc[k].append(st[k])
        n_models.append(st['n_models'])
        n_runs.append(st['n_runs'])
        for c in obs_ann.columns:
            obs_by_col[c].append(st['obs'].get(c, np.nan))
    result = {
        'start_years': start_years, 'end_year': end_year,
        'model_median': acc['p50'], 'model_mean': acc['mean'],
        'model_p05': acc['p05'], 'model_p17': acc['p17'],
        'model_p83': acc['p83'], 'model_p95': acc['p95'],
        'obs_rank': acc['rank'], 'n_models': n_models, 'n_runs': n_runs,
    }
    for c in obs_ann.columns:
        result[f'obs_{c}'] = obs_by_col[c]
    return result


def models_alignment(runs: pd.DataFrame, obs_df: pd.DataFrame) -> dict | None:
    """Where the observed since-1970 trend ranks among single model runs,
    with a 90% bootstrap interval, for the hero gauge."""
    try:
        obs_ann = obs_annual_means(obs_df)
        end_year = trend_end_year(obs_ann)
        st = window_stats(runs, obs_ann, TREND_START, end_year)
        if not np.isfinite(st['rank']):
            return None
        lo, hi = obs_rank_interval(st)
        pct, lo, hi = st['rank'] * 100, lo * 100, hi * 100
        # Only call it one-sided when the whole interval sits on that side.
        if hi < 33:
            phrase = "in the lower third"
        elif lo > 67:
            phrase = "in the upper third"
        elif hi < 50:
            phrase = "below the middle"
        elif lo > 50:
            phrase = "above the middle"
        else:
            phrase = "near the middle"
        return {'percentile': pct, 'lo': lo, 'hi': hi, 'phrase': phrase,
                'obs_trend': st['obs_median'], 'end_year': end_year,
                'n_models': st['n_models'], 'n_runs': st['n_runs']}
    except Exception as e:
        logger.warning(f"models_alignment failed: {e}")
        return None


# ── Statistics card data ──────────────────────────────────────────────────────

def compute_model_obs_cards(cmip_df: pd.DataFrame, obs_df: pd.DataFrame,
                            cmip_label: str = 'CMIP6',
                            runs: pd.DataFrame = None) -> dict:
    """Compute values for the 4 statistics cards.

    Cards:
      1. Model vs observed warming since preindustrial (20-year LOWESS
         endpoint; monthly one-run-per-model ensemble in ``cmip_df``)
      2. Trend since 1970
      3. Trend over the past 30 years
      4. Trend over the past 15 years
    Cards 2–4 use every run in ``runs`` (annual, equal weight per model):
    observed = median of the records, models = weighted median and 5–95%.
    """
    stats = compute_ensemble_stats(cmip_df)
    if runs is None:
        runs = load_cmip_runs(cmip_label.lower())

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

    # Cards 2–4: trends over the three standard windows
    obs_ann = obs_annual_means(obs_df)
    end_year = trend_end_year(obs_ann)
    win = {key: window_stats(runs, obs_ann, y0, y1)
           for key, _, y0, y1 in standard_windows(end_year)}

    def _fmt(v, suffix=''):
        return f'{v:.2f}{suffix}' if v is not None and np.isfinite(v) else 'N/A'

    def _fmt_range(lo, hi, suffix=''):
        if lo is not None and hi is not None and np.isfinite(lo) and np.isfinite(hi):
            return f'{lo:.2f}–{hi:.2f}{suffix}'
        return 'N/A'

    return {
        'cmip_label': cmip_label,
        # Card 1
        'obs_warming': _fmt(obs_recent_mean, '°C'),
        'model_warming': _fmt(model_recent_mean, '°C'),
        'model_warming_range': _fmt_range(model_p05_recent, model_p95_recent, '°C'),
        'end_year': end_year,
        'end_partial': end_year_is_partial(obs_df, end_year),
        'n_models': win['since_1970']['n_models'],
        'n_runs': win['since_1970']['n_runs'],
        # Card 2
        'obs_trend_1970': _fmt(win['since_1970']['obs_median'], '°C/dec'),
        'model_trend_1970': _fmt(win['since_1970']['p50'], '°C/dec'),
        'model_range_1970': _fmt_range(win['since_1970']['p05'],
                                       win['since_1970']['p95'], '°C/dec'),
        # Card 3
        'start_30': win['past_30']['y0'],
        'obs_trend_30': _fmt(win['past_30']['obs_median'], '°C/dec'),
        'model_trend_30': _fmt(win['past_30']['p50'], '°C/dec'),
        'model_range_30': _fmt_range(win['past_30']['p05'],
                                     win['past_30']['p95'], '°C/dec'),
        # Card 4
        'start_15': win['past_15']['y0'],
        'obs_trend_15': _fmt(win['past_15']['obs_median'], '°C/dec'),
        'model_trend_15': _fmt(win['past_15']['p50'], '°C/dec'),
        'model_range_15': _fmt_range(win['past_15']['p05'],
                                     win['past_15']['p95'], '°C/dec'),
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
    runs: pd.DataFrame,
    obs_df: pd.DataFrame,
    dark_mode: bool = False,
    gen_label: str = 'CMIP6',
    scenario: str = 'SSP2-4.5',
) -> go.Figure:
    """
    Visualization 2: Warming trends by start year.
    X = start year, Y = trend from that year to the present (°C/decade).
    Model bands are weighted percentiles across all runs (equal weight per
    model): 5–95% outer, 17–83% inner, with the weighted median.
    """
    from src.dashboard import get_theme
    theme = get_theme(dark_mode)
    mc    = MODEL_COLORS['dark' if dark_mode else 'light']

    data = compute_variable_start_trends(runs, obs_df)
    syears = data['start_years']

    fig = go.Figure()

    # Model bands: 5–95% then 17–83% on top (same tint, so the core is darker)
    for lo_key, hi_key, label in (('model_p05', 'model_p95', '5–95%'),
                                  ('model_p17', 'model_p83', '17–83%')):
        fig.add_trace(go.Scatter(
            x=syears, y=data[lo_key],
            mode='lines', line=dict(width=0), showlegend=False,
            hoverinfo='skip',
        ))
        fig.add_trace(go.Scatter(
            x=syears, y=data[hi_key],
            mode='lines', line=dict(width=0),
            fill='tonexty', fillcolor=mc['band'],
            name=f'{gen_label} runs, {label}',
            customdata=data[lo_key],
            hovertemplate='%{customdata:.3f} to %{y:.3f}°C/dec'
                          '<extra>' + gen_label + ' ' + label + '</extra>',
        ))

    fig.add_trace(go.Scatter(
        x=syears, y=data['model_median'],
        mode='lines', line=dict(color=mc['mean'], width=2.5),
        name=f'{gen_label} median',
        hovertemplate='%{y:.3f}°C/dec<extra>' + gen_label + ' median</extra>',
    ))

    # Observed trends consolidated: min–max band + median across datasets
    obs_keys = [f'obs_{c}' for c in OBS_COLS if f'obs_{c}' in data]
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
            name=f'Obs range ({len(obs_keys)} datasets)', hoverinfo='skip',
        ))
        fig.add_trace(go.Scatter(
            x=syears, y=obs_med,
            mode='lines', line=dict(color=obs_line, width=2, dash='dash'),
            name=f'Observations (median of {len(obs_keys)})',
            hovertemplate='%{y:.3f}°C/dec<extra>Obs median</extra>',
        ))

    gen_title = f'{gen_label} — {scenario}' if scenario else gen_label
    layout = _base_layout(theme,
                          f'Warming Trend by Start Year (to present) — {gen_title}',
                          height=500)
    layout.update(
        xaxis_title=f"Start year of trend (each trend runs to {data['end_year']})",
        yaxis_title='Warming trend (°C/decade)',
        xaxis=dict(gridcolor=theme['grid_color'], showgrid=True,
                   tickmode='linear', dtick=5),
    )
    fig.update_layout(layout)
    return fig


def _weighted_violin(values, weights, n_grid: int = 160):
    """Weighted Gaussian KDE of run trends for a violin outline. The curve
    is carried 1.5 bandwidths past the most extreme run so the ends taper
    instead of being cut flat. Returns (y grid, density scaled to max 1)."""
    from scipy.stats import gaussian_kde
    values = np.asarray(values, float)
    weights = np.asarray(weights, float)
    kde = gaussian_kde(values, weights=weights)
    bw = float(np.sqrt(kde.covariance[0, 0]))
    grid = np.linspace(values.min() - 1.5 * bw, values.max() + 1.5 * bw, n_grid)
    dens = kde(grid)
    return grid, dens / dens.max()


def _swarm_offsets(values, y_span: float, step: float = 0.075,
                   n_bins: int = 30) -> np.ndarray:
    """Deterministic horizontal offsets that spread dots sharing a y-bin
    symmetrically about the column centre."""
    values = np.asarray(values, float)
    off = np.zeros(values.size)
    if values.size == 0 or y_span <= 0:
        return off
    bins = np.floor((values - values.min()) / (y_span / n_bins)).astype(int)
    for b in np.unique(bins):
        idx = np.where(bins == b)[0]
        idx = idx[np.argsort(values[idx])]
        k = np.arange(idx.size)
        # 0, +1, -1, +2, -2 ... so a lone dot sits on the centre line
        pos = np.where(k % 2 == 1, (k + 1) // 2, -(k // 2))
        off[idx] = pos * step
    return off


def create_trend_violins(
    runs_by_gen: dict,
    obs_df: pd.DataFrame,
    dark_mode: bool = False,
) -> go.Figure:
    """
    Visualization 3: where observed trends fall within the distribution of
    model trends, for three windows ending in the present and all three CMIP
    generations side by side.

    Each violin is the weighted distribution of every run's trend (equal
    weight per model), so its width reflects differences between models and
    internal variability together. Thick bar 17–83%, thin bar 5–95%, tick =
    median, open dots = each model's mean over its runs. Observations: one
    dot per record, dashed line at their median.
    """
    from src.dashboard import get_theme
    theme = get_theme(dark_mode)
    mode = 'dark' if dark_mode else 'light'
    gcol = GEN_COLORS[mode]
    obs_line = OBS_MEDIAN_COLORS[mode]
    obs_band = OBS_BAND_COLORS[mode]

    obs_ann = obs_annual_means(obs_df)
    end_year = trend_end_year(obs_ann)
    windows = standard_windows(end_year)
    gens = [g for g in GEN_ORDER
            if g in runs_by_gen and not runs_by_gen[g].empty]

    fig = make_subplots(
        rows=1, cols=len(windows),
        subplot_titles=[f'{label} · {y0}–{y1}' for _, label, y0, y1 in windows],
        horizontal_spacing=0.07,
    )
    HALF = 0.40          # violin half-width in column units

    for ci, (_, wlabel, y0, y1) in enumerate(windows, start=1):
        ticktext = ['Obs']
        first = None
        for gi, gen in enumerate(gens, start=1):
            st = window_stats(runs_by_gen[gen], obs_ann, y0, y1)
            if first is None:
                first = st
            label, color = GEN_LABELS[gen], gcol[gen]
            ticktext.append(f"{label}<br>{st['n_models']} ({st['n_runs']})")
            if st['n_runs'] < 3:
                continue
            grid, dens = _weighted_violin(st['trends'].values,
                                          st['weights'].values)
            fig.add_trace(go.Scatter(
                x=np.concatenate([gi - HALF * dens, (gi + HALF * dens)[::-1]]),
                y=np.concatenate([grid, grid[::-1]]),
                mode='lines', line=dict(width=0), fill='toself',
                fillcolor=_rgba(color, 0.22), hoverinfo='skip',
                showlegend=False,
            ), row=1, col=ci)
            # 5–95% and 17–83% bars
            for lo, hi, width in ((st['p05'], st['p95'], 2),
                                  (st['p17'], st['p83'], 7)):
                fig.add_trace(go.Scatter(
                    x=[gi, gi], y=[lo, hi], mode='lines',
                    line=dict(color=color, width=width),
                    hoverinfo='skip', showlegend=False,
                ), row=1, col=ci)
            # median tick, in the surface colour so it reads across the bar
            fig.add_trace(go.Scatter(
                x=[gi - 0.2, gi + 0.2], y=[st['p50'], st['p50']],
                mode='lines', line=dict(color=theme['text_color'], width=2.5),
                hoverinfo='skip', showlegend=False,
            ), row=1, col=ci)
            # per-model ensemble means
            mm = st['model_means'].sort_values()
            span = float(grid[-1] - grid[0])
            fig.add_trace(go.Scatter(
                x=gi + _swarm_offsets(mm.values, span), y=mm.values,
                mode='markers',
                marker=dict(symbol='circle-open', size=7, color=color,
                            line=dict(width=1.4, color=color)),
                customdata=np.column_stack([
                    mm.index, st['model_counts'].reindex(mm.index).values]),
                hovertemplate='<b>%{customdata[0]}</b><br>'
                              '%{y:.3f}°C/dec, mean of %{customdata[1]} run(s)'
                              '<extra>' + label + '</extra>',
                showlegend=False,
            ), row=1, col=ci)
            # one hover target per violin carrying the summary
            fig.add_trace(go.Scatter(
                x=[gi], y=[st['p50']], mode='markers',
                marker=dict(size=16, color='rgba(0,0,0,0)'),
                hovertemplate=(
                    f"<b>{label}</b> · {y0}–{y1}<br>"
                    f"Median {st['p50']:.3f}°C/dec<br>"
                    f"17–83%: {st['p17']:.3f} to {st['p83']:.3f}°C/dec<br>"
                    f"5–95%: {st['p05']:.3f} to {st['p95']:.3f}°C/dec<br>"
                    f"{st['n_models']} models, {st['n_runs']} runs<br>"
                    f"Share of runs below obs: {st['rank'] * 100:.0f}%"
                    "<extra></extra>"),
                showlegend=False,
            ), row=1, col=ci)

        # Observations: record dots, median line and range band
        if first is not None and first['obs']:
            names = list(first['obs'].keys())
            vals = np.array([first['obs'][n] for n in names], float)
            fig.add_hrect(y0=float(vals.min()), y1=float(vals.max()),
                          row=1, col=ci, fillcolor=obs_band, line_width=0,
                          layer='below')
            fig.add_hline(y=float(np.median(vals)), row=1, col=ci,
                          line_dash='dash', line_color=obs_line, line_width=1.6)
            fig.add_trace(go.Scatter(
                x=_swarm_offsets(vals, float(vals.max() - vals.min()) or 1.0,
                                 step=0.11, n_bins=8),
                y=vals, mode='markers',
                marker=dict(size=7, color=obs_line,
                            line=dict(width=1, color=theme['paper_color'])),
                customdata=[OBS_TITLES.get(n, n) for n in names],
                hovertemplate='<b>%{customdata}</b><br>%{y:.3f}°C/dec'
                              '<extra>Observed</extra>',
                showlegend=False,
            ), row=1, col=ci)

        fig.update_xaxes(row=1, col=ci, tickmode='array',
                         tickvals=list(range(len(gens) + 1)),
                         ticktext=ticktext, range=[-0.6, len(gens) + 0.6],
                         showgrid=False, zeroline=False)
        fig.update_yaxes(row=1, col=ci, zeroline=False,
                         gridcolor=theme['grid_color'],
                         title_text=('Warming trend (°C/decade)' if ci == 1
                                     else '°C/decade'),
                         title_standoff=6)

    fig.update_layout(
        height=460,
        template=theme['template'],
        showlegend=False,
        margin=dict(l=60, r=24, t=44, b=64),
        hovermode='closest',
        hoverlabel=dict(bgcolor=theme['paper_color'],
                        bordercolor=theme['grid_color']),
    )
    fig.update_annotations(font_size=13)
    return fig


def compute_rolling_rank(runs_by_gen: dict, obs_df: pd.DataFrame,
                         window: int = MIN_TREND_YEARS) -> pd.DataFrame:
    """Rank of the observed trend among model runs for every ``window``-year
    period ending between TREND_START + window - 1 and the present.

    One row per end year: start_year, end_year, the observed median trend,
    and for each generation the weighted share of runs warming more slowly
    than observed (0–100, averaged over the records) plus the model median.
    """
    obs_ann = obs_annual_means(obs_df)
    end_year = trend_end_year(obs_ann)
    rows = []
    for y1 in range(TREND_START + window - 1, end_year + 1):
        y0 = y1 - window + 1
        row = {'start_year': y0, 'end_year': y1}
        for gen in GEN_ORDER:
            runs = runs_by_gen.get(gen)
            if runs is None or runs.empty:
                continue
            st = window_stats(runs, obs_ann, y0, y1)
            row['obs_median'] = st['obs_median']
            row['n_obs'] = len(st['obs'])
            row[f'{gen}_rank'] = st['rank'] * 100
            row[f'{gen}_median'] = st['p50']
            row[f'{gen}_n_models'] = st['n_models']
        rows.append(row)
    return pd.DataFrame(rows)


def create_rolling_rank(
    runs_by_gen: dict,
    obs_df: pd.DataFrame,
    dark_mode: bool = False,
) -> go.Figure:
    """
    Visualization 4: how the observed 15-year trend has ranked among model
    runs over time. X = last year of each 15-year window, Y = share of runs
    (equal weight per model) warming more slowly than observed. One line per
    CMIP generation; 50% means observations sit at the model median.
    """
    from src.dashboard import get_theme
    theme = get_theme(dark_mode)
    mode = 'dark' if dark_mode else 'light'
    gcol = GEN_COLORS[mode]
    window = MIN_TREND_YEARS

    df = compute_rolling_rank(runs_by_gen, obs_df, window)
    fig = go.Figure()

    # Central two-thirds of the model distribution, for orientation
    fig.add_hrect(y0=17, y1=83, fillcolor=theme['grid_color'], line_width=0,
                  layer='below')
    fig.add_hline(y=50, line_color=theme['line_color'], line_width=1)

    span = [f'{a}–{b}' for a, b in zip(df['start_year'], df['end_year'])]
    ends = []
    for gen in GEN_ORDER:
        col = f'{gen}_rank'
        if col not in df.columns:
            continue
        label = GEN_LABELS[gen]
        fig.add_trace(go.Scatter(
            x=df['end_year'], y=df[col], mode='lines',
            line=dict(color=gcol[gen], width=2.2),
            name=label,
            customdata=np.column_stack([span, df['obs_median'],
                                        df[f'{gen}_median']]),
            hovertemplate='%{y:.0f}% of runs below obs '
                          '(obs %{customdata[1]:.2f}, model median '
                          '%{customdata[2]:.2f}°C/dec)'
                          '<extra>' + label + '</extra>',
        ))
        last = df.dropna(subset=[col]).iloc[-1]
        ends.append([float(last[col]), float(last['end_year']), label])

    # Direct labels at the line ends, nudged apart where they would collide
    ends.sort()
    for i in range(1, len(ends)):
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + 5.5)
    for y, x, label in ends:
        fig.add_annotation(
            x=x, y=min(y, 98), text=label, showarrow=False,
            xanchor='left', xshift=8,
            font=dict(size=12, color=theme['text_color']))

    layout = _base_layout(theme, height=440)
    layout.update(
        xaxis_title=f'Last year of each {window}-year window',
        yaxis_title='Share of model runs below observed trend (%)',
        xaxis=dict(gridcolor=theme['grid_color'], showgrid=True, dtick=5,
                   range=[df['end_year'].min() - 0.5,
                          df['end_year'].max() + 3.2]),
        yaxis=dict(range=[0, 100], dtick=25, gridcolor=theme['grid_color'],
                   zeroline=False),
        margin=dict(l=60, r=24, t=30, b=56),
        showlegend=False,
    )
    fig.update_layout(layout)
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
    """Pre-render the Models vs. Obs static images for dark and light modes.
    ``cmip6`` is the monthly one-run-per-model ensemble for the scorecard;
    the trend panels load the all-runs files themselves (``cmip3``/``cmip5``
    are unused and kept for the existing call signature)."""
    import plotly.io as pio

    runs_by_gen = {g: load_cmip_runs(g) for g in GEN_ORDER}

    for dark_mode in [True, False]:
        mode = 'dark' if dark_mode else 'light'
        logger.info(f"Generating models static images ({mode})...")

        try:
            # 12-month smoothing: the default state of the Smoothing control
            fig1 = create_models_vs_obs_timeseries(cmip6, obs_df, rolling=True, dark_mode=dark_mode)
            pio.write_image(fig1, assets_dir / f'models_timeseries_{mode}.png',
                            width=1200, height=520, scale=1.5)
        except Exception as e:
            logger.error(f"Failed to generate models_timeseries_{mode}: {e}")

        try:
            fig2 = create_trend_explorer(runs_by_gen['cmip6'], obs_df, dark_mode=dark_mode)
            pio.write_image(fig2, assets_dir / f'models_trend_explorer_{mode}.png',
                            width=1200, height=500, scale=1.5)
        except Exception as e:
            logger.error(f"Failed to generate models_trend_explorer_{mode}: {e}")

        try:
            fig3 = create_trend_violins(runs_by_gen, obs_df, dark_mode=dark_mode)
            pio.write_image(fig3, assets_dir / f'models_trend_violins_{mode}.png',
                            width=1200, height=460, scale=1.5)
        except Exception as e:
            logger.error(f"Failed to generate models_trend_violins_{mode}: {e}")

        try:
            fig4 = create_rolling_rank(runs_by_gen, obs_df, dark_mode=dark_mode)
            pio.write_image(fig4, assets_dir / f'models_rolling_rank_{mode}.png',
                            width=1200, height=440, scale=1.5)
        except Exception as e:
            logger.error(f"Failed to generate models_rolling_rank_{mode}: {e}")

    logger.info("Models static images generation complete")
