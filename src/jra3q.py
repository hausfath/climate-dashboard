"""JRA-3Q global-mean 2 m air temperature, computed the way JMA computes it.

Ported from the AR7 GMST ensemble repo (src/gmst_merge/jra3q_gdex.py), where
the monthly series is validated against Kosaka et al. (2024, J. Meteor. Soc.
Japan 102, 49-109, doi:10.2151/jmsj.2024-004, Sect. 9.1 and Fig. 17): JMA
computes the global mean from the analysis field over land and the background
(first-guess) field over the ocean, because the ocean analysis is pulled
toward biased ship air-temperature observations.

Inputs are the JRA-3Q 1.25 deg monthly statistics on NSF NCAR GDEX (dataset
d640002, doi:10.5065/PH0D-MH18; CC BY-NC-SA 4.0), read over the open OSDF
federation with no login, one ~130 KB netCDF per stream per month:

  anl_surf125   tmp2m-hgt-an-ll125-mn   2 m temperature, analysis
  fcst_surf125  tmp2m-hgt-fc-ll125-mn   2 m temperature, background (forecast)

plus the fractional land mask from d640000. Each month is the
cos(latitude)-weighted mean of

  mix = f * analysis + (1 - f) * background,   f = land fraction (0..1).

A month is added only when BOTH streams are posted (the analysis file usually
appears a day or more before the background file).

The monthly history (absolute K) lives in data/cmip/jra3q_global_monthly.csv
and is extended in place by the daily update.
"""
from __future__ import annotations

import calendar
import logging
import tempfile
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import requests

logger = logging.getLogger(__name__)

OSDF = "https://osdf-director.osg-htc.org/ncar/gdex"
STREAMS = {  # key: (GDEX product dir, variable, end hour in filename)
    "an": ("anl_surf125", "tmp2m-hgt-an-ll125-mn", "18"),
    "fc": ("fcst_surf125", "tmp2m-hgt-fc-ll125-mn", "23"),
}
LAND_URL = (f"{OSDF}/d640000/ll125_land/194709/"
            "jra3q.ll125_land.2_0_0.land-sfc-cn-ll125.1947090100_1947090100.nc")
LAND_VAR = "land-sfc-cn-ll125"

HISTORY_CSV = (Path(__file__).parent.parent / "data" / "cmip"
               / "jra3q_global_monthly.csv")
COLUMNS = ["year", "month", "an_K", "fc_K", "mix_K"]
CLIM_YEARS = (1981, 2010)
FIRST_FULL_YEAR = 1948   # history starts Sep 1947

HEADER = (
    "# JRA-3Q monthly global-mean 2 m air temperature (absolute K), cos(lat)-weighted,\n"
    "# 1.25 deg monthly statistics from NSF NCAR GDEX d640002 (doi:10.5065/PH0D-MH18),\n"
    "# Japan Meteorological Agency; licence CC BY-NC-SA 4.0.\n"
    "# an_K: analysis everywhere; fc_K: background everywhere;\n"
    "# mix_K: land fraction * analysis + (1 - land fraction) * background (JMA method,\n"
    "#        Kosaka et al. 2024, JMSJ 102, Sect. 9.1 and Fig. 17, doi:10.2151/jmsj.2024-004).\n"
)


def month_url(stream: str, year: int, month: int) -> str:
    prod, var, hh = STREAMS[stream]
    last = calendar.monthrange(year, month)[1]
    fn = (f"jra3q-ms-mn.{prod}.0_0_0.{var}."
          f"{year}{month:02d}0100_{year}{month:02d}{last:02d}{hh}.nc")
    return f"{OSDF}/d640002/{prod}/{year}{month:02d}/{fn}"


def download(url: str, dest: Path, session=None, timeout=60, retries=3) -> bool:
    """Fetch ``url`` to ``dest``. Returns False on 404 (month not yet published)."""
    s = session or requests
    last_exc = None
    for attempt in range(retries):
        try:
            with s.get(url, stream=True, timeout=timeout, allow_redirects=True) as r:
                if r.status_code == 404:
                    return False
                r.raise_for_status()
                tmp = dest.with_suffix(dest.suffix + ".part")
                with open(tmp, "wb") as fh:
                    for chunk in r.iter_content(1 << 16):
                        fh.write(chunk)
                tmp.replace(dest)
                return True
        except requests.RequestException as exc:  # retry transient failures
            last_exc = exc
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"JRA-3Q GDEX download failed after {retries} tries: {url}") from last_exc


def _read(path: Path, var: str):
    import xarray as xr
    with xr.open_dataset(path) as ds:
        return (ds[var].values.squeeze().astype(np.float64),
                ds["lat"].values.astype(np.float64))


def land_fraction(session=None):
    """(land fraction f[lat, lon], lat) from the d640000 mask."""
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "land.nc"
        if not download(LAND_URL, p, session=session):
            raise RuntimeError(f"JRA-3Q land mask not found: {LAND_URL}")
        f, lat = _read(p, LAND_VAR)
    if not (np.isfinite(f).all() and f.min() >= 0 and f.max() <= 1):
        raise ValueError("JRA-3Q land fraction outside [0, 1]")
    return f, lat


def global_means(an_path: Path, fc_path: Path, f: np.ndarray, lat: np.ndarray) -> dict:
    """cos-lat weighted global means (K) of analysis, background and the JMA mix."""
    an, lat_a = _read(an_path, STREAMS["an"][1])
    fc, lat_f = _read(fc_path, STREAMS["fc"][1])
    if not (np.allclose(lat_a, lat) and np.allclose(lat_f, lat)
            and an.shape == fc.shape == f.shape):
        raise ValueError("JRA-3Q grid mismatch between land mask and monthly fields")
    w = np.broadcast_to(np.cos(np.deg2rad(lat))[:, None], f.shape)

    def gm(a):
        if not np.isfinite(a).all():
            raise ValueError("unexpected non-finite JRA-3Q 2 m temperature")
        return float((a * w).sum() / w.sum())

    return {"an_K": gm(an), "fc_K": gm(fc), "mix_K": gm(f * an + (1.0 - f) * fc)}


def next_month(y: int, m: int):
    return (y + 1, 1) if m == 12 else (y, m + 1)


def last_complete_month(today: date | None = None):
    today = today or date.today()
    return (today.year - 1, 12) if today.month == 1 else (today.year, today.month - 1)


def load_history(path: Path = HISTORY_CSV) -> pd.DataFrame:
    df = pd.read_csv(path, comment="#")
    if list(df.columns) != COLUMNS:
        raise ValueError(f"{path}: expected columns {COLUMNS}, got {list(df.columns)}")
    return df


def write_history(df: pd.DataFrame, path: Path = HISTORY_CSV) -> None:
    with open(path, "w") as fh:
        fh.write(HEADER)
        df[COLUMNS].to_csv(fh, index=False, float_format="%.5f")


def extend_live(hist: pd.DataFrame, through: tuple[int, int] | None = None,
                session=None) -> pd.DataFrame:
    """Append months after the history's last month, up to ``through``, from GDEX.

    Stops at the first month for which either stream is not yet published.
    The land mask is only fetched once a new month is actually available.
    """
    through = through or last_complete_month()
    y, m = next_month(int(hist["year"].iloc[-1]), int(hist["month"].iloc[-1]))
    rows, land = [], None
    while (y, m) <= through:
        with tempfile.TemporaryDirectory() as td:
            paths = {k: Path(td) / f"{k}.nc" for k in STREAMS}
            if not all(download(month_url(k, y, m), p, session=session)
                       for k, p in paths.items()):
                break
            if land is None:
                land = land_fraction(session=session)
            rows.append({"year": y, "month": m,
                         **global_means(paths["an"], paths["fc"], *land)})
        y, m = next_month(y, m)
    if rows:
        new = pd.DataFrame(rows)[COLUMNS]
        # A new month more than 1.5 K from the same month a year earlier is
        # almost certainly a bad file rather than climate.
        prev = hist.set_index(["year", "month"])["mix_K"]
        for r in rows:
            ref = prev.get((r["year"] - 1, r["month"]))
            if ref is not None and abs(r["mix_K"] - ref) > 1.5:
                raise ValueError(f"JRA-3Q {r['year']}-{r['month']:02d} global mean "
                                 f"{r['mix_K']:.2f} K is implausible (prior year {ref:.2f} K)")
        hist = pd.concat([hist, new], ignore_index=True)
    return hist


def monthly_anomalies(df: pd.DataFrame, col: str = "mix_K", clim=CLIM_YEARS) -> pd.Series:
    """Anomaly vs the per-calendar-month climatology over ``clim`` (inclusive)."""
    sel = df["year"].between(*clim)
    c = df.loc[sel].groupby("month")[col].mean()
    if len(c) != 12 or df.loc[sel].groupby("month").size().min() != clim[1] - clim[0] + 1:
        raise ValueError(f"incomplete {clim[0]}-{clim[1]} climatology for JRA-3Q")
    return df[col] - df["month"].map(c)


def import_jra3q(update: bool = True, path: Path = HISTORY_CSV) -> pd.DataFrame:
    """Monthly JRA-3Q anomalies vs its own 1981-2010 monthly climatology.

    Returns columns year, month, jra3q (1948 onward). With ``update`` the
    history file is first extended from GDEX; if GDEX is unreachable the
    stored history is used as is.
    """
    hist = load_history(path)
    if update:
        try:
            ext = extend_live(hist)
            if len(ext) > len(hist):
                write_history(ext, path)
                logger.info("JRA-3Q extended through %d-%02d",
                            ext["year"].iloc[-1], ext["month"].iloc[-1])
            hist = ext
        except Exception as e:
            logger.warning(f"JRA-3Q update from GDEX failed, using stored history: {e}")
    out = hist[["year", "month"]].copy()
    out["jra3q"] = monthly_anomalies(hist)
    return out[out["year"] >= FIRST_FULL_YEAR].reset_index(drop=True)
