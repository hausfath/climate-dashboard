"""Real-time C3S seasonal forecasts of global-mean 2 m temperature and Nino 3.4 SST.

Appends the newest start month of each system in gsat_hybrid.SYSTEMS to
data/gsat_forecast/c3s_ensmean.csv (ensemble means, deg C, lead 1 = start month).
Each download is reduced to area means and deleted. C3S publishes around the 10th
of the month at 12 UTC; before that the constraints query reports the month as missing
and nothing is requested.

Generated using Copernicus Climate Change Service information.
"""
from __future__ import annotations

import logging
import os
import re
import tempfile
import time
import zipfile
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import xarray as xr

from src.gsat_hybrid import ENSMEAN_CSV, SYSTEMS

DATASET = "seasonal-monthly-single-levels"
VARIABLES = ["2m_temperature", "sea_surface_temperature"]
LEADS = [str(i) for i in range(1, 7)]
TIMEOUT_SEC = 900        # per request; real-time requests normally take seconds, a stuck one can wait hours
BUDGET_SEC = 2700        # whole update; systems not reached are picked up by the next cron run
log = logging.getLogger(__name__)


def _api() -> tuple[str, dict]:
    url = os.environ.get("CDS_API_URL") or "https://cds.climate.copernicus.eu/api"
    key = os.environ.get("CDS_API_KEY", "")
    rc = Path.home() / ".cdsapirc"
    if not key and rc.exists():
        txt = rc.read_text()
        key = re.search(r"key:\s*(\S+)", txt).group(1)
        m = re.search(r"url:\s*(\S+)", txt)
        url = m.group(1) if m else url
    if not key:
        raise RuntimeError("no CDS API key (CDS_API_KEY or ~/.cdsapirc)")
    return url.rstrip("/") + "/retrieve/v1", {"PRIVATE-TOKEN": key}


def available(centre: str, system: str, year: int, month: int) -> list[str]:
    """Product types CDS lists for this start ([] if not published yet)."""
    base, h = _api()
    r = requests.post(f"{base}/processes/{DATASET}/constraints", headers=h, timeout=120,
                      json={"inputs": {"originating_centre": [centre], "system": [system],
                                       "variable": ["2m_temperature"], "year": [str(year)],
                                       "month": [f"{month:02d}"]}})
    r.raise_for_status()
    return r.json().get("product_type", [])


def _retrieve(request: dict, target: Path, timeout_sec: float = TIMEOUT_SEC) -> None:
    """Submit, poll, download. The job is cancelled server-side on timeout so it does not
    sit in the per-dataset queue (same reasoning as the ENSO C3S fetcher)."""
    base, h = _api()
    r = requests.post(f"{base}/processes/{DATASET}/execution", headers=h, json={"inputs": request}, timeout=60)
    r.raise_for_status()
    job, status = r.json()["jobID"], r.json().get("status", "accepted")
    deadline = time.monotonic() + timeout_sec
    while status in ("accepted", "running"):
        if time.monotonic() >= deadline:
            requests.delete(f"{base}/jobs/{job}", headers=h, timeout=30)
            raise TimeoutError(f"CDS job {job} exceeded {timeout_sec:.0f}s and was cancelled")
        time.sleep(10)
        try:
            status = requests.get(f"{base}/jobs/{job}", headers=h, timeout=30).json().get("status")
        except (requests.ConnectionError, requests.Timeout, ValueError) as e:
            log.info("CDS poll for job %s failed (%s); retrying", job, type(e).__name__)
    res = requests.get(f"{base}/jobs/{job}/results", headers=h, timeout=60)
    if status != "successful":
        raise RuntimeError(f"CDS job {job} {status}: {res.text[:300]}")
    href = res.json()["asset"]["value"]["href"]
    for attempt in range(3):
        try:
            with requests.get(href, headers=h, stream=True, timeout=120) as dl:
                dl.raise_for_status()
                with open(target, "wb") as f:
                    for chunk in dl.iter_content(1 << 20):
                        f.write(chunk)
            return
        except (requests.ConnectionError, requests.Timeout) as e:
            if attempt == 2:
                raise
            log.info("CDS download for job %s failed (%s); retrying", job, type(e).__name__)
            time.sleep(15)


def _wmean(da: xr.DataArray, lat0=-90.0, lat1=90.0, lon0=None, lon1=None) -> xr.DataArray:
    lat = da["latitude"]
    sub = da.where((lat >= lat0) & (lat <= lat1), drop=True)
    if lon0 is not None:
        lon = sub["longitude"] % 360
        sub = sub.where((lon >= lon0) & (lon <= lon1), drop=True)
    return sub.weighted(np.cos(np.deg2rad(sub["latitude"]))).mean(["latitude", "longitude"], skipna=True)


def _pick(dss: list[xr.Dataset], names) -> xr.DataArray:
    ren = {"lat": "latitude", "lon": "longitude", "leadtime_month": "forecastMonth",
           "indexing_time": "forecast_reference_time", "time": "forecast_reference_time"}
    for ds in dss:
        for k in ds.data_vars:
            if k in names and ds[k].ndim >= 3:
                v = ds[k]
                return v.rename({a: b for a, b in ren.items() if a in v.dims and b not in v.dims})
    raise KeyError(f"none of {names} in CDS result")


def reduce(path: Path) -> pd.DataFrame:
    """Ensemble-mean global 2 m temperature and Nino 3.4 SST (deg C) by lead."""
    if zipfile.is_zipfile(path):
        d = path.with_suffix(".unz")
        with zipfile.ZipFile(path) as z:
            z.extractall(d)
        dss = [xr.open_dataset(f) for f in sorted(d.rglob("*.nc"))]
    else:
        dss = [xr.open_dataset(path)]
    t2m, sst = _pick(dss, ("t2m", "2t")), _pick(dss, ("sst", "tos"))
    n = int(t2m.sizes.get("number", 1))
    out = xr.Dataset({"t2m_glob": _wmean(t2m), "nino34_sst": _wmean(sst, -5, 5, 190, 240)})
    if "number" in out.dims:                      # member files: mean of the member means
        out = out.mean("number")
    df = out.to_dataframe().reset_index().rename(columns={"forecastMonth": "lead"})
    df[["t2m_glob", "nino34_sst"]] -= 273.15
    df["n_members"] = n
    return df[["lead", "n_members", "t2m_glob", "nino34_sst"]].sort_values("lead")


def fetch_start(centre: str, system: str, year: int, month: int,
                timeout_sec: float = TIMEOUT_SEC) -> pd.DataFrame | None:
    products = available(centre, system, year, month)
    if not products:
        return None
    # Members, averaged here, as in the hindcast. The much smaller "ensemble_mean" product is
    # not equivalent: for NCEP it averages only the first 52 of 120 members (checked on the
    # 2026-12 start; 0.08 C warmer at lead 1). For ECMWF the two agree.
    product = "monthly_mean"
    with tempfile.TemporaryDirectory() as tmp:
        nc = Path(tmp) / f"{centre}_{year}{month:02d}.nc"
        _retrieve(dict(originating_centre=centre, system=system, variable=VARIABLES,
                       product_type=[product], year=[str(year)], month=[f"{month:02d}"],
                       leadtime_month=LEADS, data_format="netcdf"), nc, timeout_sec)
        df = reduce(nc)
    df.insert(0, "init", f"{year}-{month:02d}")
    df.insert(0, "system", system)
    df.insert(0, "centre", centre)
    return df


def update(today: date | None = None) -> list[str]:
    """Fetch this month's start for every system that has it and is not on file yet.
    Returns the centres added. Failures are logged and skipped."""
    today = today or date.today()
    init = f"{today.year}-{today.month:02d}"
    have = pd.read_csv(ENSMEAN_CSV, comment="#", dtype={"system": str})
    have = set(zip(have["centre"], have["system"], have["init"]))
    added = []
    deadline = time.monotonic() + BUDGET_SEC
    # one request at a time: CDS rejects a second queued request for this dataset
    for centre, system in SYSTEMS.items():
        if (centre, system, init) in have:
            continue
        left = deadline - time.monotonic()
        if left < 60:
            log.warning("C3S GSAT: time budget used up, %s left for the next run", centre)
            continue
        try:
            df = fetch_start(centre, system, today.year, today.month, min(TIMEOUT_SEC, left))
        except Exception as e:  # noqa: BLE001 - CDS raises many types; never break the cron
            log.warning("C3S GSAT %s %s: %s", centre, init, e)
            continue
        if df is None:
            log.info("C3S GSAT %s s%s %s not published yet", centre, system, init)
            continue
        df[["centre", "system", "init", "lead", "n_members", "t2m_glob", "nino34_sst"]].to_csv(
            ENSMEAN_CSV, mode="a", header=False, index=False, float_format="%.4f")
        added.append(centre)
        log.info("C3S GSAT %s s%s %s added (%d members)", centre, system, init, int(df["n_members"].iloc[0]))
    return added
