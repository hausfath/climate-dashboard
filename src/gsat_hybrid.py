"""Annual global temperature projection from C3S seasonal forecasts (experimental).

Hybrid of dynamical and statistical forecasts, shown on the dashboard as a shadow
line next to the regression projection. For a forecast started on the 1st of month m:

    annual = day-weighted mean( observed months,
                                calibrated C3S 2 m temperature for the months the
                                  system covers (6 leads),
                                kernel-model completion to December )

per system, then an equal-weight mean over systems.

- Calibration ("mos2"): per system, start month and lead, remove the hindcast drift, then
  regress the observed anomaly on the model anomaly and the observed anomaly of the month
  before the start (pooled over start months per lead). Trained on target months up to
  December of the previous year, so the table is frozen within a calendar year.
- Kernel model: quadratic trend + volcanic box response + Nino 3.4 through an
  exponential kernel (8-month mean lag), fitted from 1950 to the last observed month.
  The system's own calibrated Nino 3.4 forecast drives the ENSO term, extended beyond
  the last lead by a lag regression on its last value and the value six months earlier.
- Tail residual: the gap between the last dynamical months and the kernel model's
  structural forecast is carried forward on two timescales (12-month mean decaying with
  its one-year autocorrelation; the remainder as a monthly AR(1)).
- Interval: +/- 2 x RMSE of the walk-forward hindcast (2005-2025) at the same issue
  month, pooled over a 3-month window.

Method, hindcast skill and caveats: PROJECTION_METHODOLOGY.md. The functions here are
ports of the development code and reproduce its walk-forward annual values to 1e-4 deg C (checked 2026-12-21).
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
GSAT_DIR = DATA / "gsat_forecast"
ENSMEAN_CSV = GSAT_DIR / "c3s_ensmean.csv"          # hindcast + real-time ensemble means
NINO_LONG_CSV = GSAT_DIR / "nino34_long.csv"        # ERSSTv6 Nino 3.4, fixed 1991-2020 base
HINDCAST_ERR_CSV = GSAT_DIR / "hindcast_errors.csv" # walk-forward annual errors by issue month
FORECAST_CSV = GSAT_DIR / "forecast_history.csv"    # one row per issue x target year
ERA5_DAILY = DATA / "timeseries_era5_t2m_daily_global.csv"
ERSST5 = ROOT / "ENSO" / "data" / "observed" / "nino34_monthly_ersst.csv"
VOLC = DATA / "cmip" / "volcanic_erf_monthly.csv"

# Systems the calibration was fitted to. A centre that moves to a new system is dropped
# until its hindcast is added here and to c3s_ensmean.csv (PROJECTION_METHODOLOGY.md: why DWD,
# UKMO, JMA, BOM and the NMME models are not used).
SYSTEMS = {"ecmwf": "51", "meteo_france": "9", "cmcc": "4", "eccc": "5", "ncep": "2"}
MIN_SYSTEMS = 3
# Target years computed and saved to FORECAST_CSV but not shown on the dashboard or in its
# CSV download. 2027: held back because its El Nino conditions lie outside the hindcast;
# to be reviewed in early April 2027 (remove the year here to show it).
HIDDEN_YEARS = frozenset({2027})
MIN_TRAIN_YEARS = 12
MEAN_LAG, MAX_LAG, VOLC_TAU_M, FIT_START = 8.0, 36, 12.0, "1950-01"
_k = np.exp(-(np.arange(MAX_LAG + 1) + 0.5) / MEAN_LAG)
KERNEL = _k / _k.sum()

log = logging.getLogger(__name__)


# ---------------------------------------------------------------- observations
def trailing_base(s: pd.Series, n_years=30, min_years=15) -> pd.Series:
    """Anomaly from the same calendar month's mean over the previous n_years."""
    out = pd.Series(np.nan, index=s.index)
    for m in range(1, 13):
        v = s[s.index.month == m]
        out[v.index] = v - v.shift(1).rolling(n_years, min_periods=min_years).mean()
    return out


def era5_monthly(path: Path = ERA5_DAILY) -> pd.DataFrame:
    """Complete calendar months from the Climate Pulse daily file. Anomalies vs 1850-1900
    use the C3S day-by-day offset, the same basis as the dashboard's annual values."""
    d = pd.read_csv(path, comment="#", parse_dates=["date"])
    p = d["date"].dt.to_period("M")
    g = d.groupby(p).agg(gsat=("anom_1850_1900", "mean"), t2m_abs=("t2m", "mean"),
                         offset=("offset_1850_1900", "mean"), clim9120=("clim_1991_2020", "mean"),
                         n=("t2m", "count"))
    return g[g["n"] == g.index.days_in_month].drop(columns="n")


def nino34_long() -> pd.Series:
    """ERSSTv6 Nino 3.4 (fixed 1991-2020 base) extended with ERSSTv5 months not yet in the
    v6 file, offset-matched on the last 12 common months."""
    lo = pd.read_csv(NINO_LONG_CSV, comment="#")
    n34 = pd.Series(lo["n34"].to_numpy(),
                    index=pd.PeriodIndex.from_fields(year=lo["year"], month=lo["month"], freq="M")).dropna()
    v5 = pd.read_csv(ERSST5)
    v5.index = pd.PeriodIndex.from_fields(year=v5["year"], month=v5["month"], freq="M")
    common = n34.index.intersection(v5.index)[-12:]
    adj = (n34[common] - v5.loc[common, "nino34_anom"]).mean()
    return pd.concat([n34, v5.loc[v5.index > n34.index.max(), "nino34_anom"] + adj])


def load_obs(era5: pd.DataFrame | None = None) -> pd.DataFrame:
    obs = era5_monthly() if era5 is None else era5
    obs = obs.reindex(pd.period_range("1940-01", obs.index.max(), freq="M"))
    n34 = nino34_long()
    full = pd.period_range(n34.index.min(), obs.index.max(), freq="M")
    tb = trailing_base(n34.reindex(full))
    obs["n34_fixed"] = n34.reindex(obs.index)
    obs["n34"] = tb.reindex(obs.index)
    obs["n34_tb_minus_fixed"] = obs["n34"] - obs["n34_fixed"]
    v = pd.read_csv(VOLC, comment="#")
    v.index = pd.PeriodIndex.from_fields(year=v["year"], month=v["month"], freq="M")
    obs.attrs["n34_full"] = tb
    obs.attrs["volc_full"] = v["erf_volc"]
    return obs


# ---------------------------------------------------------------- kernel model
def _box(forcing: np.ndarray, tau=VOLC_TAU_M) -> np.ndarray:
    a = np.exp(-1.0 / tau)
    out, state = np.empty(len(forcing)), 0.0
    for i, f in enumerate(forcing):
        state = a * state + (1 - a) * f
        out[i] = state
    return out


def _volcanic(volc: pd.Series, T: pd.Period, H: int) -> pd.Series:
    """Box response through T+H; forcing after T relaxes to the quiescent level."""
    idx = pd.period_range(volc.index.min(), T + H, freq="M")
    f = volc.reindex(idx).ffill()
    past = f[:T]
    bg, last = past[-240:].quantile(0.9), past.iloc[-1]
    f[T + 1:] = bg + (last - bg) * np.exp(-np.arange(1, H + 1) / 12.0)
    return pd.Series(_box(f.to_numpy()), index=idx)


def _enso_x(n34: pd.Series, T: pd.Period, future: np.ndarray) -> pd.Series:
    s = n34[:T].dropna()
    if len(future):
        s = pd.concat([s, pd.Series(future, index=pd.period_range(T + 1, periods=len(future), freq="M"))])
    x = np.convolve(s.to_numpy(), KERNEL, mode="full")[: len(s)]
    x[:MAX_LAG] = np.nan
    return pd.Series(x, index=s.index)


def damped(n34: pd.Series, T: pd.Period, base: pd.Period, value: float, H: int) -> np.ndarray:
    """Seasonally varying damped persistence of Nino 3.4 from `value` at month `base`
    (through-origin lag regressions for base's calendar month, data <= T)."""
    s = n34[:T].dropna()
    s = s[s.index >= pd.Period("1950-01", "M")]
    same = s[s.index.month == base.month]
    out = np.empty(H)
    for h in range(1, H + 1):
        y = s.reindex(same.index + h)
        ok = y.notna().to_numpy()
        x0, y0 = same.to_numpy()[ok], y.to_numpy()[ok]
        out[h - 1] = (x0 @ y0) / (x0 @ x0) * value
    return out


def extend_enso(n34: pd.Series, T: pd.Period, model: np.ndarray, H: int) -> np.ndarray:
    """Nino 3.4 for the months after the last model lead: regression of n34(base+h) on
    n34(base) and n34(base-6), through the origin, for base's calendar month (data <= T).
    The second term separates a decaying event from a growing one; plain persistence from
    a spring month would carry a decaying El Nino into the next winter."""
    L = len(model)
    base = T + L
    hist = n34[:T].dropna()
    hist = hist[hist.index >= pd.Period("1950-01", "M")]
    full = pd.concat([hist, pd.Series(model, index=pd.period_range(T + 1, periods=L, freq="M"))])
    same = hist[hist.index.month == base.month]
    X = np.column_stack([same.to_numpy(), hist.reindex(same.index - 6).to_numpy()])
    x_now = np.array([full[base], full[base - 6]])
    out = np.empty(H - L)
    for h in range(1, H - L + 1):
        y = hist.reindex(same.index + h).to_numpy()
        ok = np.isfinite(y) & np.isfinite(X).all(1)
        b, *_ = np.linalg.lstsq(X[ok], y[ok], rcond=None)
        out[h - 1] = x_now @ b
    return out


def _design(idx, volc, x):
    t = (idx.year + (idx.month - 0.5) / 12.0).to_numpy() - 1990.0
    return np.column_stack([np.ones(len(idx)), t, t ** 2, volc.reindex(idx).to_numpy(), x.reindex(idx).to_numpy()])


def structural(obs: pd.DataFrame, T: pd.Period, H: int, path: np.ndarray):
    """Kernel-model forecast for T+1..T+H without residual persistence, the in-sample
    residuals, and the residual persistence parameters."""
    n34, volc_full = obs.attrs["n34_full"], obs.attrs["volc_full"]
    volc, x = _volcanic(volc_full, T, H), _enso_x(n34, T, np.asarray(path, float)[:H])
    tr = pd.period_range(FIT_START, T, freq="M")
    y = obs["gsat"].reindex(tr)
    X = _design(tr, volc, x)
    keep = y.notna().to_numpy() & np.isfinite(X).all(1)
    beta, *_ = np.linalg.lstsq(X[keep], y.to_numpy()[keep], rcond=None)
    r = (y.to_numpy() - X @ beta)
    r = r[np.isfinite(r)]
    s = (_design(pd.period_range(T + 1, periods=H, freq="M"), volc, x) @ beta) if H else np.array([])
    m12 = np.convolve(r, np.ones(12) / 12, mode="valid")
    fast = r[11:] - m12
    par = dict(phi=float(np.corrcoef(r[1:], r[:-1])[0, 1]),
               rho=float(np.clip(np.corrcoef(m12[12:], m12[:-12])[0, 1], 0, 0.99)),
               phi_f=float(np.clip(np.corrcoef(fast[1:], fast[:-1])[0, 1], 0, 0.99)))
    return s, r, par


def resid2(r_hist: np.ndarray, par: dict, k: np.ndarray) -> np.ndarray:
    """Two-timescale residual forecast k months past the end of r_hist."""
    slow = r_hist[-12:].mean()
    return slow * par["rho"] ** (k / 12.0) + (r_hist[-1] - slow) * par["phi_f"] ** k


# ---------------------------------------------------------------- calibration
def load_ensmean(path: Path = ENSMEAN_CSV) -> pd.DataFrame:
    c = pd.read_csv(path, comment="#", dtype={"system": str})
    c = c[[SYSTEMS.get(a) == b for a, b in zip(c["centre"], c["system"])]].dropna(subset=["t2m_glob"])
    c = c.drop_duplicates(["centre", "init", "lead"], keep="last")
    c["init"] = pd.PeriodIndex(c["init"], freq="M")
    c["valid"] = c["init"] + (c["lead"] - 1)
    c["T"] = c["init"] - 1
    c["sm"], c["Y"] = c["init"].dt.month, c["init"].dt.year
    return c.rename(columns={"t2m_glob": "t2m", "nino34_sst": "n34"})


def calibrate(c: pd.DataFrame, obs: pd.DataFrame, year: int) -> pd.DataFrame:
    """Calibrated GSAT anomaly (`fc`, deg C vs 1850-1900) and Nino 3.4 on the trailing
    base (`n34_fc`) for starts in `year`, trained on target months <= December year-1."""
    c = c.copy()
    c["obs_abs"] = obs["t2m_abs"].reindex(c["valid"]).to_numpy()
    c["obs_T_abs"] = obs["t2m_abs"].reindex(c["T"]).to_numpy()
    c["n34_obs_fixed"] = obs["n34_fixed"].reindex(c["valid"]).to_numpy()
    c["tb_shift"] = obs["n34_tb_minus_fixed"].reindex(c["valid"] - 12).to_numpy()
    cl = obs.dropna(subset=["clim9120"]).groupby(lambda p: p.month)[["clim9120", "offset"]].first()
    out = []
    for _, d in c.groupby("centre"):
        d = d.copy()
        test = d["Y"] == year
        train = (d["valid"] <= pd.Period(year=year - 1, month=12, freq="M")) \
            & d["obs_abs"].notna() & d["obs_T_abs"].notna()
        tr = d[train]
        if not test.any() or tr["Y"].nunique() < MIN_TRAIN_YEARS:
            continue
        key = ["sm", "lead"]
        clim = tr.groupby(key).agg(m=("t2m", "mean"), o=("obs_abs", "mean"), oT=("obs_T_abs", "mean"),
                                   mn=("n34", "mean"), on=("n34_obs_fixed", "mean"), ny=("Y", "nunique"))
        clim = clim[clim["ny"] >= MIN_TRAIN_YEARS]
        j = d[key].join(clim, on=key)
        mp, oTp, op = d["t2m"] - j["m"], d["obs_T_abs"] - j["oT"], d["obs_abs"] - j["o"]
        d["n34_fc"] = d["n34"] - j["mn"] + j["on"] + d["tb_shift"]
        d["fc_abs"] = np.nan
        for L in sorted(d["lead"].unique()):
            a = train & (d["lead"] == L) & mp.notna() & oTp.notna() & op.notna()
            if a.sum() < 5 * MIN_TRAIN_YEARS:
                continue
            beta, *_ = np.linalg.lstsq(np.column_stack([mp[a], oTp[a]]), op[a].to_numpy(), rcond=None)
            b = test & (d["lead"] == L)
            d.loc[b, "fc_abs"] = (j["o"] + beta[0] * mp + beta[1] * oTp)[b]
        out.append(d[test])
    if not out:
        return pd.DataFrame(columns=list(c.columns) + ["n34_fc", "fc_abs", "fc"])
    c = pd.concat(out)
    c["fc"] = c["fc_abs"] + (cl["offset"] - cl["clim9120"]).reindex(c["valid"].dt.month).to_numpy()
    return c


# ---------------------------------------------------------------- forecast
def monthly_paths(obs: pd.DataFrame, cal: pd.DataFrame, init: pd.Period, obs_through: pd.Period | None = None) -> dict:
    """Monthly forecasts to December (of next year for September-December starts) for the
    start `init`. If the start month itself has been observed (obs_through == init) it is
    used as an observation and the dynamical leads start at 2. Returns
    {name: Series indexed by month}: "kernel" (statistical only) and one per system."""
    T = init - 1
    off = 0
    if obs_through is not None and obs_through >= init:
        T, off = init, 1
    if np.isnan(obs["gsat"].get(T, np.nan)):
        raise ValueError(f"no observation for {T}")
    H = 13 - init.month + (12 if init.month >= 9 else 0) - off
    months = pd.period_range(T + 1, periods=H, freq="M")
    if H == 0:
        return {}
    hh = np.arange(1, H + 1)
    n34 = obs.attrs["n34_full"]
    p0 = damped(n34, T, T, n34[:T].dropna().iloc[-1], H)
    s0, r, par = structural(obs, T, H, p0)
    out = {"kernel": pd.Series(s0 + resid2(r, par, hh), index=months)}
    for centre, d in cal[cal["init"] == init].groupby("centre"):
        d = d.sort_values("lead")
        if d["fc"].isna().any() or not np.array_equal(d["lead"].to_numpy(), np.arange(1, len(d) + 1)):
            log.info("gsat hybrid: %s %s has uncalibrated or missing leads, skipped", centre, init)
            continue
        L = min(len(d) - off, H)
        dyn, nf = d["fc"].to_numpy()[off:off + L], d["n34_fc"].to_numpy()[off:off + L]
        path = p0
        if np.isfinite(nf).all():
            path = nf if L == H else np.concatenate([nf, extend_enso(n34, T, nf, H)])
        s, _, _ = structural(obs, T, H, path)
        if L < H:
            k = np.arange(1, H - L + 1)
            v = np.concatenate([dyn, s[L:] + resid2(np.concatenate([r[-12:], dyn - s[:L]]), par, k)])
        else:
            v = dyn
        out[centre] = pd.Series(v, index=months)
    return out


def annual_mean(obs: pd.DataFrame, fc: pd.Series, year: int, day_weighted=True) -> float:
    months = pd.period_range(f"{year}-01", f"{year}-12", freq="M")
    v = obs["gsat"].reindex(months).where(months < fc.index.min(), fc.reindex(months))
    if v.isna().any():
        return np.nan
    w = months.days_in_month if day_weighted else np.ones(12)
    return float(np.average(v.to_numpy(), weights=w))


def sigma_for(issue: int, path: Path = HINDCAST_ERR_CSV) -> float:
    """RMSE of the walk-forward hindcast at this issue month (window of +/- 1 month).
    issue = start month for the current year, start month - 12 for the year ahead; a start
    month already observed counts as the next issue."""
    e = pd.read_csv(path, comment="#")
    w = e[(e["issue"] >= issue - 1) & (e["issue"] <= issue + 1)]
    return float(np.sqrt((w["err"] ** 2).mean())) if len(w) else np.nan


def run(obs: pd.DataFrame | None = None, ens: pd.DataFrame | None = None,
        init: pd.Period | None = None) -> pd.DataFrame:
    """Projection rows for the latest (or given) start: one per target year."""
    obs = load_obs() if obs is None else obs
    ens = load_ensmean() if ens is None else ens
    last_obs = obs["gsat"].dropna().index.max()
    if init is None:
        init = min(ens["init"].max(), last_obs + 1)
    obs_through = min(last_obs, init)
    cal = calibrate(ens, obs, init.year)
    paths = monthly_paths(obs, cal, init, obs_through)
    systems = [k for k in paths if k != "kernel"]
    rows = []
    for year in ([init.year] if init.month < 9 else [init.year, init.year + 1]):
        if pd.Period(f"{year}-12", "M") <= obs_through:
            continue
        per = {k: annual_mean(obs, v, year) for k, v in paths.items()}
        vals = [per[k] for k in systems if np.isfinite(per[k])]
        if len(vals) < MIN_SYSTEMS:
            log.warning("gsat hybrid: only %d systems for %s, no projection", len(vals), init)
            continue
        issue = (init.year - year) * 12 + init.month + (1 if obs_through >= init else 0)
        sig = 0.0 if issue > 12 else sigma_for(issue)
        fc = float(np.mean(vals))
        rows.append(dict(run_date=pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d"), init=str(init),
                         obs_through=str(obs_through), target_year=year, issue=issue,
                         hybrid=fc, sigma=sig, lo=fc - 2 * sig, hi=fc + 2 * sig, n_systems=len(vals),
                         kernel=per["kernel"], **{f"sys_{k}": per[k] for k in systems}))
    return pd.DataFrame(rows)


def update(save: bool = True) -> pd.DataFrame:
    """Compute the projection for the latest start and append it to the history file
    (one row per start x last observed month x target year)."""
    new = run()
    if new.empty or not save:
        return new
    key = ["init", "obs_through", "target_year"]
    if FORECAST_CSV.exists():
        old = pd.read_csv(FORECAST_CSV)
        new = pd.concat([old, new], ignore_index=True).drop_duplicates(key, keep="last")
    new.sort_values(key).to_csv(FORECAST_CSV, index=False, float_format="%.4f")
    return new


def latest(year: int) -> dict | None:
    """Most recent projection for `year` from the history file, or None."""
    if not FORECAST_CSV.exists():
        return None
    h = pd.read_csv(FORECAST_CSV)
    h = h[h["target_year"] == year]
    return None if h.empty else h.sort_values(["init", "obs_through"]).iloc[-1].to_dict()


def displayed(year: int) -> dict | None:
    """`latest`, or None for a target year held back from display."""
    return None if int(year) in HIDDEN_YEARS else latest(int(year))


def build_hindcast_errors(first_year: int = 2005, save: bool = True) -> pd.DataFrame:
    """Walk-forward hindcast of the operational configuration: for every start from
    `first_year`, the projection made with data and calibration available at the time,
    and its error. Rerun once a year (after December is final) to refresh the intervals."""
    obs, ens = load_obs(), load_ensmean()
    last = obs["gsat"].dropna().index.max()
    rows = []
    for init in pd.period_range(f"{first_year}-01", last, freq="M"):
        cal = calibrate(ens, obs, init.year)
        paths = monthly_paths(obs, cal, init)
        for year in ([init.year] if init.month < 9 else [init.year, init.year + 1]):
            if pd.Period(f"{year}-12", "M") > last:
                continue
            vals = [annual_mean(obs, v, year) for k, v in paths.items() if k != "kernel"]
            vals = [v for v in vals if np.isfinite(v)]
            if len(vals) < MIN_SYSTEMS:
                continue
            truth = annual_mean(obs, pd.Series(dtype=float, index=pd.PeriodIndex([last + 1], freq="M")), year)
            kern = annual_mean(obs, paths["kernel"], year)
            rows.append(dict(init=str(init), target_year=year, issue=(init.year - year) * 12 + init.month,
                             n_systems=len(vals), hybrid=np.mean(vals), kernel=kern, obs=truth,
                             err=np.mean(vals) - truth, err_kernel=kern - truth))
    out = pd.DataFrame(rows)
    if save:
        with open(HINDCAST_ERR_CSV, "w") as f:
            f.write("# Walk-forward hindcast of src/gsat_hybrid.py (annual means, deg C vs 1850-1900).\n"
                    "# issue = start month (current year) or start month - 12 (year ahead).\n")
            out.to_csv(f, index=False, float_format="%.4f")
    return out
