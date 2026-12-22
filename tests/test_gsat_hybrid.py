"""Checks on the experimental C3S hybrid annual projection (src/gsat_hybrid.py).

Run: venv/bin/python -m pytest tests/test_gsat_hybrid.py
"""
import numpy as np
import pandas as pd
import pytest

from src import gsat_hybrid as gh


@pytest.fixture(scope="module")
def obs():
    return gh.load_obs()


@pytest.fixture(scope="module")
def ens():
    return gh.load_ensmean()


def test_inputs(obs, ens):
    assert abs(gh.KERNEL.sum() - 1) < 1e-12
    assert set(ens["centre"]) == set(gh.SYSTEMS)
    # complete months only, and a plausible recent level (deg C vs 1850-1900)
    assert 1.0 < obs["gsat"].dropna().iloc[-12:].mean() < 2.5
    # every system's lead-1 global mean warms over the hindcast (the check DWD failed)
    for c, d in ens[ens["lead"] == 1].groupby("centre"):
        y = d.groupby("Y")["t2m"].mean().loc[1993:2023]
        assert np.polyfit(y.index, y, 1)[0] * 10 > 0.15, c


def test_observed_year_is_day_weighted_mean(obs):
    v = obs["gsat"]["2024"]
    empty = pd.Series(dtype=float, index=pd.PeriodIndex(["2025-01"], freq="M"))
    assert abs(gh.annual_mean(obs, empty, 2024) - np.average(v, weights=v.index.days_in_month)) < 1e-12


def test_past_start_reproduces_hindcast_file(obs, ens):
    """A past start recomputed today matches the stored walk-forward hindcast, and beats
    nothing by construction: this guards against silent changes to inputs or code."""
    h = pd.read_csv(gh.HINDCAST_ERR_CSV, comment="#")
    row = h[(h["init"] == "2019-04") & (h["target_year"] == 2019)].iloc[0]
    init = pd.Period("2019-04", "M")
    paths = gh.monthly_paths(obs, gh.calibrate(ens, obs, 2019), init)
    val = np.mean([gh.annual_mean(obs, v, 2019) for k, v in paths.items() if k != "kernel"])
    assert abs(val - row["hybrid"]) < 0.005


def test_hindcast_skill_and_intervals():
    h = pd.read_csv(gh.HINDCAST_ERR_CSV, comment="#")
    rmse = lambda e: float(np.sqrt((e ** 2).mean()))
    for lo, hi in ((-3, 0), (1, 3), (4, 6), (7, 9), (10, 12)):
        w = h[(h["issue"] >= lo) & (h["issue"] <= hi)]
        assert rmse(w["err"]) < rmse(w["err_kernel"])
    sig = [gh.sigma_for(i) for i in range(-3, 13)]
    assert all(0 < s < 0.1 for s in sig) and sig[0] > sig[-1]
    z = h["err"] / h["issue"].map(gh.sigma_for)
    assert (z.abs() < 2).mean() > 0.9


def test_run_latest(obs, ens):
    out = gh.run(obs, ens)
    assert not out.empty
    assert (out["n_systems"] >= gh.MIN_SYSTEMS).all()
    assert ((out["lo"] <= out["hybrid"]) & (out["hybrid"] <= out["hi"])).all()
    assert out["hybrid"].between(1.0, 2.5).all()


def test_hidden_year_is_saved_but_not_shown():
    from src.dashboard import _hybrid_caption, _hybrid_projection
    assert 2027 in gh.HIDDEN_YEARS and gh.latest(2027) is not None
    assert gh.displayed(2027) is None
    assert _hybrid_projection(2027) is None and _hybrid_caption(2027) == []
    assert _hybrid_projection(2026) is not None and _hybrid_caption(2026)
