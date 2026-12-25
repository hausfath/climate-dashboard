"""ENSO Forecast Plotly visualizations for the Climate Dashboard."""

import logging
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go

logger = logging.getLogger(__name__)

# Add ENSO project root to path so we can import enso_forecast modules
_ENSO_ROOT = Path(__file__).resolve().parent.parent / "ENSO"
if str(_ENSO_ROOT) not in sys.path:
    sys.path.insert(0, str(_ENSO_ROOT))

from enso_forecast.normalize import load_all_forecasts, get_ensemble_means
from enso_forecast.fetchers.observed import get_recent_observed
from enso_forecast.config import OBSERVED_DIR
from enso_forecast.visualize import (
    _build_mega_df,
    _get_forecast_only,
    _weighted_quantile,
    _target_month_to_date,
    MEGA_COLORS,
    MEGA_PLUME_DROP,
)

# Import theme helper from dashboard
from src.dashboard import get_theme


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_enso_forecast_data():
    """Load forecast, observed, and ONI data.

    Returns (forecast_df, obs_df, oni_df).
    """
    try:
        forecast_df = load_all_forecasts(sources=["CFS", "NMME", "C3S", "CanSIPS", "SINTEX-F"])
    except Exception as e:
        logger.error(f"Failed to load ENSO forecasts: {e}")
        forecast_df = pd.DataFrame()

    try:
        obs_df = get_recent_observed(n_months=24)
    except Exception as e:
        logger.error(f"Failed to load observed Nino3.4: {e}")
        obs_df = pd.DataFrame()

    oni_path = OBSERVED_DIR / "oni.csv"
    if oni_path.exists():
        oni_df = pd.read_csv(oni_path)
        oni_df["date"] = pd.to_datetime(oni_df["date"])
    else:
        oni_df = pd.DataFrame()

    return forecast_df, obs_df, oni_df


def load_full_observed(start_year=1990):
    """Load the full observed Niño 3.4 record with RONI columns merged in."""
    obs_path = OBSERVED_DIR / "nino34_monthly.csv"
    if not obs_path.exists():
        return pd.DataFrame()
    df = pd.read_csv(obs_path)
    df["date"] = pd.to_datetime(df["date"])
    df = df[df["date"] >= f"{start_year}-01-01"].sort_values("date").reset_index(drop=True)
    from enso_forecast.normalize import merge_observed_with_roni
    return merge_observed_with_roni(df)


# ---------------------------------------------------------------------------
# Index-mode helpers (ONI vs RONI)
# ---------------------------------------------------------------------------

INDEX_MODES = ("oni", "roni")


def _index_meta(index_mode: str) -> dict:
    """Return label/column metadata for ONI vs RONI display modes."""
    if index_mode == "roni":
        return {
            "col": "roni_anom",
            "y_label": "Niño 3.4 minus tropical mean (RONI, \u00b0C)",
            "short": "RONI",
            "long": "Niño 3.4 Relative SST Anomaly (RONI)",
        }
    return {
        "col": "nino34_anom",
        "y_label": "Niño 3.4 SST Anomaly (\u00b0C)",
        "short": "Niño 3.4",
        "long": "Niño 3.4 SST Anomaly (ONI)",
    }


def _swap_to_nino34(df: pd.DataFrame, source_col: str) -> pd.DataFrame:
    """Return a copy of ``df`` with ``source_col`` renamed to ``nino34_anom``.

    Lets downstream plotting code reference a single column name regardless
    of whether the active index is ONI or RONI. If ``source_col`` is missing
    or all-NaN, returns the df unchanged so the caller can fall back.
    """
    if df is None or df.empty:
        return df
    if source_col == "nino34_anom":
        return df
    if source_col not in df.columns:
        return df
    out = df.copy()
    if "nino34_anom" in out.columns:
        out = out.drop(columns=["nino34_anom"])
    out = out.rename(columns={source_col: "nino34_anom"})
    return out


# ---------------------------------------------------------------------------
# Combined ENSO DataFrame (for annual prediction model)
# ---------------------------------------------------------------------------

def build_enso_combined(oni_df, forecast_df, obs_df=None, index_mode="oni"):
    """Build a combined observed + forecast ENSO DataFrame.

    Returns DataFrame with columns: date, year, month, <value>, is_forecast
    where <value> is ``oni`` for index_mode="oni" or ``roni`` for "roni".
    Observed data comes from NOAA's seasonal ONI / monthly Niño 3.4 (for
    ONI mode) or directly from ``obs_df.roni_anom`` (for RONI mode, which
    already merges NOAA's monthly rNINO3.4 with the seasonal RONI as
    fallback in ``merge_observed_with_roni``). Forecast portion uses the
    multi-model weighted median across the combined ensemble plume.
    """
    fc_value_col = "roni_anom" if index_mode == "roni" else "nino34_anom"
    out_col = "roni" if index_mode == "roni" else "oni"

    rows = []
    obs_dates = set()

    if index_mode == "oni":
        # Observed from NOAA's published ONI (3-month running mean)
        if not oni_df.empty and "oni" in oni_df.columns:
            for _, r in oni_df.iterrows():
                rows.append({
                    "date": r["date"],
                    "year": int(r["year"]),
                    "month": int(r["month"]),
                    out_col: r["oni"],
                    "is_forecast": False,
                })
                obs_dates.add(str(pd.Timestamp(r["date"]).to_period("M")))

        # Fill in any months with observed monthly Niño 3.4 not yet
        # covered by ONI (the seasonal ONI publication usually lags
        # monthly Niño 3.4 by 1-2 months).
        if obs_df is not None and not obs_df.empty and "nino34_anom" in obs_df.columns:
            for _, r in obs_df.iterrows():
                period = str(pd.Timestamp(r["date"]).to_period("M"))
                if period not in obs_dates:
                    rows.append({
                        "date": pd.Timestamp(r["date"]),
                        "year": int(r["year"]),
                        "month": int(r["month"]),
                        out_col: r["nino34_anom"],
                        "is_forecast": False,
                    })
                    obs_dates.add(period)
    else:
        # RONI mode: ``obs_df.roni_anom`` already merges monthly rNINO3.4
        # (preferred) with seasonal NOAA RONI (fallback for older months
        # — see ``merge_observed_with_roni``), so it's the single source
        # of truth for observed RONI.
        if obs_df is not None and not obs_df.empty and "roni_anom" in obs_df.columns:
            roni_obs = obs_df.dropna(subset=["roni_anom"]).sort_values("date")
            for _, r in roni_obs.iterrows():
                period = str(pd.Timestamp(r["date"]).to_period("M"))
                rows.append({
                    "date": pd.Timestamp(r["date"]),
                    "year": int(r["year"]),
                    "month": int(r["month"]),
                    out_col: r["roni_anom"],
                    "is_forecast": False,
                })
                obs_dates.add(period)

    # Forecast portion: multi-model weighted median (deduplicated)
    if not forecast_df.empty:
        try:
            forecast_only = _get_forecast_only(forecast_df)
            mega = _build_mega_df(forecast_only)
            members = mega[mega["member_id"] != "mean"].copy()
            if not members.empty and fc_value_col in members.columns:
                members = members.dropna(subset=[fc_value_col])
                # Only include months with ≥4 models reporting
                models_per_month = members.groupby("target_month")["model"].nunique()
                valid_months = models_per_month[models_per_month >= 4].index
                members = members[members["target_month"].isin(valid_months)]

                mm = _multimodel_weighted_median(members, value_col=fc_value_col)
                mm["date"] = mm["target_month"].apply(_target_month_to_date)
                mm = mm.sort_values("date")

                for _, r in mm.iterrows():
                    period = str(r["date"].to_period("M"))
                    if period not in obs_dates:
                        rows.append({
                            "date": r["date"],
                            "year": r["date"].year,
                            "month": r["date"].month,
                            out_col: r[fc_value_col],
                            "is_forecast": True,
                        })
        except Exception as e:
            logger.warning(f"Error building forecast portion of ENSO combined: {e}")

    if not rows:
        return pd.DataFrame(columns=["date", "year", "month", out_col, "is_forecast"])

    result = pd.DataFrame(rows)
    result["date"] = pd.to_datetime(result["date"])
    result = result.sort_values("date").reset_index(drop=True)

    # Interpolate gaps between observed and forecast (e.g. Feb 2026
    # between observed Jan and forecast Mar).  Only fill gaps where
    # one side is observed and the other is forecast — this avoids
    # spurious interpolation past the end of the forecast period.
    filled = []
    for i in range(len(result)):
        filled.append(result.iloc[i].to_dict())
        if i < len(result) - 1:
            cur = result.iloc[i]
            nxt = result.iloc[i + 1]
            # Only interpolate across the observed→forecast boundary
            if not (cur["is_forecast"] == False and nxt["is_forecast"] == True):
                continue
            cur_period = cur["date"].to_period("M")
            nxt_period = nxt["date"].to_period("M")
            gap = (nxt_period - cur_period).n  # months between
            if gap > 1:
                for g in range(1, gap):
                    mid_period = cur_period + g
                    frac = g / gap
                    filled.append({
                        "date": mid_period.to_timestamp(),
                        "year": mid_period.year,
                        "month": mid_period.month,
                        out_col: cur[out_col] + frac * (nxt[out_col] - cur[out_col]),
                        "is_forecast": True,
                    })
    if len(filled) > len(result):
        result = pd.DataFrame(filled)
        result["date"] = pd.to_datetime(result["date"])
        result = result.sort_values("date").reset_index(drop=True)

    return result


# ---------------------------------------------------------------------------
# Card computation
# ---------------------------------------------------------------------------

def compute_enso_cards(forecast_df, oni_df, obs_df=None, index_mode="oni"):
    """Compute summary card values from forecast, ONI, and observed data.

    Returns dict with keys: current_state, update_date, max_change_str,
    max_change_range.
    """
    cards = {
        "current_state": "N/A",
        "update_date": "N/A",
        "max_change_str": "N/A",
        "max_change_range": "N/A",
        "n_models": 0,
        "n_members": 0,
    }

    fc_col = "roni_anom" if index_mode == "roni" else "nino34_anom"
    obs_col = "roni_anom" if index_mode == "roni" else "nino34_anom"
    label_short = "RONI" if index_mode == "roni" else "Niño 3.4"

    # Current ENSO state from latest observed monthly value
    if obs_df is not None and not obs_df.empty and obs_col in obs_df.columns:
        obs_use = obs_df.dropna(subset=[obs_col]).sort_values("date")
        if not obs_use.empty:
            latest = obs_use.iloc[-1]
            val = latest[obs_col]
            month_label = pd.Timestamp(latest["date"]).strftime("%b %Y")
            if val >= 0.5:
                cards["current_state"] = f"El Ni\u00f1o: {val:+.1f}\u00b0C ({label_short}, {month_label})"
            elif val <= -0.5:
                cards["current_state"] = f"La Ni\u00f1a: {val:.1f}\u00b0C ({label_short}, {month_label})"
            else:
                cards["current_state"] = f"Neutral: {val:+.1f}\u00b0C ({label_short}, {month_label})"
    elif index_mode == "oni" and not oni_df.empty and "oni" in oni_df.columns:
        latest = oni_df.sort_values("date").iloc[-1]
        val = latest["oni"]
        if val >= 0.5:
            cards["current_state"] = f"El Ni\u00f1o: +{val:.1f}\u00b0C"
        elif val <= -0.5:
            cards["current_state"] = f"La Ni\u00f1a: {val:.1f}\u00b0C"
        else:
            cards["current_state"] = f"Neutral: {val:+.1f}\u00b0C"

    # Update date (month-level, since most models publish monthly)
    if not forecast_df.empty and "init_date" in forecast_df.columns:
        max_init = pd.to_datetime(forecast_df["init_date"]).max()
        cards["update_date"] = max_init.strftime("%b %Y")

    # Peak forecast anomaly over full projection period
    if not forecast_df.empty:
        try:
            forecast_only = _get_forecast_only(forecast_df)
            mega = _build_mega_df(forecast_only)
            means = mega[mega["member_id"] == "mean"].copy()
            members = mega[mega["member_id"] != "mean"].copy()

            cards["n_models"] = members["model"].nunique() if not members.empty else 0
            cards["n_members"] = sum(
                members[members["model"] == m]["member_id"].nunique()
                for m in members["model"].unique()
            ) if not members.empty else 0

            if not members.empty and fc_col in members.columns:
                members_used = members.dropna(subset=[fc_col])
                mm = _multimodel_weighted_median(members_used, value_col=fc_col)
                mm["date"] = mm["target_month"].apply(_target_month_to_date)
                mm = mm.sort_values("date")

                # Only months still ahead can be the forecast peak. Older
                # runs kept for models that have not reissued (NMME
                # missing-model fallback) still carry target months that
                # have since been observed; on 2026-12-04 a single stale
                # model's October value (+3.9) became the "forecast peak".
                cutoff = None
                if (obs_df is not None and not obs_df.empty
                        and obs_col in obs_df.columns):
                    seen = obs_df.dropna(subset=[obs_col])
                    if not seen.empty:
                        cutoff = pd.to_datetime(seen["date"]).max()
                if cutoff is None:
                    cutoff = (pd.Timestamp.today().normalize().replace(day=1)
                              - pd.offsets.MonthBegin(1))
                ahead = mm[pd.to_datetime(mm["date"]) > cutoff]
                if not ahead.empty:
                    mm = ahead

                if not mm.empty and fc_col in mm.columns:
                    peak_idx = mm[fc_col].abs().idxmax()
                    peak_row = mm.loc[peak_idx]
                    peak_val = peak_row[fc_col]
                    peak_date = peak_row["date"]
                    cards["max_change_str"] = f"{peak_val:+.1f}\u00b0C in {peak_date.strftime('%b %Y')}"
                    # Raw values for hero/KPI binding (avoid re-parsing strings)
                    cards["peak_val"] = float(peak_val)
                    cards["peak_month_label"] = peak_date.strftime('%b %Y')
                    cards["peak_label"] = "Forecast peak"

                    peak_tm = peak_row["target_month"]
                    tm_members = members_used[members_used["target_month"] == peak_tm]
                    if not tm_members.empty:
                        model_counts = tm_members.groupby("model").size()
                        weights = tm_members["model"].map(lambda m: 1.0 / model_counts[m]).values
                        vals = tm_members[fc_col].values
                        valid = ~np.isnan(vals)
                        if valid.sum() > 0:
                            q25 = _weighted_quantile(vals[valid], weights[valid], 0.25)
                            q75 = _weighted_quantile(vals[valid], weights[valid], 0.75)
                            cards["max_change_range"] = f"25th\u201375th: {q25:+.1f} to {q75:+.1f}\u00b0C ({label_short})"

                    # Once the event is decaying, the largest month still ahead
                    # is not its peak: report the observed peak instead.
                    if (obs_df is not None and not obs_df.empty
                            and obs_col in obs_df.columns):
                        o = obs_df.dropna(subset=[obs_col]).copy()
                        o["date"] = pd.to_datetime(o["date"])
                        o = o[o["date"] > o["date"].max() - pd.DateOffset(months=9)]
                        o = o[np.sign(o[obs_col]) == np.sign(peak_val)]
                        if not o.empty:
                            top = o.loc[o[obs_col].abs().idxmax()]
                            if abs(top[obs_col]) >= max(0.5, abs(peak_val)):
                                when = top["date"].strftime("%b %Y")
                                cards.update(
                                    peak_passed=True, peak_label="Observed peak",
                                    peak_val=float(top[obs_col]),
                                    peak_month_label=when,
                                    max_change_str=f"{top[obs_col]:+.1f}°C in {when}",
                                    max_change_range=(
                                        f"Highest month ahead: {peak_val:+.1f}°C "
                                        f"in {peak_date.strftime('%b %Y')} ({label_short})"))
        except Exception as e:
            logger.warning(f"Error computing ENSO peak forecast: {e}")

    return cards


# ---------------------------------------------------------------------------
# Plot helpers
# ---------------------------------------------------------------------------

def _enso_threshold_shapes(theme, y_range=(-4, 4)):
    """Return shapes + annotations for +-0.5 ENSO thresholds."""
    shapes = [
        # El Nino band
        dict(type="rect", x0=0, x1=1, y0=0.5, y1=y_range[1],
             xref="paper", yref="y",
             fillcolor="red", opacity=0.04, line_width=0),
        # La Nina band
        dict(type="rect", x0=0, x1=1, y0=y_range[0], y1=-0.5,
             xref="paper", yref="y",
             fillcolor="blue", opacity=0.04, line_width=0),
    ]
    # Threshold lines at +/- 0.5
    threshold_traces = [
        go.Scatter(x=[None], y=[None], mode="lines",
                   line=dict(color="red", width=1, dash="dash"),
                   showlegend=False, hoverinfo="skip"),
        go.Scatter(x=[None], y=[None], mode="lines",
                   line=dict(color="blue", width=1, dash="dash"),
                   showlegend=False, hoverinfo="skip"),
    ]
    return shapes, threshold_traces


def _multimodel_weighted_median(members, target_months=None, value_col="nino34_anom"):
    """Compute model-weighted median per target month for ``value_col``.

    Each model gets equal weight regardless of ensemble size.
    """
    if target_months is None:
        target_months = sorted(members["target_month"].unique())
    rows = []
    for tm in target_months:
        tm_members = members[members["target_month"] == tm]
        if tm_members.empty:
            continue
        model_counts = tm_members.groupby("model").size()
        weights = tm_members["model"].map(lambda m: 1.0 / model_counts[m]).values
        vals = tm_members[value_col].values
        valid = ~np.isnan(vals)
        if valid.sum() == 0:
            continue
        median_val = _weighted_quantile(vals[valid], weights[valid], 0.50)
        rows.append({"target_month": tm, value_col: median_val})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Plot 1: Mega Plume
# ---------------------------------------------------------------------------

def create_enso_mega_plume(forecast_df, obs_df, dark_mode=False, index_mode="oni"):
    """ENSO combined forecast plume — all models, deduplicated.

    ``index_mode``: "oni" (default) plots ``nino34_anom``; "roni" plots
    ``roni_anom`` (Niño 3.4 minus 20S-20N tropical-mean SSTA).
    """
    theme = get_theme(dark_mode)
    meta = _index_meta(index_mode)
    fig = go.Figure()

    # For RONI, swap the source column into nino34_anom so downstream plot
    # logic stays unchanged.
    forecast_df = _swap_to_nino34(forecast_df, meta["col"])
    obs_df = _swap_to_nino34(obs_df, meta["col"])

    forecast_only = _get_forecast_only(forecast_df)
    mega = _build_mega_df(forecast_only)

    members = mega[mega["member_id"] != "mean"].copy()
    means = mega[mega["member_id"] == "mean"].copy()

    if members.empty and means.empty:
        fig.update_layout(title="No forecast data available")
        return fig

    # Limit to target months with at least 4 distinct models reporting
    if not means.empty:
        models_per_month = means.groupby("target_month")["model"].nunique()
        valid_months = models_per_month[models_per_month >= 4].index
        means = means[means["target_month"].isin(valid_months)].copy()
        members = members[members["target_month"].isin(valid_months)].copy()

    # -- Ensemble spread as a model-weighted percentile fan (replaces the
    # ~650 individual member lines, which read as noise) --
    if not members.empty:
        members["date"] = members["target_month"].apply(_target_month_to_date)
        fan_rows = []
        for tm in sorted(members["target_month"].unique()):
            tm_m = members[members["target_month"] == tm]
            counts = tm_m.groupby("model").size()
            w = tm_m["model"].map(lambda m: 1.0 / counts[m]).values
            v = tm_m["nino34_anom"].values
            mask = ~np.isnan(v)
            if mask.sum() == 0:
                continue
            fan_rows.append({
                "date": _target_month_to_date(tm),
                "p05": _weighted_quantile(v[mask], w[mask], 0.05),
                "p25": _weighted_quantile(v[mask], w[mask], 0.25),
                "p75": _weighted_quantile(v[mask], w[mask], 0.75),
                "p95": _weighted_quantile(v[mask], w[mask], 0.95),
            })
        if fan_rows:
            fan = pd.DataFrame(fan_rows).sort_values("date")
            outer = ("rgba(232, 234, 242, 0.09)" if dark_mode
                     else "rgba(31, 36, 48, 0.07)")
            inner = ("rgba(232, 234, 242, 0.15)" if dark_mode
                     else "rgba(31, 36, 48, 0.12)")
            dates = fan["date"].tolist()
            # mode='none': with <20 vertices Plotly defaults Scatter to
            # lines+markers, which draws stray dots along the band edges
            fig.add_trace(go.Scatter(
                x=dates + dates[::-1],
                y=fan["p95"].tolist() + fan["p05"].tolist()[::-1],
                fill="toself", fillcolor=outer, mode="none",
                name="5–95th %ile", hoverinfo="skip",
            ))
            fig.add_trace(go.Scatter(
                x=dates + dates[::-1],
                y=fan["p75"].tolist() + fan["p25"].tolist()[::-1],
                fill="toself", fillcolor=inner, mode="none",
                name="25–75th %ile", hoverinfo="skip",
            ))

    # -- Individual members as thin transparent lines (texture on top of the
    # fan; None-separated per model for efficiency) --
    if not members.empty:
        for model in sorted(members["model"].unique()):
            color = MEGA_COLORS.get(model, "#999999")
            model_members = members[members["model"] == model]
            xs, ys = [], []
            for _, mdf in model_members.groupby("member_id"):
                mdf = mdf.sort_values("date")
                xs.extend(mdf["date"].tolist() + [None])
                ys.extend(mdf["nino34_anom"].tolist() + [None])
            fig.add_trace(go.Scatter(
                x=xs, y=ys, mode="lines",
                line=dict(color=color, width=0.7),
                opacity=0.14,
                showlegend=False,
                hoverinfo="skip",
            ))

    # -- Per-model means --
    if not means.empty:
        means["date"] = means["target_month"].apply(_target_month_to_date)
        for model in sorted(means["model"].unique()):
            color = MEGA_COLORS.get(model, "#999999")
            mdf = means[means["model"] == model].sort_values("date")
            n_mem = members[members["model"] == model]["member_id"].nunique() if not members.empty else 0
            fig.add_trace(go.Scatter(
                x=mdf["date"], y=mdf["nino34_anom"],
                mode="lines",
                name=f"{model} ({n_mem})",
                line=dict(color=color, width=1.4),
                opacity=0.65,
                hovertemplate=f"{model}<br>%{{x|%b %Y}}: %{{y:.2f}}\u00b0C<extra></extra>",
            ))

        # Multi-model weighted median — substitute observed values where available
        mm = _multimodel_weighted_median(members)
        mm["date"] = mm["target_month"].apply(_target_month_to_date)
        mm = mm.sort_values("date")
        if obs_df is not None and not obs_df.empty:
            obs_lookup = obs_df.set_index(
                pd.to_datetime(obs_df["date"]).dt.to_period("M").astype(str)
            )["nino34_anom"]
            for idx, row in mm.iterrows():
                if row["target_month"] in obs_lookup.index:
                    mm.loc[idx, "nino34_anom"] = obs_lookup[row["target_month"]]
        mm_color = "white" if dark_mode else "black"
        fig.add_trace(go.Scatter(
            x=mm["date"], y=mm["nino34_anom"],
            mode="lines",
            name="Multi-model median",
            line=dict(color=mm_color, width=3, dash="dot"),
            hovertemplate="Multi-model median<br>%{x|%b %Y}: %{y:.2f}\u00b0C<extra></extra>",
        ))

    # -- Observed (start from Dec 2025) --
    if obs_df is not None and not obs_df.empty:
        obs = obs_df.copy()
        obs["date"] = pd.to_datetime(obs["date"])
        obs = obs[obs["date"] >= "2025-12-01"]
        obs_color = "white" if dark_mode else "black"
        if not obs.empty:
            fig.add_trace(go.Scatter(
                x=obs["date"], y=obs["nino34_anom"],
                mode="lines",
                name="Observed Nino3.4",
                line=dict(color=obs_color, width=2.5),
                hovertemplate="Observed<br>%{x|%b %Y}: %{y:.2f}\u00b0C<extra></extra>",
            ))
            # Dashed connector from last observation to first forecast-only median
            if not mm.empty:
                last_obs_date = obs["date"].max()
                forecast_only = mm[mm["date"] > last_obs_date].sort_values("date")
                if not forecast_only.empty:
                    first_fcst = forecast_only.iloc[0]
                    last_obs_row = obs.loc[obs["date"].idxmax()]
                    fig.add_trace(go.Scatter(
                        x=[last_obs_date, first_fcst["date"]],
                        y=[last_obs_row["nino34_anom"], first_fcst["nino34_anom"]],
                        mode="lines",
                        line=dict(color=obs_color, width=3, dash="dot"),
                        showlegend=False,
                        hoverinfo="skip",
                    ))

    # -- ENSO threshold lines (labeled so the dashes are self-explanatory) --
    fig.add_hline(y=0.5, line=dict(color="red", width=1, dash="dash"), opacity=0.5)
    fig.add_hline(y=-0.5, line=dict(color="blue", width=1, dash="dash"), opacity=0.5)
    fig.add_hline(y=0, line=dict(color="gray", width=0.5), opacity=0.4)
    fig.add_annotation(
        x=0.01, xref="paper", y=0.5, yanchor="bottom", yshift=2,
        text="El Niño ≥ +0.5°C", showarrow=False,
        font=dict(size=10.5, color="rgba(255,107,107,0.85)"),
        xanchor="left",
    )
    fig.add_annotation(
        x=0.01, xref="paper", y=-0.5, yanchor="top", yshift=-2,
        text="La Niña ≤ −0.5°C", showarrow=False,
        font=dict(size=10.5, color="rgba(84,160,255,0.85)"),
        xanchor="left",
    )

    # Counts for title
    n_models = means["model"].nunique() if not means.empty else 0
    n_total = sum(
        members[members["model"] == m]["member_id"].nunique()
        for m in members["model"].unique()
    ) if not members.empty else 0

    # Y-axis range from data
    all_vals = members["nino34_anom"].dropna().tolist() if not members.empty else []
    if not means.empty:
        all_vals.extend(means["nino34_anom"].dropna().tolist())
    if obs_df is not None and not obs_df.empty:
        all_vals.extend(obs_df["nino34_anom"].dropna().tolist())
    ymin = min(-3.0, min(all_vals) - 0.3) if all_vals else -3.0
    ymax = max(3.0, max(all_vals) + 0.3) if all_vals else 3.0

    # X-axis end from the latest plotted month (+ padding). A half-open
    # range like ["2025-12-01", None] renders blank in the browser (plotly.js
    # treats it as invalid until an axis reset), even though kaleido copes.
    x_dates = []
    if not means.empty:
        x_dates.extend(means["date"].tolist())
    if not members.empty:
        x_dates.extend(members["date"].tolist())
    if x_dates:
        x_end = max(x_dates) + pd.DateOffset(months=1)
    else:
        x_end = pd.Timestamp.today() + pd.DateOffset(months=10)

    # ENSO background shading (use computed ymin/ymax so autorange stays bounded)
    fig.add_shape(type="rect", x0=0, x1=1, y0=0.5, y1=ymax,
                  xref="paper", yref="y",
                  fillcolor="red", opacity=0.04, line_width=0)
    fig.add_shape(type="rect", x0=0, x1=1, y0=ymin, y1=-0.5,
                  xref="paper", yref="y",
                  fillcolor="blue", opacity=0.04, line_width=0)

    fig.update_layout(
        yaxis_title=meta["y_label"],
        template=theme["template"],
        height=550,
        hoverlabel=dict(bgcolor=theme["paper_color"],
                        bordercolor=theme["grid_color"]),
        uirevision="enso-mega-plume",
        # Model roster sits outside the plot so it never covers the plume
        legend=dict(
            orientation="v",
            yanchor="top", y=1, xanchor="left", x=1.01,
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=10.5),
        ),
        margin=dict(l=60, r=30, t=30, b=50),
        # Monthly means: the unified-hover header must not show a day
        # (plotly's default renders "Jul 1, 2026" for a 2026-07-01 stamp).
        xaxis=dict(range=["2025-12-01", x_end], hoverformat="%b %Y"),
        yaxis=dict(range=[ymin, ymax]),
    )

    return fig


# ---------------------------------------------------------------------------
# Plot 2: Box Distribution
# ---------------------------------------------------------------------------

def create_enso_box_distribution(forecast_df, dark_mode=False, index_mode="oni"):
    """Forecast distribution with ensemble member dots and model-weighted box plots."""
    theme = get_theme(dark_mode)
    meta = _index_meta(index_mode)
    fig = go.Figure()

    forecast_df = _swap_to_nino34(forecast_df, meta["col"])
    forecast_only = _get_forecast_only(forecast_df)
    mega = _build_mega_df(forecast_only)

    members = mega[mega["member_id"] != "mean"].copy()
    if members.empty:
        fig.update_layout(title="No member data available")
        return fig

    # Limit to target months with at least 4 distinct models reporting
    models_per_month = members.groupby("target_month")["model"].nunique()
    valid_months = models_per_month[models_per_month >= 4].index
    members = members[members["target_month"].isin(valid_months)].copy()

    members["date"] = members["target_month"].apply(_target_month_to_date)

    # Filter to relevant time window
    now = pd.Timestamp(date.today().replace(day=1))
    x_end = now + pd.DateOffset(months=8)
    max_target = members["date"].max()
    if max_target > x_end:
        x_end = max_target
    members = members[
        (members["date"] >= now - pd.DateOffset(months=1)) & (members["date"] <= x_end)
    ]

    target_months = sorted(members["target_month"].unique())
    models = sorted(members["model"].unique())

    # -- Individual ensemble member dots (jittered, colored by model). No
    # legend — hover identifies the model; the plume panel carries the roster.
    np.random.seed(42)
    for i, tm in enumerate(target_months):
        tm_label = pd.Timestamp(tm + "-01").strftime("%b %Y")
        for model in models:
            color = MEGA_COLORS.get(model, "#999999")
            mdf = members[(members["target_month"] == tm) & (members["model"] == model)]
            if len(mdf) == 0:
                continue
            jitter = np.random.uniform(-0.24, 0.24, len(mdf))
            fig.add_trace(go.Scatter(
                x=i + jitter, y=mdf["nino34_anom"],
                mode="markers",
                marker=dict(color=color, size=4.5, opacity=0.45),
                showlegend=False,
                name=model,
                hovertemplate=(f"{tm_label} · {model}<br>"
                               "%{y:.2f}°C<extra></extra>"),
            ))

    # -- Weighted box plots via shapes --
    box_width = 0.5
    for i, tm in enumerate(target_months):
        tm_members = members[members["target_month"] == tm]
        if tm_members.empty:
            continue

        model_counts = tm_members.groupby("model").size()
        weights = tm_members["model"].map(lambda m: 1.0 / model_counts[m]).values
        vals = tm_members["nino34_anom"].values
        valid = ~np.isnan(vals)
        vals = vals[valid]
        weights = weights[valid]
        if len(vals) == 0:
            continue

        q25 = _weighted_quantile(vals, weights, 0.25)
        q50 = _weighted_quantile(vals, weights, 0.50)
        q75 = _weighted_quantile(vals, weights, 0.75)
        iqr = q75 - q25
        whisker_lo = max(vals.min(), q25 - 1.5 * iqr)
        whisker_hi = min(vals.max(), q75 + 1.5 * iqr)

        # Box color based on median
        if q50 > 0.5:
            box_color = "rgba(255, 100, 100, 0.4)" if dark_mode else "rgba(255, 204, 204, 0.55)"
        elif q50 < -0.5:
            box_color = "rgba(100, 100, 255, 0.4)" if dark_mode else "rgba(204, 204, 255, 0.55)"
        else:
            box_color = "rgba(180, 180, 180, 0.4)" if dark_mode else "rgba(224, 224, 224, 0.55)"

        edge_color = theme["text_color"]

        # IQR box
        fig.add_shape(type="rect",
                      x0=i - box_width / 2, x1=i + box_width / 2,
                      y0=q25, y1=q75,
                      fillcolor=box_color,
                      line=dict(color=edge_color, width=1.2))

        # Median line
        fig.add_shape(type="line",
                      x0=i - box_width / 2, x1=i + box_width / 2,
                      y0=q50, y1=q50,
                      line=dict(color=edge_color, width=2))

        # Whiskers
        fig.add_shape(type="line", x0=i, x1=i, y0=whisker_lo, y1=q25,
                      line=dict(color=edge_color, width=1.2))
        fig.add_shape(type="line", x0=i, x1=i, y0=q75, y1=whisker_hi,
                      line=dict(color=edge_color, width=1.2))

        # Caps
        cap_w = box_width * 0.3
        fig.add_shape(type="line", x0=i - cap_w, x1=i + cap_w,
                      y0=whisker_lo, y1=whisker_lo,
                      line=dict(color=edge_color, width=1.2))
        fig.add_shape(type="line", x0=i - cap_w, x1=i + cap_w,
                      y0=whisker_hi, y1=whisker_hi,
                      line=dict(color=edge_color, width=1.2))

    # ENSO threshold lines
    fig.add_hline(y=0.5, line=dict(color="red", width=1, dash="dash"), opacity=0.5)
    fig.add_hline(y=-0.5, line=dict(color="blue", width=1, dash="dash"), opacity=0.5)
    fig.add_hline(y=0, line=dict(color="gray", width=0.5), opacity=0.4)
    fig.add_annotation(
        x=0.01, xref="paper", y=0.5, yanchor="bottom", yshift=2,
        text="El Niño ≥ +0.5°C", showarrow=False, xanchor="left",
        font=dict(size=10.5, color="rgba(255,107,107,0.85)"),
    )
    fig.add_annotation(
        x=0.01, xref="paper", y=-0.5, yanchor="top", yshift=-2,
        text="La Niña ≤ −0.5°C", showarrow=False, xanchor="left",
        font=dict(size=10.5, color="rgba(84,160,255,0.85)"),
    )

    tick_labels = [pd.Timestamp(tm + "-01").strftime("%b\n%Y") for tm in target_months]

    # Y-axis range
    all_vals = members["nino34_anom"].dropna().tolist()
    ymin = min(-3.0, min(all_vals) - 0.3) if all_vals else -3.0
    ymax = max(3.0, max(all_vals) + 0.3) if all_vals else 3.0

    # ENSO background shading (use computed ymin/ymax so autorange stays bounded)
    fig.add_shape(type="rect", x0=0, x1=1, y0=0.5, y1=ymax,
                  xref="paper", yref="y",
                  fillcolor="red", opacity=0.04, line_width=0)
    fig.add_shape(type="rect", x0=0, x1=1, y0=ymin, y1=-0.5,
                  xref="paper", yref="y",
                  fillcolor="blue", opacity=0.04, line_width=0)

    fig.update_layout(
        yaxis_title=meta["y_label"],
        xaxis=dict(
            tickvals=list(range(len(target_months))),
            ticktext=tick_labels,
            # Explicit range: the boxes are shapes, which don't participate
            # in autorange, so without this late months fall off the plot.
            range=[-0.6, len(target_months) - 0.4],
        ),
        yaxis=dict(range=[ymin, ymax]),
        template=theme["template"],
        height=550,
        showlegend=False,
        # Closest-point hover: the template's unified mode would list every
        # member at the hovered month in one giant tooltip.
        hovermode="closest",
        margin=dict(l=60, r=30, t=30, b=50),
    )

    return fig


# ---------------------------------------------------------------------------
# Plot 3: Historical Context
# ---------------------------------------------------------------------------

def create_enso_historical_context(forecast_df, dark_mode=False, index_mode="oni"):
    """Observed Niño 3.4 (or RONI) since 1990 with threshold fills + forecast overlay."""
    theme = get_theme(dark_mode)
    meta = _index_meta(index_mode)
    fig = go.Figure()

    obs_full = load_full_observed(start_year=1990)
    obs_full = _swap_to_nino34(obs_full, meta["col"])
    forecast_df = _swap_to_nino34(forecast_df, meta["col"])
    if obs_full.empty:
        fig.update_layout(title="No observed data available")
        return fig

    # Drop any leading rows where the active index has no data (early years
    # of the RONI seasonal series may not cover the full nino34_monthly span).
    obs_full = obs_full.dropna(subset=["nino34_anom"]).reset_index(drop=True)
    if obs_full.empty:
        fig.update_layout(title=f"No observed {meta['short']} data available")
        return fig

    dates = obs_full["date"]
    anom = obs_full["nino34_anom"].values

    # -- Observed line --
    obs_color = "white" if dark_mode else "black"
    fig.add_trace(go.Scatter(
        x=dates, y=anom,
        mode="lines",
        name="Observed Nino3.4",
        line=dict(color=obs_color, width=1.2),
        hovertemplate="Observed<br>%{x|%b %Y}: %{y:.2f}\u00b0C<extra></extra>",
    ))

    # -- El Nino / La Nina fills (segment-based to avoid plotly fill artifacts) --
    # We create separate fill traces for segments above +0.5 and below -0.5
    _add_threshold_fills(fig, dates.values, anom, 0.5, "#d62728", "El Ni\u00f1o (> +0.5\u00b0C)", dark_mode)
    _add_threshold_fills(fig, dates.values, anom, -0.5, "#1f77b4", "La Ni\u00f1a (< \u20130.5\u00b0C)", dark_mode, below=True)

    # Threshold lines
    fig.add_hline(y=0.5, line=dict(color="#d62728", width=0.8, dash="dash"), opacity=0.4)
    fig.add_hline(y=-0.5, line=dict(color="#1f77b4", width=0.8, dash="dash"), opacity=0.4)
    fig.add_hline(y=0, line=dict(color="gray", width=0.5), opacity=0.4)
    fig.add_annotation(
        x=0.01, xref="paper", y=0.5, yanchor="bottom", yshift=2,
        text="El Niño ≥ +0.5°C", showarrow=False, xanchor="left",
        font=dict(size=10.5, color="rgba(214,39,40,0.8)"),
    )
    fig.add_annotation(
        x=0.01, xref="paper", y=-0.5, yanchor="top", yshift=-2,
        text="La Niña ≤ −0.5°C", showarrow=False, xanchor="left",
        font=dict(size=10.5, color="rgba(31,119,180,0.9)"),
    )

    # -- Forecast overlay --
    fc_q75_max = None   # top of the 25–75% forecast band (sets the y-max)
    if not forecast_df.empty:
        try:
            forecast_only = _get_forecast_only(forecast_df)
            mega = _build_mega_df(forecast_only)
            means = mega[mega["member_id"] == "mean"].copy()
            fc_members = mega[mega["member_id"] != "mean"].copy()

            # Limit to months with at least 4 distinct models reporting
            if not means.empty:
                models_per_month = means.groupby("target_month")["model"].nunique()
                valid_months = models_per_month[models_per_month >= 4].index
                means = means[means["target_month"].isin(valid_months)].copy()
                fc_members = fc_members[fc_members["target_month"].isin(valid_months)].copy()

            if not means.empty:
                mm = _multimodel_weighted_median(fc_members)
                mm["date"] = mm["target_month"].apply(_target_month_to_date)
                mm = mm.sort_values("date")

                # Substitute observed values where available
                obs_lookup = obs_full.set_index(
                    obs_full["date"].dt.to_period("M").astype(str)
                )["nino34_anom"]
                for idx, row in mm.iterrows():
                    if row["target_month"] in obs_lookup.index:
                        mm.loc[idx, "nino34_anom"] = obs_lookup[row["target_month"]]

                # Compute weighted 25-75th percentiles
                target_months_sorted = sorted(mm["target_month"].unique())
                q25_vals, q75_vals = [], []
                for tm in target_months_sorted:
                    # Use observed value (no spread) for months with observations
                    if tm in obs_lookup.index:
                        q25_vals.append(obs_lookup[tm])
                        q75_vals.append(obs_lookup[tm])
                        continue
                    tm_members = fc_members[fc_members["target_month"] == tm]
                    if tm_members.empty:
                        q25_vals.append(np.nan)
                        q75_vals.append(np.nan)
                        continue
                    model_counts = tm_members.groupby("model").size()
                    weights = tm_members["model"].map(lambda m: 1.0 / model_counts[m]).values
                    vals = tm_members["nino34_anom"].values
                    valid_mask = ~np.isnan(vals)
                    if valid_mask.sum() == 0:
                        q25_vals.append(np.nan)
                        q75_vals.append(np.nan)
                        continue
                    q25_vals.append(_weighted_quantile(vals[valid_mask], weights[valid_mask], 0.25))
                    q75_vals.append(_weighted_quantile(vals[valid_mask], weights[valid_mask], 0.75))

                # Connect forecast to last observed point
                last_obs_date = obs_full["date"].iloc[-1]
                last_obs_val = obs_full["nino34_anom"].iloc[-1]

                fc_dates = [last_obs_date] + mm["date"].tolist()
                forecast_mean = [last_obs_val] + mm["nino34_anom"].tolist()
                forecast_q25 = [last_obs_val] + q25_vals
                forecast_q75 = [last_obs_val] + q75_vals

                # 25-75th percentile shading (mode='none': short traces
                # otherwise default to lines+markers and show stray dots)
                fig.add_trace(go.Scatter(
                    x=fc_dates + fc_dates[::-1],
                    y=forecast_q75 + forecast_q25[::-1],
                    fill="toself",
                    fillcolor="rgba(255, 127, 14, 0.25)",
                    mode="none",
                    name="25th\u201375th percentile",
                    hoverinfo="skip",
                ))
                fc_q75_max = max(forecast_q75)

                # Multi-model mean
                mm_line_color = "white" if dark_mode else "black"
                fig.add_trace(go.Scatter(
                    x=fc_dates, y=forecast_mean,
                    mode="lines",
                    name="Multi-model median forecast",
                    line=dict(color=mm_line_color, width=2.2, dash="dot"),
                    hovertemplate="Forecast<br>%{x|%b %Y}: %{y:.2f}\u00b0C<extra></extra>",
                ))

                # Forecast period background
                forecast_start = mm["date"].min()
                forecast_end = mm["date"].max()
                fig.add_vrect(
                    x0=forecast_start, x1=forecast_end,
                    fillcolor="gray", opacity=0.07,
                    line_width=0,
                )
                mid_forecast = forecast_start + (forecast_end - forecast_start) / 2
                fig.add_annotation(
                    x=mid_forecast, y=1, yref="paper",
                    text="Forecast", showarrow=False,
                    font=dict(size=12, color="gray"),
                    yanchor="top",
                )
                # Give the forecast fan breathing room at the right edge
                fig.update_xaxes(range=[
                    obs_full["date"].min(),
                    forecast_end + pd.DateOffset(months=4),
                ])
        except Exception as e:
            logger.warning(f"Error adding forecast overlay: {e}")

    # Y-axis range: floor of 3.5 °C headroom in normal times; when the
    # current forecast runs hotter, the top of the 25–75% band defines
    # (touches) the top of the axis so the fan never clips.
    all_vals = list(anom)
    ymin = min(-3.0, min(all_vals) - 0.3)
    ymax = max(3.5, max(all_vals) + 0.3)
    if fc_q75_max is not None:
        ymax = max(ymax, float(fc_q75_max))

    fig.update_layout(
        yaxis_title=meta["y_label"],
        template=theme["template"],
        height=450,
        showlegend=False,
        hoverlabel=dict(bgcolor=theme["paper_color"],
                        bordercolor=theme["grid_color"]),
        # Monthly means: unified-hover header shows "Jul 2026", not "Jul 1, 2026"
        xaxis=dict(hoverformat="%b %Y"),
        yaxis=dict(
            range=[ymin, ymax],
            tickmode="array",
            tickvals=list(range(int(np.floor(ymin)), int(np.floor(ymax)) + 1)),
        ),
        margin=dict(l=60, r=30, t=30, b=50),
    )

    return fig


def _add_threshold_fills(fig, dates, anom, threshold, color, name, dark_mode, below=False):
    """Add filled regions where anom crosses a threshold.

    Uses segment-based approach: for each contiguous run where the condition
    holds, we add a fill trace between the line and the threshold.
    """
    if below:
        mask = anom < threshold
    else:
        mask = anom > threshold

    # Find contiguous segments
    segments = []
    in_seg = False
    start = 0
    for i in range(len(mask)):
        if mask[i] and not in_seg:
            start = i
            in_seg = True
        elif not mask[i] and in_seg:
            segments.append((start, i))
            in_seg = False
    if in_seg:
        segments.append((start, len(mask)))

    first = True
    for s, e in segments:
        # Expand by 1 on each side for interpolation at crossing
        s_ext = max(0, s - 1)
        e_ext = min(len(dates), e + 1)
        seg_dates = dates[s_ext:e_ext]
        seg_anom = anom[s_ext:e_ext]
        seg_thresh = np.full_like(seg_anom, threshold)

        # Clip anomaly to threshold for clean fill
        if below:
            fill_anom = np.minimum(seg_anom, threshold)
        else:
            fill_anom = np.maximum(seg_anom, threshold)

        fig.add_trace(go.Scatter(
            x=np.concatenate([seg_dates, seg_dates[::-1]]),
            y=np.concatenate([fill_anom, seg_thresh[::-1]]),
            fill="toself",
            fillcolor=f"rgba({int(color[1:3],16)},{int(color[3:5],16)},{int(color[5:7],16)},0.35)",
            mode="none",
            line=dict(width=0),
            showlegend=first,
            name=name,
            hoverinfo="skip",
        ))
        first = False


# ---------------------------------------------------------------------------
# ENSO Strength Probabilities (NOAA-CPC style stacked bars)
# ---------------------------------------------------------------------------

# (label, lower_inclusive, upper_exclusive, group, range_str, fill_color)
STRENGTH_BINS = [
    ("Very Strong El Niño",  2.0,    np.inf, "el_nino", "index ≥ 2.0°C",           "#7A0000"),
    ("Strong El Niño",       1.5,    2.0,    "el_nino", "1.5°C ≤ index < 2.0°C",   "#E60000"),
    ("Moderate El Niño",     1.0,    1.5,    "el_nino", "1.0°C ≤ index < 1.5°C",   "#F89999"),
    ("Weak El Niño",         0.5,    1.0,    "el_nino", "0.5°C ≤ index < 1.0°C",   "#FCDAD6"),
    ("Neutral",             -0.5,    0.5,    "neutral", "−0.5°C < index < 0.5°C",  "#B5B5B5"),
    ("Weak La Niña",        -1.0,   -0.5,    "la_nina", "−0.5°C ≥ index > −1.0°C", "#DCEAFA"),
    ("Moderate La Niña",    -1.5,   -1.0,    "la_nina", "−1.0°C ≥ index > −1.5°C", "#9CBDDF"),
    ("Strong La Niña",      -2.0,   -1.5,    "la_nina", "−1.5°C ≥ index > −2.0°C", "#3F71B0"),
    ("Very Strong La Niña", -np.inf, -2.0,   "la_nina", "index ≤ −2.0°C",          "#0A1F5C"),
]
STRENGTH_GROUP_EDGE = {"el_nino": "#C00000", "neutral": "#7F7F7F", "la_nina": "#1F4E79"}
# Stack order: lightest at bottom of each group, darkest on top.
EL_NINO_STACK = [3, 2, 1, 0]   # Weak, Moderate, Strong, Very Strong
LA_NINA_STACK = [5, 6, 7, 8]
NEUTRAL_IDX   = 4

SEASON_FOR_CENTER = {
    1: "DJF", 2: "JFM", 3: "FMA", 4: "MAM", 5: "AMJ", 6: "MJJ",
    7: "JJA", 8: "JAS", 9: "ASO", 10: "SON", 11: "OND", 12: "NDJ",
}


def _classify_strength(x: float) -> int:
    """Return STRENGTH_BINS index for value x (matches src/enso.classify_enso_state)."""
    if x >= 2.0:  return 0
    if x >= 1.5:  return 1
    if x >= 1.0:  return 2
    if x >= 0.5:  return 3
    if x >  -0.5: return 4
    if x >  -1.0: return 5
    if x >  -1.5: return 6
    if x >  -2.0: return 7
    return 8


def _season_window(center: pd.Timestamp) -> list:
    """Return the three monthly Timestamps composing a 3-month season."""
    return [center - pd.DateOffset(months=1), center, center + pd.DateOffset(months=1)]


def _season_label(center: pd.Timestamp) -> str:
    return f"{SEASON_FOR_CENTER[center.month]} {center.year}"


def _build_member_pivot(mem: pd.DataFrame, value_col: str) -> pd.DataFrame:
    """Pivot members → rows = (model, member_id), cols = month timestamp."""
    df = mem.copy()
    df["ym"] = pd.to_datetime(df["target_month"] + "-01")
    return df.pivot_table(
        index=["model", "member_id"],
        columns="ym",
        values=value_col,
        aggfunc="first",
    )


def _seasonal_means(pivot: pd.DataFrame, centers, obs_monthly: dict) -> pd.DataFrame:
    """For each (model, member, season center), compute the 3-month mean.

    Forecast values take precedence; missing months fall back to obs_monthly
    (keyed by pd.Timestamp). Cells where any month lacks both forecast and
    obs come back as NaN and are dropped from the probability calculation.
    """
    out = pd.DataFrame(index=pivot.index)
    for center in centers:
        cols = []
        for m in _season_window(center):
            col = pivot[m].copy() if m in pivot.columns else pd.Series(np.nan, index=pivot.index)
            obs_v = obs_monthly.get(m)
            if obs_v is not None and not pd.isna(obs_v):
                col = col.fillna(obs_v)
            cols.append(col)
        out[center] = pd.concat(cols, axis=1).mean(axis=1, skipna=False)
    return out


def _model_weighted_probs(season_col: pd.Series) -> np.ndarray:
    """Return percent (length-9 array) per strength category, model-weighted.

    Each model contributes total weight 1.0 regardless of ensemble size.
    """
    valid = season_col.dropna()
    if valid.empty:
        return np.zeros(len(STRENGTH_BINS))
    df = valid.reset_index()
    df.columns = ["model", "member_id", "value"]
    counts = df.groupby("model").size()
    df["weight"] = 1.0 / df["model"].map(counts)
    df["cat"] = df["value"].map(_classify_strength)
    total = df["weight"].sum()
    by_cat = df.groupby("cat")["weight"].sum() / total * 100.0
    return np.array([by_cat.get(i, 0.0) for i in range(len(STRENGTH_BINS))])


def compute_strength_probabilities(forecast_df, dark_mode_unused=None,
                                    index_mode="oni", n_seasons=9):
    """Return (centers, probs, n_models_per_season) for the strength-probs plot.

    Centers are 9 consecutive 3-month season midpoints starting at the latest
    init_date's month. probs has shape (n_seasons, 9) — one row per season,
    one column per STRENGTH_BINS entry. Members come from the canonical
    deduplicated mega plume; CFSv2's control member 41 is excluded.
    """
    if forecast_df is None or forecast_df.empty:
        return [], np.zeros((0, len(STRENGTH_BINS))), []

    meta = _index_meta(index_mode)
    value_col = meta["col"]

    forecast_only = _get_forecast_only(forecast_df)
    mega = _build_mega_df(forecast_only)
    mem = mega[mega["member_id"] != "mean"].copy()
    # CFSv2 ensemble window uses the latest 40 E3 runs; member 41 is the
    # stable control slot and is excluded from weighted statistics.
    mem = mem[~((mem["model"] == "CFSv2") & (mem["member_id"] == "ens_E3_041"))]
    mem = mem.dropna(subset=[value_col])
    if mem.empty:
        return [], np.zeros((0, len(STRENGTH_BINS))), []

    latest_init = pd.to_datetime(mem["init_date"]).max()
    start_center = latest_init.replace(day=1)
    centers = [start_center + pd.DateOffset(months=k) for k in range(n_seasons)]

    obs_full = load_full_observed(start_year=2000)
    if value_col in obs_full.columns:
        obs_lookup = obs_full.set_index("date")[value_col].dropna().to_dict()
    else:
        obs_lookup = {}

    pivot = _build_member_pivot(mem, value_col)
    sm = _seasonal_means(pivot, centers, obs_lookup)
    probs = np.vstack([_model_weighted_probs(sm[c]) for c in centers])
    n_models = [int(sm[c].dropna().reset_index()["model"].nunique()) for c in centers]
    return centers, probs, n_models


def compute_peak_month_odds(forecast_df, index_mode="oni"):
    """Strength-category odds for the latest target month where every
    reporting model contributes members (single month, not a 3-month season).

    Used for the ENSO hero strip: seasonal means blend in observed months and
    drop models with shorter horizons, so the single latest full-ensemble
    month is the cleanest "peak" snapshot.
    """
    if forecast_df is None or forecast_df.empty:
        return None
    meta = _index_meta(index_mode)
    value_col = meta["col"]

    forecast_only = _get_forecast_only(forecast_df)
    mega = _build_mega_df(forecast_only)
    mem = mega[mega["member_id"] != "mean"].copy()
    mem = mem[~((mem["model"] == "CFSv2") & (mem["member_id"] == "ens_E3_041"))]
    mem = mem.dropna(subset=[value_col])
    if mem.empty:
        return None

    total_models = mem["model"].nunique()
    per_month = mem.groupby("target_month")["model"].nunique()
    full_months = per_month[per_month == total_models].index
    if len(full_months) == 0:
        return None
    tm = max(full_months)  # 'YYYY-MM' strings sort chronologically

    sub = mem[mem["target_month"] == tm]
    counts = sub.groupby("model").size()
    weights = sub["model"].map(lambda m: 1.0 / counts[m]).values
    cats = sub[value_col].map(_classify_strength).values
    probs = np.zeros(len(STRENGTH_BINS))
    for c, w in zip(cats, weights):
        probs[c] += w
    probs /= weights.sum()

    el_nino = probs[0] >= probs[8]
    return {
        "month_label": pd.Timestamp(tm + "-01").strftime("%b %Y"),
        "kind": "El Niño" if el_nino else "La Niña",
        "p_very": float(probs[0] if el_nino else probs[8]),
        "p_strong": float(probs[1] if el_nino else probs[7]),
        "n_models": int(total_models),
    }


def create_enso_strength_probs(forecast_df, dark_mode=False, index_mode="oni"):
    """NOAA-CPC-style ENSO strength-probability bars from the multi-model plume.

    Three offset bars per season (La Niña / Neutral / El Niño), each
    internally stacked from lightest (Weak) at the bottom to darkest
    (Very Strong) on top.
    """
    theme = get_theme(dark_mode)
    meta = _index_meta(index_mode)

    fig = go.Figure()

    centers, probs, n_models = compute_strength_probabilities(
        forecast_df, index_mode=index_mode
    )
    if not centers:
        fig.update_layout(title=f"No {meta['short']} forecast data available")
        return fig

    labels = [_season_label(c) for c in centers]
    n_seasons = len(centers)

    # Build per-bin traces in stack order (lightest first → bottom).
    grid_color = theme.get("grid_color", "rgba(128,128,128,0.25)")
    text_color = theme.get("text_color", "#222")
    seen_legendgroups = set()

    # Legend order mirrors NOAA-CPC: Very Strong El Niño at top → through
    # weaker El Niño → Neutral → weakest La Niña → strongest La Niña at bottom.
    LEGEND_RANK = {0: 1, 1: 2, 2: 3, 3: 4, 4: 5, 5: 6, 6: 7, 7: 8, 8: 9}

    def _add_bin_trace(bin_idx: int, group_key: str):
        label, _, _, _, rng, fc = STRENGTH_BINS[bin_idx]
        edge = STRENGTH_GROUP_EDGE[group_key]
        y = probs[:, bin_idx]
        # Skip categories that never occur — keeps the legend to what's
        # actually on the chart.
        if np.nanmax(y) < 0.5:
            return
        # Two-line legend label (NOAA style): name + threshold range
        legend_name = f"{label}<br><span style='font-size:0.85em'>{rng}</span>"
        fig.add_trace(go.Bar(
            x=labels,
            y=y,
            name=legend_name,
            marker=dict(color=fc, line=dict(color=edge, width=0.9)),
            offsetgroup=group_key,
            legendgroup=group_key,
            legendrank=LEGEND_RANK[bin_idx],
            # Label big segments directly so shades don't have to be decoded;
            # never render a bare "100%" — these are ensemble odds.
            text=[(">99%" if v >= 99.5 else f"{v:.0f}%") if v >= 12 else ""
                  for v in y],
            textposition="inside",
            textfont=dict(size=10.5),
            insidetextanchor="middle",
            hovertemplate=(
                f"<b>{label}</b><br>"
                f"{rng}<br>"
                "%{x}: %{y:.1f}%<extra></extra>"
            ),
            showlegend=True,
        ))

    # Order matters for stacking: bottom→top per group. Keep groups in the
    # order la_nina → neutral → el_nino so legend reads cold→warm; Plotly
    # arranges the bars left→right by trace order regardless.
    for idx in LA_NINA_STACK:
        _add_bin_trace(idx, "la_nina")
    _add_bin_trace(NEUTRAL_IDX, "neutral")
    for idx in EL_NINO_STACK:
        _add_bin_trace(idx, "el_nino")

    # n=N annotations under each season tick
    n_annotations = [
        dict(x=lbl, y=-0.09, xref="x", yref="paper",
             text=f"n={n}", showarrow=False,
             font=dict(size=10, color=theme.get("text_color", "#666")))
        for lbl, n in zip(labels, n_models)
    ]

    fig.update_layout(
        barmode="stack",
        bargap=0.2,
        bargroupgap=0.05,
        xaxis=dict(
            title="",
            tickangle=0,
            categoryorder="array",
            categoryarray=labels,
        ),
        yaxis=dict(
            title="Percent chance (%)",
            range=[0, 100],
            dtick=20,
        ),
        legend=dict(
            orientation="v",
            yanchor="top", y=1, xanchor="left", x=1.01,
            font=dict(size=10.5),
            bgcolor="rgba(0,0,0,0)",
            itemsizing="constant",
            tracegroupgap=4,
            traceorder="normal",
        ),
        annotations=n_annotations,
        margin=dict(l=60, r=30, t=30, b=70),
        template=theme.get("template", "plotly_white"),
        hoverlabel=dict(bgcolor=theme.get("paper_color"),
                        bordercolor=theme.get("grid_color")),
    )
    return fig


# ---------------------------------------------------------------------------
# Daily Niño 3.4 year-lines (era-relative anomalies)
# ---------------------------------------------------------------------------

# History loading and the era-relative anomaly computation live in
# src.nino_daily (lightweight, no plotting stack) so the afternoon CSV
# refresh can use them; re-exported here under their historical names.
from src.nino_daily import (FIRST_NINO_YEAR, HISTORY_FILE as NINO_HISTORY_FILE,
                            era_relative_anomalies as _era_relative_anomalies,
                            load_nino34_history)


# Region column -> display label for the daily year-lines figure. The
# history file carries all four Niño boxes (plus the 20S-20N tropics).
NINO_REGION_LABELS = {
    'nino34': 'Niño 3.4', 'nino12': 'Niño 1+2',
    'nino3': 'Niño 3', 'nino4': 'Niño 4',
    # 20°S–20°N all-longitude belt: the background the RONI subtracts
    'tropics': 'Tropics 20°S–20°N',
}


# Highlighted reference years: the two strongest developing El Niños in the
# OISST record. (2015 blue / 1997 violet — deliberately not green, which
# pairs badly with the current-year red for deuteranopes.)
_NINO_HIGHLIGHTS = {
    2015: {'light': '#2a7fa8', 'dark': '#7cc7e8', 'label_doy': 330},
    1997: {'light': '#6c5ce7', 'dark': '#a29bfe', 'label_doy': 285},
    # drawn as the current year until 2027 data arrive
    2026: {'light': '#1f2430', 'dark': '#ffffff', 'label_doy': 300},
}


def nino_highlight_years(hist_df) -> list[int]:
    """Highlighted reference years, excluding the current (red) year."""
    cur = int(hist_df['date'].dt.year.max())
    return sorted(y for y in _NINO_HIGHLIGHTS if y < cur)


_NINO_MONTH_STARTS = [1, 32, 60, 91, 121, 152, 182, 213, 244, 274, 305, 335]
_NINO_MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul",
                "Aug", "Sep", "Oct", "Nov", "Dec"]


def create_nino34_daily_years(hist_df, dark_mode=False, index_mode="oni",
                              region="nino34",
                              display="anomaly") -> go.Figure:
    """Every year's daily Niño-region (or RONI) anomaly by day of year, the
    current year highlighted against 1997 and 2015. `region` selects the
    index box in standard mode; RONI mode is Niño 3.4 by definition.
    ``display='absolute'`` plots raw box-mean SST instead of era-relative
    anomalies (seasonal cycle retained; RONI has no absolute form)."""
    theme = get_theme(dark_mode)
    fig = go.Figure()
    if hist_df is None or hist_df.empty:
        return fig

    if index_mode == 'roni':
        region = 'nino34'
        display = 'anomaly'
    if region != 'nino34' and region not in hist_df.columns:
        # region history not built yet — fall back rather than crash
        region = 'nino34'
    absolute = display == 'absolute'

    if absolute:
        from src.nino_daily import _doy_key, FIRST_NINO_YEAR
        df = hist_df.copy()
        df['year'] = df['date'].dt.year
        df['doy'] = _doy_key(pd.DatetimeIndex(df['date']))
        df = df[df['year'] >= FIRST_NINO_YEAR]
        df = df.dropna(subset=[region]).rename(columns={region: 'anom'})
    else:
        df = _era_relative_anomalies(hist_df, index_mode, region)
    cur_year = int(df['year'].max())
    mode = 'dark' if dark_mode else 'light'
    gray = '#3d434b' if dark_mode else '#d3cec4'
    cur_color = '#e4572e' if dark_mode else '#d94f25'
    fg_soft = '#9a958d' if dark_mode else '#8a857c'
    idx_label = ('RONI' if index_mode == 'roni'
                 else NINO_REGION_LABELS.get(region, region))

    # ONI event-category bands (reference shading only — official
    # classifications use 3-month means, not daily values). The category
    # thresholds are defined on Niño 3.4, so other regions skip them.
    show_bands = region == 'nino34' and not absolute
    y_max = (max(3.4, float(df['anom'].max()) + 0.35) if show_bands
             else float(df['anom'].max()) + 0.35)
    if show_bands:
        band_alphas = ((0.035, 0.055, 0.075, 0.10) if dark_mode
                       else (0.030, 0.050, 0.070, 0.095))
        edges = [0.5, 1.0, 1.5, 2.0, y_max]
        for i, a in enumerate(band_alphas):
            fig.add_hrect(y0=edges[i], y1=edges[i + 1], line_width=0,
                          fillcolor=f'rgba(228, 87, 46, {a})', layer='below')
        for cy, name in [(0.75, "WEAK"), (1.25, "MODERATE"), (1.75, "STRONG"),
                         (min(2.4, y_max - 0.5), "VERY STRONG")]:
            fig.add_annotation(x=363, y=cy, text=name, showarrow=False,
                               xanchor='right',
                               font=dict(size=9, color=fg_soft))
    if not absolute:   # a 0 °C line is meaningless for ~25–29 °C SSTs
        fig.add_hline(y=0, line_dash='dash', line_color=fg_soft, opacity=0.5,
                      line_width=1)

    for yr, g in df.groupby('year'):
        if yr == cur_year:
            continue
        hl = _NINO_HIGHLIGHTS.get(yr)
        fig.add_trace(go.Scattergl(
            x=g['doy'], y=g['anom'], mode='lines',
            name=str(yr),
            line=dict(color=hl[mode] if hl else gray,
                      width=1.8 if hl else 0.8),
            opacity=0.95 if hl else 0.75,
            customdata=g['date'].dt.strftime('%Y-%m-%d'),
            hovertemplate='%{customdata}<br>' + idx_label
                          + ': %{y:.2f}°C<extra></extra>',
        ))

    g_cur = df[df['year'] == cur_year]
    fig.add_trace(go.Scattergl(
        x=g_cur['doy'], y=g_cur['anom'], mode='lines',
        name=str(cur_year),
        line=dict(color=cur_color, width=3.2),
        customdata=g_cur['date'].dt.strftime('%Y-%m-%d'),
        hovertemplate='%{customdata}<br>' + idx_label
                      + ': %{y:.2f}°C<extra></extra>',
    ))

    _cur_val = float(g_cur['anom'].iloc[-1])
    fig.add_annotation(
        x=float(g_cur['doy'].iloc[-1]), y=_cur_val,
        text=(f"{cur_year}  "
              + (f"{_cur_val:.1f}°C" if absolute else f"{_cur_val:+.1f}°C")),
        showarrow=False, xanchor='left', xshift=8, yshift=8,
        font=dict(size=13, color=cur_color, weight='bold'),
        bgcolor=('rgba(21, 24, 28, 0.75)' if dark_mode
                 else 'rgba(251, 250, 247, 0.75)'))
    for yr, hl in _NINO_HIGHLIGHTS.items():
        g = df[df['year'] == yr]
        if g.empty or yr == cur_year:
            continue
        i = int(np.argmax(g['doy'].values > hl['label_doy']))
        fig.add_annotation(
            x=float(g['doy'].iloc[i]), y=float(g['anom'].iloc[i]),
            text=str(yr), showarrow=False, yshift=10,
            font=dict(size=11, color=hl[mode], weight='bold'))

    fig.update_layout(
        xaxis=dict(title='', tickvals=_NINO_MONTH_STARTS,
                   ticktext=_NINO_MONTHS, range=[1, 366], showgrid=False),
        yaxis=dict(title=(f'{idx_label} SST (°C)' if absolute else
                          f'{idx_label} anomaly (°C, vs centered 30-yr '
                          'climatology)'),
                   range=[(min(-2.8, float(df['anom'].min()) - 0.2)
                           if show_bands
                           else float(df['anom'].min()) - 0.35), y_max]),
        template=theme['template'],
        showlegend=False,
        height=500,
        hovermode='closest',
        # Fixed font color: Plotly otherwise colors hover text by trace,
        # and the gray year-lines are unreadable on the dark background.
        hoverlabel=dict(bgcolor=theme['paper_color'],
                        bordercolor=theme['grid_color'],
                        font=dict(color=theme['text_color'])),
        margin=dict(l=60, r=30, t=30, b=40),
    )
    return fig


# ---------------------------------------------------------------------------
# Peak-intensity histogram + per-model lollipop
# ---------------------------------------------------------------------------

# Peak window: Jul of the forecast year through Feb of the next, so boreal-
# winter peaks that land in Jan/Feb are not truncated (Nov 2026 inits put
# ~30-60% of CMCC/DWD/JMA/CESM1 member peaks in Jan-Feb 2027; none in Mar).
PEAK_START_MONTH, PEAK_END_MONTH = 7, 2


def peak_window_label(year: int) -> str:
    return (f"{pd.Timestamp(year, PEAK_START_MONTH, 1):%b} {year}–"
            f"{pd.Timestamp(year + 1, PEAK_END_MONTH, 1):%b} {year + 1}")


def compute_member_peaks(forecast_df, index_mode="oni", obs_df=None) -> pd.DataFrame:
    """One row per (model, member): the member's peak value and peak month
    over Jul of the event year through Feb of the next.

    The trajectory is the observed monthly index for completed months,
    followed by the member's forecast for the months after the last
    observed one. Without the observed part no member could peak before its
    first forecast month: CFSv2 runs from November start in December, so a
    member that only declines was recorded as "peaking in December"
    (2026-11-24: 32% of CFSv2 and 80% of CCSM4 members never exceed the
    observed October value). ``peak_observed`` marks those members.

    Members must run through at least Dec (the climatological peak) so a
    horizon ending early can't truncate the peak. The test is "reaches Dec",
    not "contains Nov/Dec": runs that start after Nov (CFSv2 E3 and SINTEX-F
    from Nov inits begin in Dec; CFSv2 from Dec inits begins in Jan) still
    count. A member whose horizon ends in Dec (summer-init C3S) can still
    miss a Jan-Feb peak that longer-range models see."""
    meta = _index_meta(index_mode)
    fdf = _swap_to_nino34(forecast_df, meta["col"])
    mega = _build_mega_df(_get_forecast_only(fdf))
    if mega.empty:
        return pd.DataFrame()
    # Event year: runs made Jan-Mar stay on the event that peaked the
    # previous winter rather than jumping to a window they barely reach.
    latest = pd.to_datetime(mega["init_date"]).max()
    year = latest.year - 1 if latest.month <= 3 else latest.year
    start = f"{year}-{PEAK_START_MONTH:02d}"
    end = f"{year + 1}-{PEAK_END_MONTH:02d}"

    # Observed months in the window (same series the plume panel plots).
    obs_val, obs_month, obs_last = None, None, None
    try:
        if obs_df is None:
            obs_df = get_recent_observed(n_months=24)
        o = obs_df.dropna(subset=[meta["col"]]).copy()
        o["tm"] = pd.to_datetime(o["date"]).dt.strftime("%Y-%m")
        o = o[o["tm"].between(start, end)]
        if not o.empty:
            i = o[meta["col"]].idxmax()
            obs_val, obs_month = float(o.loc[i, meta["col"]]), o.loc[i, "tm"]
            obs_last = o["tm"].max()
    except Exception as e:
        logger.warning(f"Observed months unavailable for peak panel: {e}")

    m = mega[(mega["member_id"] != "mean")
             & (mega["target_month"].between(start, end))
             & (mega["nino34_anom"].notna())].copy()
    if m.empty:
        return pd.DataFrame()
    reach = m.groupby(["model", "member_id"])["target_month"].max()
    ok = reach[reach >= f"{year}-12"].index
    if not len(ok):
        return pd.DataFrame()
    m = m.set_index(["model", "member_id"]).loc[ok].reset_index()
    if obs_last is not None:        # observations supersede forecasts
        m = m[m["target_month"] > obs_last]
        if m.empty:
            return pd.DataFrame()
    i = m.groupby(["model", "member_id"])["nino34_anom"].idxmax()
    peaks = m.loc[i, ["model", "member_id", "target_month",
                      "nino34_anom"]].rename(
        columns={"nino34_anom": "peak", "target_month": "peak_month"})
    peaks["peak_observed"] = False
    if obs_val is not None:
        past = peaks["peak"] < obs_val
        peaks.loc[past, "peak"] = obs_val
        peaks.loc[past, "peak_month"] = obs_month
        peaks.loc[past, "peak_observed"] = True
    peaks["year"] = year
    return peaks.reset_index(drop=True)


def era_relative_monthly(obs: pd.DataFrame, col: str = "nino34_anom") -> pd.Series:
    """Re-express a fixed-baseline monthly index as era-relative anomalies:
    each year is measured against the mean of the same calendar month over a
    centered 30-year window, clamped at the record edges and never including
    the current (incomplete) year — the same rule as the daily year-lines
    (src.nino_daily.era_relative_anomalies). Returns a Series indexed by
    month Period, complete years only."""
    df = obs.dropna(subset=[col]).copy()
    df["year"] = df["year"].astype(int); df["month"] = df["month"].astype(int)
    y0, y_cur = int(df["year"].min()), int(df["year"].max())
    y1c = y_cur - 1                       # last complete year
    wide = df[df["year"] <= y1c].pivot_table(index="year", columns="month", values=col)
    out = {}
    for _, r in df[df["year"] <= y1c].iterrows():
        yr, mo = int(r["year"]), int(r["month"])
        lo = int(np.clip(yr - 15, y0, y1c - 29))
        clim = wide.loc[lo:lo + 29, mo].mean()
        out[pd.Period(f"{yr}-{mo:02d}", "M")] = float(r[col]) - float(clim)
    return pd.Series(out).sort_index()


def _record_peak(index_mode: str,
                 event_year: int | None = None) -> tuple[float, str] | tuple[None, None]:
    """Peak observed MONTHLY value of this index and an event label.

    ONI: NOAA CPC's monthly Niño 3.4 (the same series the plume and
    historical panels plot), re-expressed on the era-relative convention so
    the record is judged against its own era (a higher, more conservative
    bar than the fixed 1991–2020 baseline). Until 2026-09-10 this used our
    own daily OISSTv2.1 box mean instead, which ran ~0.09 °C warmer than
    CPC's product for Nov 2015 (2.86 vs 2.77 here). RONI uses NOAA's scaled
    monthly rNINO3.4 as published.

    ``event_year``: only months before July of that year count, so the event
    being forecast is never compared with itself."""
    def before_event(o):
        if event_year is None:
            return o
        return o[o["year"] * 100 + o["month"] < event_year * 100 + PEAK_START_MONTH]

    try:
        if index_mode == "roni":
            obs = before_event(pd.read_csv(OBSERVED_DIR / "rnino_monthly.csv"))
            i = obs["rnino34"].idxmax()
            val = float(obs.loc[i, "rnino34"])
            yr, mo = int(obs.loc[i, "year"]), int(obs.loc[i, "month"])
        else:
            obs = before_event(pd.read_csv(OBSERVED_DIR / "nino34_monthly.csv"))
            monthly = era_relative_monthly(obs, "nino34_anom")
            p = monthly.idxmax()
            val = float(monthly.max())
            yr, mo = p.year, p.month
        if mo <= 6:
            yr -= 1
        return val, f"{yr}–{str(yr + 1)[2:]} record ({val:.2f}°C)"
    except Exception as e:
        logger.warning(f"Record peak lookup failed: {e}")
        return None, None


def create_enso_peak_lollipop(forecast_df, dark_mode=False,
                              index_mode="oni") -> go.Figure:
    """Forecast peak intensity: model-weighted histogram of each ensemble
    member's Jul–Feb peak, observed months included (top) + per-model median/10–90% lollipops
    (bottom). Single shared x-axis; y domains split the two panels."""
    theme = get_theme(dark_mode)
    meta = _index_meta(index_mode)
    fig = go.Figure()

    peaks = compute_member_peaks(forecast_df, index_mode)
    if peaks.empty:
        # Normal each spring: the last peak window is fully observed and no
        # forecast yet reaches the following December.
        text = (f"No {meta['short']} forecast data available"
                if forecast_df is None or forecast_df.empty else
                "No forecast currently covers an upcoming El Niño peak season.<br>"
                "This panel returns when the seasonal models reach next December.")
        fig.update_layout(template=theme["template"], height=460,
                          xaxis=dict(visible=False), yaxis=dict(visible=False))
        fig.add_annotation(text=text, x=0.5, y=0.5, xref="paper", yref="paper",
                           showarrow=False, font=dict(size=15, color=theme["text_color"]))
        return fig

    year = int(peaks["year"].iloc[0])
    members = peaks.copy()
    counts = members.groupby("model").size()
    members["weight"] = members["model"].map(lambda x: 1.0 / counts[x])
    vals = members["peak"].values
    w = members["weight"].values
    wmedian = _weighted_quantile(vals, w, 0.50)
    p10 = _weighted_quantile(vals, w, 0.10)
    p90 = _weighted_quantile(vals, w, 0.90)
    rec_val, rec_label = _record_peak(index_mode, year)

    fg_soft = '#9a958d' if dark_mode else '#8a857c'
    hist_color = '#e4572e' if dark_mode else '#d94f25'
    median_color = '#f5b841' if dark_mode else '#a87408'
    record_color = '#7cc7e8' if dark_mode else '#2a7fa8'

    x_min = max(0.0, float(np.floor((vals.min() - 0.15) * 4) / 4))
    x_max = float(vals.max()) + 0.75

    # Category bands span both panels (paper yref)
    band_alphas = ((0.035, 0.055, 0.075, 0.10) if dark_mode
                   else (0.030, 0.050, 0.070, 0.095))
    edges = [0.5, 1.0, 1.5, 2.0, x_max]
    for i, a in enumerate(band_alphas):
        # explicit paper yref: a bare add_vrect binds to the first y-axis,
        # which only spans the lollipop panel's domain
        fig.add_shape(type='rect', x0=max(edges[i], x_min), x1=edges[i + 1],
                      xref='x', yref='paper', y0=0, y1=0.97, line_width=0,
                      fillcolor=f'rgba(228, 87, 46, {a})', layer='below')
    for cx, name in [(0.75, "WEAK"), (1.25, "MODERATE"), (1.75, "STRONG"),
                     ((2.0 + x_max) / 2, "VERY STRONG")]:
        if cx < x_min + 0.1:
            continue
        fig.add_annotation(x=cx, y=1.03, yref='paper', text=name,
                           showarrow=False,
                           font=dict(size=9, color=fg_soft))

    # -- top: model-weighted histogram of member peaks (y2 domain) --------
    bins = np.arange(x_min, x_max + 0.2, 0.2)
    hist, bin_edges = np.histogram(vals, bins=bins, weights=w)
    hist = hist / w.sum()   # → share of model-weighted members
    centers = bin_edges[:-1] + 0.1
    fig.add_trace(go.Bar(
        x=centers, y=hist, width=0.19, yaxis='y2',
        marker=dict(color=hist_color,
                    line=dict(color=theme['paper_color'], width=1)),
        customdata=np.stack([bin_edges[:-1], bin_edges[1:]], axis=1),
        hovertemplate=('%{customdata[0]:.1f}–%{customdata[1]:.1f}°C: '
                       '%{y:.0%} of members<extra></extra>'),
        showlegend=False,
    ))

    # -- bottom: per-model lollipops (categorical y domain) ---------------
    def _modal_month(s: pd.Series) -> str:
        return pd.Timestamp(s.mode().iloc[0] + "-01").strftime("%b")

    stats = (members.groupby("model")
             .agg(median=("peak", "median"),
                  p10=("peak", lambda s: float(np.percentile(s, 10))),
                  p90=("peak", lambda s: float(np.percentile(s, 90))),
                  n=("peak", "size"),
                  month=("peak_month", _modal_month),
                  ym=("peak_month", lambda s: s.mode().iloc[0]),
                  n_obs=("peak_observed", "sum"))
             .sort_values("median"))

    obs_months = set(members.loc[members["peak_observed"], "peak_month"])
    for model, row in stats.iterrows():
        c = MEGA_COLORS.get(model, "#888888")
        # modal peak month already observed: past tense, not a forecast
        verb = "peaked" if row["ym"] in obs_months else "peaks"
        seen = (f"<br>{int(row['n_obs'])} of {int(row['n'])} members stay "
                f"below the observed peak" if row["n_obs"] else "")
        fig.add_trace(go.Scatter(
            x=[row["p10"], row["p90"]], y=[model, model], mode="lines",
            line=dict(color=c, width=6), opacity=0.45,
            hoverinfo="skip", showlegend=False,
        ))
        fig.add_trace(go.Scatter(
            x=[row["median"]], y=[model], mode="markers",
            marker=dict(size=13, color=c,
                        line=dict(color=theme['paper_color'], width=2)),
            hovertemplate=(f"{model} ({int(row['n'])} members)<br>"
                           f"median peak {row['median']:.2f}°C "
                           f"(10–90%: {row['p10']:.2f}–{row['p90']:.2f})<br>"
                           f"most often {verb} in {row['month']}{seen}"
                           "<extra></extra>"),
            showlegend=False,
        ))
        fig.add_annotation(
            x=row["p90"], y=model, xshift=10, xanchor='left',
            text=f"{row['median']:.1f} · {verb} {row['month']}",
            showarrow=False, font=dict(size=10, color=fg_soft))

    # -- reference lines (span both panels) --------------------------------
    fig.add_shape(type='line', x0=wmedian, x1=wmedian, y0=0, y1=1,
                  yref='paper', line=dict(color=median_color, width=2.2,
                                          dash='dash'))
    # anchored to the panel's right edge, where the histogram tail is
    # short, rather than to the line (which sits among the tallest bars)
    fig.add_annotation(
        x=0.99, xref='paper', y=0.955, yref='paper', xanchor='right',
        yanchor='top', align='right', showarrow=False,
        text=(f"<b>Weighted median  {wmedian:.1f}°C</b><br>"
              f"<span style='font-size:11px;color:{fg_soft}'>10–90% of "
              f"members: {p10:.1f}–{p90:.1f}°C</span>"),
        font=dict(size=14, color=median_color))
    if rec_val is not None:
        fig.add_shape(type='line', x0=rec_val, x1=rec_val, y0=0, y1=1,
                      yref='paper', line=dict(color=record_color, width=1.6,
                                              dash='dot'))
        fig.add_annotation(x=rec_val, y=0.63, yref='paper', xshift=-6,
                           xanchor='right', yanchor='bottom', textangle=-90,
                           text=rec_label, showarrow=False,
                           font=dict(size=10.5, color=record_color))

    fig.update_layout(
        template=theme["template"],
        height=620,
        showlegend=False,
        xaxis=dict(
            title=(f"Peak {meta['short']} anomaly, {peak_window_label(year)} (°C)"),
            range=[x_min, x_max], dtick=0.5, hoverformat='.2f',
        ),
        # Per-point hover: the template's 'x unified' mode would add a header
        # with the raw x coordinate (e.g. 3.8666667) above the rounded text.
        hovermode='closest',
        yaxis=dict(   # lollipop panel
            domain=[0, 0.56], type='category',
            categoryorder='array', categoryarray=stats.index.tolist(),
        ),
        yaxis2=dict(  # histogram panel
            domain=[0.62, 0.97], showticklabels=False,
            title=dict(text='Share of members', font=dict(size=11)),
        ),
        hoverlabel=dict(bgcolor=theme["paper_color"],
                        bordercolor=theme["grid_color"],
                        font=dict(color=theme["text_color"])),
        margin=dict(l=110, r=30, t=40, b=50),
        bargap=0,
    )
    return fig


# ---------------------------------------------------------------------------
# Static image generation
# ---------------------------------------------------------------------------

def generate_enso_static_images(forecast_df, obs_df, assets_dir):
    """Render 24 static PNGs: 6 plots × 2 themes × 2 indices (ONI / RONI)."""
    assets_dir = Path(assets_dir)
    assets_dir.mkdir(parents=True, exist_ok=True)

    # (name, figure factory, height, width) — box distribution and strength
    # probs render side by side in the layout, so they export squarer.
    _nino_hist = load_nino34_history()
    plot_configs = [
        ("nino34_daily_years",
         lambda dm, idx: create_nino34_daily_years(_nino_hist, dm, index_mode=idx),
         500, 1200),
        ("enso_mega_plume",
         lambda dm, idx: create_enso_mega_plume(forecast_df, obs_df, dm, index_mode=idx),
         550, 1200),
        ("enso_box_distribution",
         lambda dm, idx: create_enso_box_distribution(forecast_df, dm, index_mode=idx),
         550, 780),
        ("enso_peak_lollipop",
         lambda dm, idx: create_enso_peak_lollipop(forecast_df, dm, index_mode=idx),
         620, 1200),
        ("enso_historical",
         lambda dm, idx: create_enso_historical_context(forecast_df, dm, index_mode=idx),
         450, 1200),
        ("enso_strength_probs",
         lambda dm, idx: create_enso_strength_probs(forecast_df, dm, index_mode=idx),
         550, 780),
    ]

    for index_mode in INDEX_MODES:
        for dark_mode in [True, False]:
            mode = "dark" if dark_mode else "light"
            for name, create_func, height, width in plot_configs:
                # Backwards-compat filename for ONI: keep `{name}_{mode}.png`
                # so the dashboard doesn't need to special-case the legacy
                # default. RONI gets a `_roni_{mode}.png` suffix.
                if index_mode == "oni":
                    filename = f"{name}_{mode}.png"
                else:
                    filename = f"{name}_roni_{mode}.png"
                filepath = assets_dir / filename
                try:
                    logger.info(f"Generating {filename}...")
                    fig = create_func(dark_mode, index_mode)
                    fig.write_image(str(filepath), width=width, height=height, scale=2)
                except Exception as e:
                    logger.error(f"Failed to generate {filename}: {e}")


# ---------------------------------------------------------------------------
# Coupling observations: SOI + trade winds, warm water volume (monthly)
# ---------------------------------------------------------------------------

_COUPLING_START = "1990-01-01"   # matches section 04 "In context"


def _padded_time_range(*series, start=_COUPLING_START, left_days=90, right_days=150):
    """Explicit x range for monthly time panels. Plotly's autorange puts the
    last point exactly on the plot edge for line traces (no padding), which
    clipped the newest month and left its hover target on the boundary."""
    last = max(pd.Timestamp(x.index.max()) for x in series if x is not None and len(x))
    return [pd.Timestamp(start) - pd.Timedelta(days=left_days),
            last + pd.Timedelta(days=right_days)]


def _sign_colors(dark_mode):
    """Warm (El Niño-like) / cool (La Niña-like) pair used across the tab."""
    return (('#e4572e', '#7cc7e8') if dark_mode else ('#d94f25', '#2a7fa8'))


def create_soi_trade_winds(obs_df, dark_mode=False, start=_COUPLING_START) -> go.Figure:
    """Two stacked panels on one time axis (no dual axis): the Southern
    Oscillation Index as sign-coloured bars, and the CPC 850 hPa trade-wind
    anomaly indices for the west / central / east equatorial Pacific.
    Positive wind anomaly = stronger easterly trades; negative = weakened
    trades, the atmospheric signature of El Niño. Monthly products."""
    from plotly.subplots import make_subplots
    theme = get_theme(dark_mode)
    warm, cool = _sign_colors(dark_mode)
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                        row_heights=[0.42, 0.58], vertical_spacing=0.09)
    if obs_df is None or obs_df.empty:
        fig.update_layout(template=theme['template'])
        return fig
    df = obs_df[obs_df.index >= start]

    soi = df['soi'].dropna()
    fig.add_trace(go.Bar(
        x=soi.index, y=soi.values, name='SOI',
        marker_color=[warm if v < 0 else cool for v in soi.values],
        marker_line_width=0,
        hovertemplate='SOI %{y:+.1f}<extra></extra>'), row=1, col=1)

    wind_colors = {'wind_wpac': '#c9a227' if dark_mode else '#b58a00',
                   'wind_cpac': warm,
                   'wind_epac': '#a29bfe' if dark_mode else '#6c5ce7'}
    for col, label in WIND_LABELS_SHORT.items():
        if col not in df:
            continue
        s = df[col].dropna()
        fig.add_trace(go.Scatter(
            x=s.index, y=s.values, mode='lines', name=label,
            line=dict(color=wind_colors[col], width=2.0 if col == 'wind_cpac' else 1.2),
            opacity=1.0 if col == 'wind_cpac' else 0.85,
            hovertemplate=f'{label} ({WIND_SPANS[col]}) ' + '%{y:+.1f} m/s<extra></extra>'), row=2, col=1)

    fg_soft = '#9a958d' if dark_mode else '#8a857c'
    for r in (1, 2):
        fig.add_hline(y=0, line_color=fg_soft, line_width=1, opacity=0.6, row=r, col=1)
    # Reading aids, placed in the margins so they don't collide with data.
    # (paper refs only — passing row/col would re-map x=0.005 onto the date
    # axis and drag the range back to 1970)
    for ytop, txt in ((0.585, 'negative = El Niño-like'),
                      (0.035, 'negative = weakened trades (El Niño-like)')):
        fig.add_annotation(xref='paper', yref='paper', x=0.005, y=ytop,
                           yanchor='bottom', xanchor='left', text=txt,
                           showarrow=False, font=dict(size=10, color=fg_soft))

    fig.update_yaxes(title_text='SOI (standardized)', row=1, col=1)
    fig.update_yaxes(title_text='850 hPa zonal wind anomaly (m/s)', row=2, col=1)
    xr = _padded_time_range(df, start=start)
    fig.update_xaxes(hoverformat='%b %Y', range=xr, row=2, col=1)
    fig.update_xaxes(hoverformat='%b %Y', range=xr, row=1, col=1)
    fig.update_layout(
        template=theme['template'], height=520, hovermode='x unified',
        bargap=0.15, showlegend=True,
        legend=dict(orientation='h', yanchor='bottom', y=1.02, x=0, font=dict(size=11)),
        margin=dict(l=60, r=30, t=48, b=40),
    )
    return fig


# Legend labels stay short for the half-width panel; the longitude spans
# live in the hover text and the caption.
WIND_LABELS_SHORT = {'wind_wpac': 'W Pacific trades',
                     'wind_cpac': 'C Pacific trades',
                     'wind_epac': 'E Pacific trades'}
WIND_SPANS = {'wind_wpac': '135°E–180°', 'wind_cpac': '175°W–140°W',
              'wind_epac': '135°W–120°W'}


def wwv_lead_correlation(wwv: pd.Series, nino: pd.Series, max_lag=12) -> tuple[float, int]:
    """Max Pearson r of corr(WWV(t), Niño3.4(t + k)) over k = 0..max_lag
    months, on the overlapping window. Returns (r, k)."""
    best = (float('nan'), 0)
    for k in range(max_lag + 1):
        shifted = nino.copy()
        shifted.index = shifted.index - pd.DateOffset(months=k)
        pair = pd.concat([wwv, shifted], axis=1, join='inner').dropna()
        if len(pair) < 60:
            continue
        r = float(pair.iloc[:, 0].corr(pair.iloc[:, 1]))
        if np.isnan(best[0]) or r > best[0]:
            best = (r, k)
    return best


def create_wwv_nino34(wwv: pd.Series, obs_monthly: pd.DataFrame, dark_mode=False,
                      start=_COUPLING_START) -> go.Figure:
    """Two stacked panels on one time axis: PMEL warm water volume anomaly
    (subsurface heat, 5°N–5°S, 120°E–80°W) above the observed monthly Niño
    3.4 anomaly. WWV leads the surface by two to three seasons (Meinen &
    McPhaden 2000); the lead correlation is computed from the plotted data."""
    from plotly.subplots import make_subplots
    theme = get_theme(dark_mode)
    warm, cool = _sign_colors(dark_mode)
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                        row_heights=[0.5, 0.5], vertical_spacing=0.09)
    if wwv is None or wwv.empty:
        fig.update_layout(template=theme['template'])
        return fig
    w = wwv[wwv.index >= start]
    nino = pd.Series(dtype=float)
    if obs_monthly is not None and not obs_monthly.empty and 'nino34_anom' in obs_monthly:
        n = obs_monthly.dropna(subset=['nino34_anom'])
        nino = pd.Series(n['nino34_anom'].values, index=pd.to_datetime(n['date']))
        nino = nino[nino.index >= start]

    teal = '#4ecdc4' if dark_mode else '#0f9d94'
    fig.add_trace(go.Scatter(
        x=w.index, y=w.clip(lower=0).values, mode='lines', name='WWV anomaly (excess warm water)',
        line=dict(color=warm, width=1.2), fill='tozeroy',
        fillcolor='rgba(228, 87, 46, 0.35)' if dark_mode else 'rgba(217, 79, 37, 0.30)',
        hoverinfo='skip'), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=w.index, y=w.clip(upper=0).values, mode='lines', name='WWV anomaly (deficit)',
        line=dict(color=cool, width=1.2), fill='tozeroy',
        fillcolor='rgba(124, 199, 232, 0.35)' if dark_mode else 'rgba(42, 127, 168, 0.28)',
        hoverinfo='skip'), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=w.index, y=w.values, mode='lines', name='WWV anomaly',
        line=dict(color=theme['text_color'], width=1.0), opacity=0.55, showlegend=False,
        hovertemplate='WWV %{y:+.2f} ×10¹⁴ m³<extra></extra>'), row=1, col=1)
    if not nino.empty:
        fig.add_trace(go.Scatter(
            x=nino.index, y=nino.values, mode='lines', name='Niño 3.4 anomaly (monthly)',
            line=dict(color=teal, width=2.0),
            hovertemplate='Niño 3.4 %{y:+.2f}°C<extra></extra>'), row=2, col=1)
        r, k = wwv_lead_correlation(w, nino)
        if not np.isnan(r):
            fig.add_annotation(
                xref='paper', yref='paper', x=0.005, y=0.99, xanchor='left', yanchor='top',
                text=(f"Warm water builds first: r = {r:.2f} with Niño 3.4 lagged "
                      f"{k} month{'s' if k != 1 else ''} ({w.index.min():%Y}–present)"),
                showarrow=False, font=dict(size=11, color=theme['text_color']),
                bgcolor=theme['paper_color'], opacity=0.9)
    fg_soft = '#9a958d' if dark_mode else '#8a857c'
    for r_ in (1, 2):
        fig.add_hline(y=0, line_color=fg_soft, line_width=1, opacity=0.6, row=r_, col=1)
    fig.update_yaxes(title_text='WWV anomaly (10¹⁴ m³)', row=1, col=1)
    fig.update_yaxes(title_text='Niño 3.4 anomaly (°C)', row=2, col=1)
    fig.update_xaxes(hoverformat='%b %Y',
                     range=_padded_time_range(w, nino, start=start))
    fig.update_layout(
        template=theme['template'], height=520, hovermode='x unified', showlegend=False,
        margin=dict(l=60, r=30, t=40, b=40),
    )
    return fig
