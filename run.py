#!/usr/bin/env python3
"""Main entry point for the Climate Dashboard application."""

import argparse
import logging
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from config import DATA_SOURCES, DATA_DIR, DASHBOARD_HOST, DASHBOARD_PORT, DEBUG_MODE
from src.scraper import load_or_fetch_data, fetch_era5_data
from src.dashboard import create_dashboard
from src.enso import create_combined_enso_dataset

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def update_ec46_forecast(force: bool = False) -> None:
    """Fetch ECMWF EC46 (extended-range) global-mean 2m temperature forecast.

    Skips quietly on failure so a transient Open-Meteo outage doesn't
    crash the daily cron — the dashboard already degrades gracefully if
    the forecast CSV is missing.
    """
    enso_root = str(Path(__file__).parent / "ENSO")
    if enso_root not in sys.path:
        sys.path.insert(0, enso_root)

    try:
        from enso_forecast.fetchers.ec46 import save_ec46
        save_ec46(force=force)
    except Exception as e:
        logger.error(f"Failed to fetch EC46 forecast: {e}")


def update_gsat_hybrid(fetch: bool = True) -> None:
    """Fetch any newly published C3S start (global-mean 2 m temperature) and
    recompute the hybrid annual projection. Never raises: the dashboard
    simply omits the shadow marker when the history file is missing."""
    try:
        if fetch:
            from src.c3s_gsat import update as fetch_c3s_gsat
            added = fetch_c3s_gsat()
            if added:
                logger.info("C3S GSAT: new starts for %s", ", ".join(added))
        from src.gsat_hybrid import HIDDEN_YEARS, update as update_projection
        out = update_projection()
        for _, r in out[~out["target_year"].isin(HIDDEN_YEARS)].iterrows():
            logger.info("C3S hybrid projection %d: %.2f +/- %.2f C (start %s, %d systems)",
                        r["target_year"], r["hybrid"], 2 * r["sigma"], r["init"], r["n_systems"])
    except Exception as e:
        logger.error(f"C3S hybrid annual projection failed: {e}")


def update_enso_forecasts(force: bool = False) -> None:
    """Fetch multi-model ENSO forecasts (CFS, NMME, C3S, IRI) and observed data."""
    enso_root = str(Path(__file__).parent / "ENSO")
    if enso_root not in sys.path:
        sys.path.insert(0, enso_root)

    from enso_forecast.fetchers.observed import save_observed
    from enso_forecast.fetchers.cfs import save_cfs
    from enso_forecast.fetchers.nmme import save_nmme
    from enso_forecast.fetchers.c3s import save_c3s
    from enso_forecast.fetchers.iri import save_iri
    from enso_forecast.fetchers.cansips import save_cansips
    from enso_forecast.fetchers.sintexf import save_sintexf
    from enso_forecast.config import FORECASTS_DIR

    sources = [
        ("observed", save_observed),
        ("CFS", save_cfs),
        ("NMME", save_nmme),
        ("C3S", save_c3s),
        ("CanSIPS", save_cansips),
        ("SINTEX-F", save_sintexf),
        ("IRI", save_iri),
    ]

    for name, fetch_fn in sources:
        try:
            # Monthly sources (NMME, C3S, CanSIPS, IRI): fetch only when a new
            # run is actually available, judged by the init_date INSIDE the
            # latest CSV — not its fetch-date filename, and deliberately NOT
            # gated on --force.
            #
            # Keying on the filename was wrong: a file fetched this calendar
            # month but holding last month's run (the new run wasn't posted yet
            # when the cron last ran) suppressed fetching for the rest of the
            # month, so the new run was never picked up once it appeared.
            #
            # Ignoring --force is intentional. The daily cron runs
            # `update --force` so ERA5 re-downloads in its ephemeral container,
            # but that flag used to also force these monthly fetchers every day
            # — re-pulling C3S (~30 min via CDS) needlessly, since these sources
            # only change monthly. Keying the skip on init_date instead picks up
            # a new monthly run within a day of posting while keeping same-month
            # days cheap. (CFS/observed aren't here, so they still refresh daily;
            # ERA5 still honors --force above.)
            #
            # Skip only when the latest CSV is already on the current run's
            # initialization. The freshness floor is per-convention:
            #   - NMME/C3S/IRI stamp the run issued in month M as init M-01,
            #     so anything < the 1st of this month is stale.
            #   - CanSIPS stamps the run issued in month M as init = the LAST
            #     DAY of M-1 (end-of-month initial conditions). The floor is
            #     therefore the day before the 1st of this month — comparing
            #     against the 1st would misread the current run as stale and
            #     re-download the same gribs every day all month.
            # "Any init below the floor" keeps re-fetching while C3S's panel
            # trickles in over ~10 days. To force-repull a current run (e.g.
            # after a bad fetch), delete the source's latest CSV so this
            # guard falls through.
            if name in ("NMME", "C3S", "CanSIPS", "IRI", "SINTEX-F"):
                src_dir = FORECASTS_DIR / name
                existing = sorted(src_dir.glob("*.csv")) if src_dir.exists() else []
                if existing:
                    import pandas as pd
                    month_start = date.today().replace(day=1)
                    if name == "CanSIPS":
                        floor_init = (month_start - timedelta(days=1)).isoformat()
                    else:
                        floor_init = month_start.isoformat()
                    try:
                        latest = pd.read_csv(existing[-1])
                    except Exception:
                        latest = None
                    if latest is not None and not latest.empty and "init_date" in latest.columns:
                        inits = latest["init_date"].astype(str)
                        # NMME: a model absent from the file entirely (rather
                        # than carried on last month's run) must also refetch.
                        absent = []
                        if name == "NMME" and "model" in latest.columns:
                            from enso_forecast.fetchers.nmme import NMME_MODEL_DISPLAY
                            absent = sorted(set(NMME_MODEL_DISPLAY.values())
                                            - set(latest["model"]))
                            if absent:
                                logger.info(f"NMME missing {', '.join(absent)} — fetching")
                        if not absent and not (inits < floor_init).any():
                            logger.info(
                                f"{name} already on current init "
                                f"({inits.max()}), skipping"
                            )
                            continue
                        if (inits < floor_init).any():
                            logger.info(
                                f"{name} latest init {inits.min()} predates "
                                f"{floor_init} — fetching for new run"
                            )
                    # No init_date / empty / unreadable file: fall through and fetch.

            logger.info(f"Fetching {name} ENSO data...")
            fetch_fn(force=force)

            # Clean up old dated CSVs, keep only the latest
            # Only clean up if the latest file has real data (> 10 bytes)
            if name != "observed":  # observed uses fixed filenames
                src_dir = FORECASTS_DIR / name
                csvs = sorted(src_dir.glob("*.csv"))
                if len(csvs) > 1 and csvs[-1].stat().st_size > 10:
                    for old in csvs[:-1]:
                        old.unlink()
                        logger.info(f"Removed old {name} file: {old.name}")

        except Exception as e:
            logger.error(f"Failed to fetch {name}: {e}")


def update_ec46(force: bool = True) -> None:
    """Evening EC46 refresh (own cron, 22:00 UTC): fetch the same-day run —
    Open-Meteo rolls it out at ~20:30 UTC, after the main 16:30 UTC run has
    started — then rebuild the skill plot and blend calibration from the
    archive and re-render the two daily-anomaly static images that carry
    the forecast tail. Everything else (ERA5, ENSO, CSV exports) is left to
    the main run."""
    logger.info("Fetching ECMWF EC46 GSAT forecast...")
    update_ec46_forecast(force=force)

    logger.info("Rebuilding EC46 forecast-skill plot...")
    try:
        from src.ec46_skill import make_plot as make_ec46_skill_plot
        make_ec46_skill_plot()
    except Exception as e:
        logger.error(f"EC46 skill plot failed: {e}")

    logger.info("Updating monthly-blend calibration...")
    try:
        from src.monthly_blend import update_calibration
        update_calibration()
    except Exception as e:
        logger.error(f"Monthly-blend calibration failed: {e}")

    logger.info("Re-rendering daily-anomaly static images...")
    try:
        from src.dashboard import create_daily_anomalies_plot
        source = DATA_SOURCES["era5_global"]
        df = load_or_fetch_data(source["url"], source["local_file"])
        assets_dir = Path(__file__).parent / 'assets' / 'images'
        for dark_mode in (True, False):
            fig = create_daily_anomalies_plot(df, dark_mode)
            name = f"daily_anomalies_{'dark' if dark_mode else 'light'}.png"
            fig.write_image(str(assets_dir / name), width=1200, height=500, scale=2)
            logger.info(f"Generated {name}")
    except Exception as e:
        logger.error(f"Daily-anomaly images failed: {e}")


def update_data(force: bool = False, ec46: bool = True) -> None:
    """Update all data sources. ``ec46=False`` leaves the EC46 forecast to
    its own evening cron (see :func:`update_ec46`)."""
    logger.info("Updating data sources...")

    # Update ERA5 data
    for name, source in DATA_SOURCES.items():
        logger.info(f"Updating {name}...")
        if force:
            fetch_era5_data(source["url"], source["local_file"])
        else:
            load_or_fetch_data(source["url"], source["local_file"])

    # Fetch multi-model ENSO forecasts
    logger.info("Fetching ENSO multi-model forecasts...")
    try:
        update_enso_forecasts(force=force)
    except Exception as e:
        logger.error(f"ENSO forecast fetch failed: {e}")

    # Daily Niño 3.4 / RONI from OISSTv2.1 (drives the "daily index" status
    # on the dashboard cards). Requires the committed climatology CSV.
    # Always incremental: the 21-day overlap refetch already replaces NRT
    # days with final data, and a forced full rebuild via the NCEI
    # fallback means 560+ file downloads (rebuild via
    # `python -m src.nino_daily --force` if ever needed).
    logger.info("Updating daily Niño 3.4 / RONI from OISST...")
    try:
        from src.nino_daily import update_nino34_daily
        update_nino34_daily(force=False)
    except Exception as e:
        logger.error(f"Daily Niño 3.4 update failed: {e}")

    # Monthly ENSO coupling observations (CPC SOI + 850 hPa trade winds,
    # PMEL warm water volume) for the ENSO tab's "Is it coupled?" section.
    # Tiny text files; re-pulled every few days or when last month is missing.
    logger.info("Updating monthly ENSO coupling observations...")
    try:
        from src.enso_obs import update_enso_observations
        update_enso_observations(force=force)
    except Exception as e:
        logger.error(f"ENSO coupling observations update failed: {e}")

    # Experimental annual projection from C3S seasonal forecasts (shadow line
    # on the annual projection plot). New starts are published around the
    # 10th; on other days only the cheap recompute runs.
    logger.info("Updating C3S hybrid annual projection...")
    update_gsat_hybrid()

    # Fetch ECMWF EC46 global-mean GSAT forecast (drives the daily-anomaly
    # plot's 46-day forecast tail). The scheduled runs pass ec46=False and
    # leave this to the 22:00 UTC `update-ec46` cron, which lands after
    # Open-Meteo's ~20:30 UTC rollout of the same-day run; a fetch from
    # the 16:30 UTC run straddles that rollout and mixes two runs.
    if ec46:
        logger.info("Fetching ECMWF EC46 GSAT forecast...")
        update_ec46_forecast(force=force)
    else:
        logger.info("Skipping EC46 fetch (--no-ec46); evening cron owns it")

    # Refresh the EC46 skill-tracking plot (past forecasts vs. observed).
    # Output lives under forecast_skill/ and is committed by the daily
    # cron; not surfaced in the dashboard layout.
    logger.info("Rebuilding EC46 forecast-skill plot...")
    try:
        from src.ec46_skill import make_plot as make_ec46_skill_plot
        make_ec46_skill_plot()
    except Exception as e:
        logger.error(f"EC46 skill plot failed: {e}")

    # Refresh the ENSO multi-model plume skill plots (past plumes vs. observed
    # Niño3.4 / rNiño3.4). Archives the current month's plume from the live
    # forecasts once its runs are in (maturity auto-detected, day-of-month
    # fallback), then regenerates the figures — so they update on a monthly
    # cadence. Output lives under forecast_skill/ and is committed by the cron;
    # not surfaced in the dashboard layout. Reads live CSVs + committed
    # archives only (no git history), so it works under shallow CI checkouts.
    logger.info("Updating ENSO forecast-skill plots...")
    try:
        from src.enso_skill import update_enso_skill
        update_enso_skill()
    except Exception as e:
        logger.error(f"ENSO skill plots failed: {e}")

    # Update ENSO data
    logger.info("Updating ENSO data...")
    try:
        import pandas as pd
        enso_file = DATA_DIR / "enso_combined.csv"
        snapshot_file = DATA_DIR / "last_enso_forecast_snapshot.csv"
        snapshot_file_roni = DATA_DIR / "last_enso_forecast_snapshot_roni.csv"

        create_combined_enso_dataset(enso_file)

        # Build multi-model mean forecast (same data the prediction model uses)
        from src.enso_plots import load_enso_forecast_data, build_enso_combined
        ef, eo, oni = load_enso_forecast_data()
        enso_combined = build_enso_combined(oni, ef, eo)
        enso_combined_roni = build_enso_combined(oni, ef, eo, index_mode="roni")

        # Extract forecast-only rows as the snapshot for each index
        new_forecast = enso_combined[enso_combined['is_forecast']][['year', 'month', 'oni']].copy()
        new_forecast['oni'] = new_forecast['oni'].round(3)
        new_forecast = new_forecast.sort_values(['year', 'month']).reset_index(drop=True)

        new_forecast_roni = enso_combined_roni[enso_combined_roni['is_forecast']][['year', 'month', 'roni']].copy()
        new_forecast_roni['roni'] = new_forecast_roni['roni'].round(3)
        new_forecast_roni = new_forecast_roni.sort_values(['year', 'month']).reset_index(drop=True)

        # Guard: don't save empty snapshots (fetch failure)
        if new_forecast.empty:
            logger.warning("ENSO forecast snapshot is empty — skipping snapshot update")
        else:
            # Load previous snapshot
            old_snapshot = None
            if snapshot_file.exists():
                old_snapshot = pd.read_csv(snapshot_file)
                if old_snapshot.empty or 'oni' not in old_snapshot.columns:
                    old_snapshot = None
                else:
                    old_snapshot['oni'] = old_snapshot['oni'].round(3)
                    old_snapshot = old_snapshot.sort_values(['year', 'month']).reset_index(drop=True)

            if old_snapshot is None:
                new_forecast.to_csv(snapshot_file, index=False)
                logger.info("Multi-model ENSO forecast snapshot initialised (first run)")
            else:
                # Compare forecast values on months present in both snapshots;
                # only flag a change if the largest monthly shift exceeds 0.1 °C
                # (avoids spurious stars from daily numerical drift).
                # Only consider months with ≥3 models (build_enso_combined
                # already filters to these, but guard against edge cases).
                merged = old_snapshot.merge(new_forecast, on=['year', 'month'],
                                           suffixes=('_old', '_new'))
                if len(merged) > 0:
                    max_diff = (merged['oni_new'] - merged['oni_old']).abs().max()
                    forecast_changed = max_diff >= 0.1
                else:
                    # No overlapping months — likely a major composition change
                    forecast_changed = True

                if forecast_changed:
                    new_forecast.to_csv(snapshot_file, index=False)
                    updates_file = DATA_DIR / "enso_forecast_updates.csv"
                    today_str = datetime.now().strftime('%Y-%m-%d')
                    if updates_file.exists():
                        updates_df = pd.read_csv(updates_file)
                        if today_str not in updates_df['date'].values:
                            updates_df = pd.concat(
                                [updates_df, pd.DataFrame({'date': [today_str]})],
                                ignore_index=True
                            )
                            updates_df.to_csv(updates_file, index=False)
                            logger.info(f"ENSO multi-model forecast changed — recorded update on {today_str}")
                    else:
                        pd.DataFrame({'date': [today_str]}).to_csv(updates_file, index=False)
                        logger.info(f"ENSO multi-model forecast changed — recorded update on {today_str}")
                else:
                    logger.info("Multi-model ENSO forecast unchanged")

        # rONI snapshot: unconditionally refresh each cron run (no
        # change-detection logic — that lives on the ONI snapshot since
        # the dashboard's "forecast updated" indicator is driven there).
        if new_forecast_roni.empty:
            logger.warning("rONI ENSO forecast snapshot is empty — skipping")
        else:
            new_forecast_roni.to_csv(snapshot_file_roni, index=False)
            logger.info("Multi-model rONI ENSO forecast snapshot saved (%d rows)",
                        len(new_forecast_roni))
    except Exception as e:
        logger.error(f"Failed to update ENSO data: {e}")

    # Refresh the monthly-blend verification + calibration from the EC46
    # archive (before figures/CSVs so they use current calibration).
    logger.info("Updating monthly-blend calibration...")
    try:
        from src.monthly_blend import update_calibration
        update_calibration()
    except Exception as e:
        logger.error(f"Monthly-blend calibration failed: {e}")

    # Update projection history
    logger.info("Updating projection history...")
    try:
        from src.dashboard import load_and_update_projection_history
        import pandas as pd

        # Load the ERA5 data
        source = DATA_SOURCES["era5_global"]
        df = load_or_fetch_data(source["url"], source["local_file"])

        # Use multi-model mean ENSO forecast (not the IRI-based enso_combined.csv)
        # so projections are consistent with the annual prediction plot
        enso_proj = None
        try:
            from src.enso_plots import load_enso_forecast_data, build_enso_combined
            ef, eo, oni = load_enso_forecast_data()
            enso_proj = build_enso_combined(oni, ef, eo)
        except Exception as enso_err:
            logger.warning(f"Could not load multi-model ENSO, falling back to combined: {enso_err}")
            if enso_file.exists():
                enso_proj = pd.read_csv(enso_file)
                enso_proj['date'] = pd.to_datetime(enso_proj['date'])

        # Generate/update projection history
        load_and_update_projection_history(df, enso_proj)
        logger.info("Projection history updated")
    except Exception as e:
        logger.error(f"Failed to update projection history: {e}")

    # Regenerate static plot images
    logger.info("Regenerating static plot images...")
    try:
        from src.dashboard import generate_all_static_images
        import pandas as pd

        # Load the ERA5 data
        source = DATA_SOURCES["era5_global"]
        df = load_or_fetch_data(source["url"], source["local_file"])

        # Load ENSO data from live multi-model forecast
        enso_df = None
        try:
            from src.enso_plots import load_enso_forecast_data, build_enso_combined
            ef, eo, oni = load_enso_forecast_data()
            enso_df = build_enso_combined(oni, ef, eo)
        except Exception as enso_err:
            logger.warning(f"Could not load multi-model ENSO for images: {enso_err}")
            enso_file = DATA_DIR / "enso_combined.csv"
            if enso_file.exists():
                enso_df = pd.read_csv(enso_file)
                enso_df['date'] = pd.to_datetime(enso_df['date'])

        # Generate all static images
        assets_dir = Path(__file__).parent / 'assets' / 'images'
        generate_all_static_images(df, assets_dir, enso_df)
        logger.info("Static images regenerated")
    except Exception as e:
        logger.error(f"Failed to regenerate static images: {e}")

    # Regenerate the per-plot CSV downloads (assets/data/) from the same data
    logger.info("Regenerating downloadable CSVs...")
    try:
        from src.export_data import generate_all_csv_exports
        source = DATA_SOURCES["era5_global"]
        df = load_or_fetch_data(source["url"], source["local_file"])
        enso_df = None
        try:
            from src.enso_plots import load_enso_forecast_data, build_enso_combined
            ef, eo, oni = load_enso_forecast_data()
            enso_df = build_enso_combined(oni, ef, eo)
        except Exception as enso_err:
            logger.warning(f"Could not load multi-model ENSO for CSVs: {enso_err}")
        generate_all_csv_exports(df, enso_df)
        logger.info("Downloadable CSVs regenerated")
    except Exception as e:
        logger.error(f"Failed to regenerate downloadable CSVs: {e}")

    # Update observational temperature records (for Models vs. Obs tab)
    update_obs_data(force=force)

    logger.info("Data update complete")


def update_obs_data(force: bool = False) -> None:
    """Fetch and cache the six temperature records (four observational,
    ERA5 and JRA-3Q) for the Models vs. Obs tab."""
    logger.info("Updating observational temperature records...")
    try:
        from src.models_vs_obs import fetch_obs_data
        from pathlib import Path
        cache_path = DATA_DIR / 'cmip' / 'combined_obs_1981_2010.csv'
        fetch_obs_data(cache_path=cache_path, force=force)
        logger.info("Observational data updated")
    except Exception as e:
        logger.error(f"Failed to update observational data: {e}")

    # Re-render the Models vs. Obs static PNGs from the refreshed observations.
    # Nothing called this before 2026-12-04, so the committed images stayed at
    # their last manual render (2026-07-01) while the interactive figures and
    # the obs CSV moved on.
    try:
        import pandas as pd
        from pathlib import Path
        from src.models_vs_obs import (load_cmip_ensemble, load_obs_data,
                                       generate_models_static_images)
        assets_dir = Path(__file__).parent / 'assets' / 'images'
        generate_models_static_images(load_obs_data(), pd.DataFrame(), pd.DataFrame(),
                                      load_cmip_ensemble('cmip6'), assets_dir)
    except Exception as e:
        logger.error(f"Failed to regenerate Models vs. Obs static images: {e}")


def run_dashboard(host: str = DASHBOARD_HOST, port: int = DASHBOARD_PORT,
                  debug: bool = DEBUG_MODE) -> None:
    """Run the dashboard server."""
    logger.info(f"Starting dashboard at http://{host}:{port}")

    # Load data
    source = DATA_SOURCES["era5_global"]
    df = load_or_fetch_data(source["url"], source["local_file"])

    # Create and run dashboard
    app = create_dashboard(df)
    app.run(host=host, port=port, debug=debug)


def main():
    parser = argparse.ArgumentParser(description="Climate Dashboard Application")
    subparsers = parser.add_subparsers(dest='command', help='Available commands')

    # Dashboard command
    dashboard_parser = subparsers.add_parser('dashboard', help='Run the dashboard server')
    dashboard_parser.add_argument('--host', default=DASHBOARD_HOST, help='Host to bind to')
    dashboard_parser.add_argument('--port', type=int, default=DASHBOARD_PORT, help='Port to bind to')
    dashboard_parser.add_argument('--no-debug', action='store_true', help='Disable debug mode')

    # Update command
    update_parser = subparsers.add_parser('update', help='Update data from sources')
    update_parser.add_argument('--force', action='store_true', help='Force refresh even if cache is current')
    update_parser.add_argument('--no-ec46', action='store_true',
                               help='Skip the EC46 fetch (the 22:00 UTC update-ec46 cron owns it)')

    # Evening EC46-only command (own cron; see update_ec46)
    ec46_parser = subparsers.add_parser('update-ec46',
                                        help='Fetch the same-day EC46 run and refresh its outputs')
    ec46_parser.add_argument('--no-force', action='store_true',
                             help='Skip the fetch if the newest file is <3 days old')

    # Run command (default - update and run dashboard)
    run_parser = subparsers.add_parser('run', help='Update data and run dashboard')
    run_parser.add_argument('--host', default=DASHBOARD_HOST, help='Host to bind to')
    run_parser.add_argument('--port', type=int, default=DASHBOARD_PORT, help='Port to bind to')

    args = parser.parse_args()

    if args.command == 'dashboard':
        run_dashboard(args.host, args.port, not args.no_debug)
    elif args.command == 'update':
        update_data(args.force, ec46=not args.no_ec46)
    elif args.command == 'update-ec46':
        update_ec46(force=not args.no_force)
    elif args.command == 'run' or args.command is None:
        update_data()
        host = getattr(args, 'host', DASHBOARD_HOST)
        port = getattr(args, 'port', DASHBOARD_PORT)
        run_dashboard(host, port, DEBUG_MODE)


if __name__ == "__main__":
    main()
