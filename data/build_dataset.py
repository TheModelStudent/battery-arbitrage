"""
Build the modeling dataset from the raw sources — the single command that turns
free public APIs into the parquet the rest of the pipeline consumes.

    python data/build_dataset.py            # SMARD prices + Open-Meteo weather
    ENTSOE_TOKEN=... python data/build_dataset.py   # + ENTSO-E ex-ante forecasts

Outputs (data/):
  prices.parquet    delivery_time, known_at, price_eur_mwh
  weather.parquet   delivery_time, known_at, wx_*         (if Open-Meteo reachable)
  entsoe.parquet    delivery_time, known_at, load_fc, wind_fc, solar_fc (if token)

Everything is tz-aware UTC and carries `known_at` so the gate in
features.information_set can enforce "nothing seen before it was public".
Sources that fail (e.g. no network, no token) are skipped with a warning rather
than aborting the build — prices alone are enough to run the whole system.
"""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_config() -> dict:
    return yaml.safe_load(open(ROOT / "config.yaml"))


def _prices(cfg) -> pd.DataFrame:
    from data import ingest_smard
    m, d = cfg["market"], cfg["data"]
    try:
        df = ingest_smard.fetch_prices(
            filter_=m["smard_filter"], region=m["smard_region"], resolution=m["resolution"],
            start=d["start"], end=d["end"], save_raw_dir=str(ROOT / d["raw_dir"]),
        )
        print(f"· SMARD prices: {len(df):,} rows live")
    except Exception as e:
        print(f"· SMARD live fetch failed ({type(e).__name__}); falling back to cached raw")
        df = ingest_smard.load_cached_raw(str(ROOT / d["raw_dir"]))
    df.to_parquet(ROOT / "data" / "prices.parquet")
    return df


def _weather(cfg) -> pd.DataFrame | None:
    from data import ingest_openmeteo
    d = cfg["data"]
    start = d["start"]
    end = d["end"] or pd.Timestamp.utcnow().strftime("%Y-%m-%d")
    try:
        wx = ingest_openmeteo.fetch_historical_forecast(start, end)
        wx.to_parquet(ROOT / "data" / "weather.parquet")
        print(f"· Open-Meteo weather: {len(wx):,} rows (leak-free historical-forecast API)")
        return wx
    except Exception as e:
        print(f"· Open-Meteo skipped ({type(e).__name__}); model runs on price+calendar features")
        return None


def _entsoe(cfg) -> pd.DataFrame | None:
    if not os.getenv("ENTSOE_TOKEN"):
        print("· ENTSO-E skipped (no ENTSOE_TOKEN set) — optional ex-ante forecast enrichment")
        return None
    try:
        from data import ingest_entsoe
        ex = ingest_entsoe.fetch_day_ahead_forecasts(cfg)
        ex.to_parquet(ROOT / "data" / "entsoe.parquet")
        print(f"· ENTSO-E ex-ante forecasts: {len(ex):,} rows")
        return ex
    except Exception as e:
        print(f"· ENTSO-E skipped ({type(e).__name__})")
        return None


def build(cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    prices = _prices(cfg)
    weather = _weather(cfg)
    _entsoe(cfg)
    print("· dataset ready → data/prices.parquet"
          + (" + data/weather.parquet" if weather is not None else ""))
    return {"prices": prices, "weather": weather}


if __name__ == "__main__":
    build()
