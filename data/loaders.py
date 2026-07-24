"""
Shared data loaders. One place that knows where the parquet lives and how to
combine the optional exogenous feature sources, so run_all.py, predict.py and
the backtester all see the same dataset.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def load_prices() -> pd.DataFrame:
    """Prices from parquet if built, else rebuilt from the cached raw weekly files."""
    pq = DATA / "prices.parquet"
    if pq.exists():
        return pd.read_parquet(pq)
    from data import ingest_smard
    return ingest_smard.load_cached_raw(str(DATA / "raw"))


def load_exog() -> pd.DataFrame | None:
    """
    Merge whatever exogenous feature sources exist (Open-Meteo weather, ENTSO-E
    forecasts) into one frame with delivery_time, known_at, and wx_/ex_ columns.
    Returns None if none are present — the pipeline then runs on price+calendar
    features alone. known_at is the most conservative (latest) across sources.
    """
    frames = [DATA / "weather.parquet", DATA / "entsoe.parquet"]
    present = [pd.read_parquet(f) for f in frames if f.exists()]
    if not present:
        return None
    merged = present[0]
    for nxt in present[1:]:
        merged = merged.merge(nxt, on="delivery_time", how="outer", suffixes=("", "_2"))
        if "known_at_2" in merged:
            merged["known_at"] = merged[["known_at", "known_at_2"]].max(axis=1)
            merged = merged.drop(columns="known_at_2")
    return merged.sort_values("delivery_time").reset_index(drop=True)
