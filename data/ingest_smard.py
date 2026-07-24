"""
Ingest DE-LU day-ahead wholesale electricity prices from SMARD.de (keyless).

SMARD (Bundesnetzagentur) exposes an undocumented-but-stable JSON API. Two calls:

  1. Index of available week-start timestamps:
       /app/chart_data/{filter}/{region}/index_{resolution}.json
  2. One week of values per timestamp:
       /app/chart_data/{filter}/{region}/{filter}_{region}_{resolution}_{ts}.json
     → {"series": [[epoch_ms_utc, value], ...]}   (~168 hourly points per file)

Quirk: the series filename repeats {filter} and {region}. Timestamps are epoch
MILLISECONDS in UTC.

Leak-relevant design — two timestamps per row:
  * delivery_time : the hour the price applies to (what most people store).
  * known_at      : when that price first became public. The day-ahead auction for
                    delivery day D clears ~13:00 CET on D-1, so ALL 24 prices for D
                    become known together at 13:00 Europe/Berlin on D-1. The whole
                    backtest depends on never using a value before its known_at.

This module works two ways:
  * fetch_prices()      — live HTTP (works anywhere with open network).
  * load_cached_raw()   — rebuild from weekly JSON files saved under data/raw/.
                          Used when you want to reproduce a run offline, or in CI.
"""
from __future__ import annotations

import glob
import json
import os
from pathlib import Path

import pandas as pd
import requests

SMARD_BASE = "https://www.smard.de/app/chart_data"
PUBLICATION_LOCAL_HOUR = 13  # day-ahead results published ~13:00 CET on D-1


# ── URL builders ─────────────────────────────────────────────────────────────
def index_url(filter_: int, region: str, resolution: str) -> str:
    return f"{SMARD_BASE}/{filter_}/{region}/index_{resolution}.json"


def series_url(filter_: int, region: str, resolution: str, ts_ms: int) -> str:
    # NOTE the doubled {filter_} and {region} — that is the real (awkward) API shape.
    return f"{SMARD_BASE}/{filter_}/{region}/{filter_}_{region}_{resolution}_{ts_ms}.json"


# ── HTTP helpers ─────────────────────────────────────────────────────────────
def _get_json(url: str, timeout: int = 30) -> dict:
    r = requests.get(url, timeout=timeout, headers={"User-Agent": "battery-arbitrage/1.0"})
    r.raise_for_status()
    return r.json()


def fetch_index(filter_: int, region: str, resolution: str) -> list[int]:
    """Return the list of weekly epoch-ms timestamps that have data."""
    return _get_json(index_url(filter_, region, resolution)).get("timestamps", [])


def fetch_week(filter_: int, region: str, resolution: str, ts_ms: int) -> list[list]:
    """Return one week of [epoch_ms, value] pairs."""
    return _get_json(series_url(filter_, region, resolution, ts_ms)).get("series", [])


# ── Assemble a tidy frame ────────────────────────────────────────────────────
def _series_to_frame(series: list[list], value_col: str) -> pd.DataFrame:
    df = pd.DataFrame(series, columns=["ts_ms", value_col])
    df["delivery_time"] = pd.to_datetime(df["ts_ms"], unit="ms", utc=True)
    df = df.drop(columns="ts_ms").dropna(subset=[value_col])
    return df[["delivery_time", value_col]]


def add_known_at(df: pd.DataFrame, tz: str = "Europe/Berlin") -> pd.DataFrame:
    """
    Attach the publication instant for each delivery hour.

    All 24 day-ahead prices for delivery date D are published together at
    ~13:00 local time on D-1. We compute that instant per row and keep it in UTC.
    """
    out = df.copy()
    local_day = out["delivery_time"].dt.tz_convert(tz).dt.normalize()  # midnight local of delivery day
    pub_local = (local_day - pd.Timedelta(days=1)) + pd.Timedelta(hours=PUBLICATION_LOCAL_HOUR)
    out["known_at"] = pub_local.dt.tz_convert("UTC")
    return out


def _finalize(frames: list[pd.DataFrame], value_col: str) -> pd.DataFrame:
    df = (
        pd.concat(frames, ignore_index=True)
        .drop_duplicates(subset="delivery_time")
        .sort_values("delivery_time")
        .reset_index(drop=True)
    )
    df = add_known_at(df)
    return df[["delivery_time", "known_at", value_col]]


# ── Public entry points ──────────────────────────────────────────────────────
def fetch_prices(
    filter_: int = 4169,
    region: str = "DE-LU",
    resolution: str = "hour",
    start: str | None = None,
    end: str | None = None,
    value_col: str = "price_eur_mwh",
    save_raw_dir: str | None = None,
) -> pd.DataFrame:
    """Pull the full price series over [start, end] via live HTTP."""
    timestamps = fetch_index(filter_, region, resolution)
    start_ms = int(pd.Timestamp(start, tz="UTC").timestamp() * 1000) if start else None
    end_ms = int(pd.Timestamp(end, tz="UTC").timestamp() * 1000) if end else None

    frames = []
    for ts in timestamps:
        if start_ms and ts < start_ms - 7 * 86400_000:  # keep the week that straddles `start`
            continue
        if end_ms and ts > end_ms:
            continue
        series = fetch_week(filter_, region, resolution, ts)
        if save_raw_dir:
            Path(save_raw_dir).mkdir(parents=True, exist_ok=True)
            with open(os.path.join(save_raw_dir, f"{filter_}_{region}_{resolution}_{ts}.json"), "w") as fh:
                json.dump({"series": series}, fh)
        if series:
            frames.append(_series_to_frame(series, value_col))

    df = _finalize(frames, value_col)
    if start:
        df = df[df["delivery_time"] >= pd.Timestamp(start, tz="UTC")]
    if end:
        df = df[df["delivery_time"] <= pd.Timestamp(end, tz="UTC")]
    return df.reset_index(drop=True)


def load_cached_raw(raw_dir: str, value_col: str = "price_eur_mwh") -> pd.DataFrame:
    """Rebuild the series from weekly JSON files previously saved in `raw_dir`."""
    files = sorted(glob.glob(os.path.join(raw_dir, "*.json")))
    if not files:
        raise FileNotFoundError(f"No cached weekly JSON found in {raw_dir}")
    frames = []
    for fp in files:
        with open(fp) as fh:
            series = json.load(fh).get("series", [])
        if series:
            frames.append(_series_to_frame(series, value_col))
    return _finalize(frames, value_col)


if __name__ == "__main__":
    import yaml

    cfg = yaml.safe_load(open(Path(__file__).resolve().parents[1] / "config.yaml"))
    m = cfg["market"]
    df = fetch_prices(
        filter_=m["smard_filter"], region=m["smard_region"], resolution=m["resolution"],
        start=cfg["data"]["start"], end=cfg["data"]["end"], save_raw_dir=cfg["data"]["raw_dir"],
    )
    out = Path(__file__).resolve().parents[1] / cfg["data"]["parquet_dir"] / "prices.parquet"
    df.to_parquet(out)
    print(f"Wrote {len(df):,} rows → {out}  ({df.delivery_time.min()} … {df.delivery_time.max()})")
