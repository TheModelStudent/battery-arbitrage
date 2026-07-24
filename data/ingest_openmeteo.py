"""
Ingest German weather from Open-Meteo (keyless) — the physical driver of prices.

Wind and solar output set the residual demand that clears the day-ahead auction,
so weather is the single most predictive family of features. This module produces
a spatially-averaged hourly weather frame for Germany.

╔═══════════════════════════════════════════════════════════════════════════════╗
║  THE most important leak in this whole project lives here (leak #2 in §8).     ║
║                                                                                ║
║  Open-Meteo exposes THREE endpoints with identical variable vocabularies:      ║
║                                                                                ║
║   • forecast          api.open-meteo.com/v1/forecast                           ║
║        → future weather. Use for LIVE prediction of tomorrow.                   ║
║   • historical-forecast   historical-forecast-api.open-meteo.com/v1/forecast   ║
║        → the forecast that WAS ISSUED on a past date. Leak-FREE for backtests. ║
║   • archive (ERA5)    archive-api.open-meteo.com/v1/archive                     ║
║        → reanalysis "truth", computed long after the fact. NEVER a backtest    ║
║          feature: you could not have had it at gate closure. Using it silently ║
║          inflates results.                                                      ║
║                                                                                ║
║  Backtest features come from `fetch_historical_forecast`. ERA5 is offered only ║
║  as `fetch_reanalysis_TRUTH_do_not_use_as_feature` — the name is the warning.  ║
╚═══════════════════════════════════════════════════════════════════════════════╝
"""
from __future__ import annotations

import pandas as pd
import requests

# A handful of points spanning German wind (north) and PV (south) centres.
# A rough spatial mean is plenty to start; refine with capacity-weighted points later.
GERMAN_POINTS = {
    "Hamburg":   (53.55, 9.99),
    "Bremen":    (53.08, 8.80),
    "Berlin":    (52.52, 13.41),
    "Cologne":   (50.94, 6.96),
    "Frankfurt": (50.11, 8.68),
    "Munich":    (48.14, 11.58),
}
HOURLY_VARS = ["wind_speed_100m", "wind_speed_10m", "shortwave_radiation", "temperature_2m", "cloud_cover"]


def _one_point(base: str, lat: float, lon: float, params: dict) -> pd.DataFrame:
    q = {"latitude": lat, "longitude": lon, "hourly": ",".join(HOURLY_VARS),
         "timezone": "UTC", "windspeed_unit": "ms", **params}
    r = requests.get(f"{base}/v1/forecast" if "archive" not in base else f"{base}/v1/archive",
                     params=q, timeout=60, headers={"User-Agent": "battery-arbitrage/1.0"})
    r.raise_for_status()
    h = r.json()["hourly"]
    df = pd.DataFrame(h)
    df["delivery_time"] = pd.to_datetime(df.pop("time"), utc=True)
    return df.set_index("delivery_time")


def _spatial_mean(base: str, params: dict) -> pd.DataFrame:
    frames = [_one_point(base, lat, lon, params) for lat, lon in GERMAN_POINTS.values()]
    stacked = pd.concat(frames)
    out = stacked.groupby(level=0).mean()          # average across the German points
    out.columns = [f"wx_{c}" for c in out.columns] # namespace so features are obvious downstream
    return out.reset_index()


def fetch_historical_forecast(start: str, end: str) -> pd.DataFrame:
    """LEAK-FREE backtest weather: the forecast as it was issued on each past day."""
    df = _spatial_mean("https://historical-forecast-api.open-meteo.com",
                       {"start_date": start, "end_date": end})
    # Conservatively: a delivery day D's weather forecast is known from the D-1 morning
    # run, comfortably before the 12:00 CET gate. Mark known_at at 06:00 UTC on D-1.
    day = df["delivery_time"].dt.tz_convert("Europe/Berlin").dt.normalize()
    df["known_at"] = (day - pd.Timedelta(days=1) + pd.Timedelta(hours=6)).dt.tz_convert("UTC")
    return df


def fetch_live_forecast(forecast_days: int = 2) -> pd.DataFrame:
    """Future weather for LIVE prediction of tomorrow (the deployment path)."""
    return _spatial_mean("https://api.open-meteo.com", {"forecast_days": forecast_days})


def fetch_reanalysis_TRUTH_do_not_use_as_feature(start: str, end: str) -> pd.DataFrame:
    """
    ERA5 reanalysis 'truth'. Provided ONLY for after-the-fact diagnostics (e.g. how
    good was the forecast). Feeding this to the model is leak #2. Do not.
    """
    return _spatial_mean("https://archive-api.open-meteo.com",
                         {"start_date": start, "end_date": end})


if __name__ == "__main__":
    from pathlib import Path
    import yaml

    cfg = yaml.safe_load(open(Path(__file__).resolve().parents[1] / "config.yaml"))
    start, end = cfg["data"]["start"], cfg["data"]["end"] or pd.Timestamp.utcnow().strftime("%Y-%m-%d")
    wx = fetch_historical_forecast(start, end)
    out = Path(__file__).resolve().parents[1] / cfg["data"]["parquet_dir"] / "weather.parquet"
    wx.to_parquet(out)
    print(f"Wrote {len(wx):,} rows → {out}")
