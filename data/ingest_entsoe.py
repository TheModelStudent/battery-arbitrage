"""
Optional ENTSO-E Transparency enrichment (token-gated).

Why bother when SMARD already gives the price? Because ENTSO-E publishes, BEFORE
gate closure, the official day-ahead **load forecast** and **wind & solar
generation forecast**. Those are among the most predictive features you can
legally have and they were genuinely known in advance — no leak. That is the
payoff for the free token.

Getting the token (do it on day one — approval takes ~3 working days):
  1. Register at the ENTSO-E Transparency Platform.
  2. Email transparency@entsoe.eu, subject "Restful API access", with your
     registered email in the body.
  3. Generate the token under My Account Settings, then:  export ENTSOE_TOKEN=...

This module uses the maintained `entsoe-py` client rather than hand-parsing XML.
It activates automatically from build_dataset.py when ENTSOE_TOKEN is present.
known_at is set to the D-1 morning (before the 12:00 gate), matching when these
day-ahead forecasts are published.
"""
from __future__ import annotations

import os

import pandas as pd

DE_LU = "DE_LU"  # entsoe-py country code for the German-Luxembourg bidding zone


def _client():
    from entsoe import EntsoePandasClient  # imported lazily so the dep is optional
    token = os.environ["ENTSOE_TOKEN"]
    return EntsoePandasClient(api_key=token)


def _known_at(idx: pd.DatetimeIndex) -> pd.Series:
    day = idx.tz_convert("Europe/Berlin").normalize()
    return (day - pd.Timedelta(days=1) + pd.Timedelta(hours=6)).tz_convert("UTC")


def fetch_day_ahead_forecasts(cfg: dict) -> pd.DataFrame:
    """Day-ahead load forecast and wind/solar generation forecast for DE-LU."""
    client = _client()
    start = pd.Timestamp(cfg["data"]["start"], tz="UTC")
    end = pd.Timestamp(cfg["data"]["end"] or pd.Timestamp.utcnow().strftime("%Y-%m-%d"), tz="UTC")

    load_fc = client.query_load_forecast(DE_LU, start=start, end=end)          # A65
    gen_fc = client.query_wind_and_solar_forecast(DE_LU, start=start, end=end)  # A69

    df = pd.DataFrame(index=load_fc.index)
    df["load_fc"] = load_fc.iloc[:, 0] if load_fc.ndim > 1 else load_fc
    for col in gen_fc.columns:
        key = "wind_fc" if "Wind" in col else ("solar_fc" if "Solar" in col else col)
        df[key] = gen_fc[col]

    df.index = df.index.tz_convert("UTC")
    df = df.reset_index(names="delivery_time")
    df["known_at"] = _known_at(pd.DatetimeIndex(df["delivery_time"])).values
    # namespace so these features are obvious downstream
    df = df.rename(columns={c: f"ex_{c}" for c in df.columns if c not in ("delivery_time", "known_at")})
    return df


if __name__ == "__main__":
    import yaml
    from pathlib import Path
    cfg = yaml.safe_load(open(Path(__file__).resolve().parents[1] / "config.yaml"))
    out = fetch_day_ahead_forecasts(cfg)
    out.to_parquet(Path(__file__).resolve().parents[1] / "data" / "entsoe.parquet")
    print(f"Wrote {len(out):,} rows of ENTSO-E ex-ante forecasts")
