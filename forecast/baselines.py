"""
Baselines — the bar the ML model must clear to justify its existence.

A forecaster is only "good" relative to a dumb alternative. These three encode
the structure everyone already knows is in electricity prices (daily shape,
weekly shape, seasonal average). If LightGBM cannot beat the seasonal-naive
baseline, the ML layer is not paying rent — and saying so plainly is part of the
value of this project.

  B0 naive          : price(D, h) = price(D-1, h)                  [= lag 24h]
  B1 seasonal_naive : price(D, h) = price(D-7, h)   same weekday   [= lag 168h]
  B2 climatology    : price(D, h) = mean price at (hour, weekday, month) over history

Each predictor uses ONLY prices known before gate closure on D-1.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from features.information_set import _day_index, gate_closure  # noqa: E402


def _visible_series(delivery_day: pd.Timestamp, prices: pd.DataFrame) -> pd.Series:
    gate = gate_closure(delivery_day)
    v = prices[prices["known_at"] < gate]
    return v.set_index("delivery_time")["price_eur_mwh"].asfreq("h")


def naive(delivery_day: pd.Timestamp, prices: pd.DataFrame) -> pd.Series:
    s = _visible_series(delivery_day, prices)
    idx = _day_index(delivery_day)
    return pd.Series(s.reindex(idx - pd.Timedelta(hours=24)).values, index=idx, name="naive")


def seasonal_naive(delivery_day: pd.Timestamp, prices: pd.DataFrame) -> pd.Series:
    s = _visible_series(delivery_day, prices)
    idx = _day_index(delivery_day)
    return pd.Series(s.reindex(idx - pd.Timedelta(hours=168)).values, index=idx, name="seasonal_naive")


def climatology(delivery_day: pd.Timestamp, prices: pd.DataFrame) -> pd.Series:
    s = _visible_series(delivery_day, prices).dropna()
    loc = s.index.tz_convert("Europe/Berlin")
    hist = pd.DataFrame({"price": s.values, "hour": loc.hour, "dow": loc.dayofweek, "month": loc.month})
    table = hist.groupby(["hour", "dow", "month"])["price"].mean()
    global_by_hour = hist.groupby("hour")["price"].mean()

    idx = _day_index(delivery_day)
    loc_d = idx.tz_convert("Europe/Berlin")
    out = []
    for h, dw, mo in zip(loc_d.hour, loc_d.dayofweek, loc_d.month):
        val = table.get((h, dw, mo), np.nan)
        out.append(val if not np.isnan(val) else global_by_hour.get(h, np.nan))
    return pd.Series(out, index=idx, name="climatology")


BASELINES = {"naive": naive, "seasonal_naive": seasonal_naive, "climatology": climatology}


def predict(name: str, delivery_day: pd.Timestamp, prices: pd.DataFrame) -> pd.Series:
    return BASELINES[name](delivery_day, prices)
