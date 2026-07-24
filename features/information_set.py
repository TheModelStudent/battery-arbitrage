"""
THE GATE. Every feature the forecaster sees is assembled here, and nothing that
was not public before 12:00 CET on D-1 is allowed through.

Why 12:00 CET on D-1: the DE-LU day-ahead auction closes at noon on the day
before delivery and clears shortly after. To bid you must decide before then, so
that instant is the hard information deadline for predicting delivery day D.

Causality by construction (not by hope):
  * At gate closure you know every price up to the end of D-1 and NOTHING of D
    (D's prices publish ~13:00 on D-1, after the gate). So the shortest safe
    price lag is 24h — and crucially it is safe for ALL 24 hours of D at once.
  * Rolling statistics are computed on a day-lagged series, so no window can
    straddle the train/test cut and drag a future price backwards.
  * Weather comes from the forecast issued on D-1 (see ingest_openmeteo), whose
    known_at is the D-1 morning — before the gate.

Because every feature only looks back >= 24h, `feature_matrix` computed on the
full series is already causal w.r.t. each row's gate. `information_set(D)`
additionally hard-truncates inputs to known_at < gate(D) so the guarantee is
*testable*: blacking out the future must not change day D's features
(see tests/test_information_set.py).
"""
from __future__ import annotations

import holidays
import numpy as np
import pandas as pd

BERLIN = "Europe/Berlin"
GATE_LOCAL_HOUR = 12  # 12:00 CET/CEST on D-1
_DE_HOLIDAYS = holidays.Germany()


def gate_closure(delivery_day: pd.Timestamp) -> pd.Timestamp:
    """Return the UTC instant of gate closure (12:00 local on D-1) for delivery day D."""
    d = pd.Timestamp(delivery_day).tz_localize(None).normalize()
    local = pd.Timestamp(d - pd.Timedelta(days=1), tz=BERLIN) + pd.Timedelta(hours=GATE_LOCAL_HOUR)
    return local.tz_convert("UTC")


def _calendar(idx_utc: pd.DatetimeIndex) -> pd.DataFrame:
    loc = idx_utc.tz_convert(BERLIN)
    out = pd.DataFrame(index=idx_utc)
    out["hour"] = loc.hour
    out["dow"] = loc.dayofweek
    out["month"] = loc.month
    out["is_weekend"] = (loc.dayofweek >= 5).astype(int)
    out["is_holiday"] = np.array([d in _DE_HOLIDAYS for d in loc.date], dtype=int)
    # cyclical encodings help linear models and don't hurt trees
    out["hour_sin"] = np.sin(2 * np.pi * loc.hour / 24)
    out["hour_cos"] = np.cos(2 * np.pi * loc.hour / 24)
    return out


def feature_matrix(price_series: pd.Series, weather: pd.DataFrame | None = None) -> pd.DataFrame:
    """
    Build the causal feature table indexed by delivery_time (hourly, UTC).

    `price_series` is indexed by delivery_time. Its values may be truncated (only
    the known-before-gate part); the index should still span the target days so
    feature rows exist for them. All price features look back >= 24h.
    """
    s = price_series.asfreq("h")
    feat = _calendar(s.index)

    # Lagged prices — all known before gate for any hour of D.
    feat["lag_24h"] = s.shift(24)     # same hour, D-1
    feat["lag_48h"] = s.shift(48)     # same hour, D-2
    feat["lag_168h"] = s.shift(168)   # same hour, D-7 (captures weekly shape)

    # Rolling stats on the DAY-LAGGED series → cannot include any hour of D.
    sd = s.shift(24)
    feat["roll24_mean"] = sd.rolling(24, min_periods=12).mean()
    feat["roll24_std"] = sd.rolling(24, min_periods=12).std()
    feat["roll24_min"] = sd.rolling(24, min_periods=12).min()
    feat["roll24_max"] = sd.rolling(24, min_periods=12).max()
    feat["roll168_mean"] = sd.rolling(168, min_periods=72).mean()
    feat["roll168_std"] = sd.rolling(168, min_periods=72).std()

    if weather is not None and len(weather):
        wx = weather.set_index("delivery_time").drop(columns=["known_at"], errors="ignore")
        feat = feat.join(wx.reindex(feat.index))

    return feat


FEATURE_COLS = [
    "hour", "dow", "month", "is_weekend", "is_holiday", "hour_sin", "hour_cos",
    "lag_24h", "lag_48h", "lag_168h",
    "roll24_mean", "roll24_std", "roll24_min", "roll24_max", "roll168_mean", "roll168_std",
]


def _day_index(delivery_day: pd.Timestamp) -> pd.DatetimeIndex:
    """The 24 UTC hourly delivery timestamps of local day D."""
    start_local = pd.Timestamp(pd.Timestamp(delivery_day).date(), tz=BERLIN)
    end_local = start_local + pd.Timedelta(days=1)
    return pd.date_range(start_local.tz_convert("UTC"), end_local.tz_convert("UTC"),
                         freq="h", inclusive="left")


def information_set(delivery_day: pd.Timestamp, prices: pd.DataFrame,
                    weather: pd.DataFrame | None = None) -> pd.DataFrame:
    """
    Features for the 24 hours of delivery day D, built ONLY from data whose
    known_at < gate_closure(D). Returns a 24-row frame indexed by delivery_time.
    """
    gate = gate_closure(delivery_day)

    visible = prices[prices["known_at"] < gate]
    s = visible.set_index("delivery_time")["price_eur_mwh"]

    # Extend the index to cover day D so its feature rows exist (prices there stay NaN).
    day_idx = _day_index(delivery_day)
    full_idx = pd.date_range(min(s.index.min(), day_idx.min()), day_idx.max(), freq="h", tz="UTC")
    s = s.reindex(full_idx)

    wx = None
    if weather is not None and len(weather):
        wx = weather[weather["known_at"] < gate]

    feats = feature_matrix(s, wx)
    exog_cols = [c for c in feats.columns if c.startswith("wx_") or c.startswith("ex_")]
    return feats.reindex(day_idx)[[c for c in feats.columns if c in FEATURE_COLS] + exog_cols]


def realized_targets(delivery_day: pd.Timestamp, prices: pd.DataFrame) -> pd.Series:
    """The 24 TRUE prices for day D. Used for training labels and settlement only —
    never as a feature."""
    s = prices.set_index("delivery_time")["price_eur_mwh"]
    return s.reindex(_day_index(delivery_day))
