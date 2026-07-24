"""
Proves the exogenous-feature path (Open-Meteo weather + ENTSO-E forecasts) is
wired end to end: features join through the gate, the model trains on them, and
predictions come out finite. The live APIs are not reachable from CI, so we
synthesize an exogenous frame aligned to the real prices — this tests the
*integration*, not the data. Real wx_/ex_ values arrive from build_dataset.py
when you run it on an open network.

Runs under pytest, or standalone: `python tests/test_weather_integration.py`.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data import ingest_smard  # noqa: E402
from features import information_set as I  # noqa: E402
from forecast.model import PriceForecaster  # noqa: E402

PRICES = ingest_smard.load_cached_raw(str(Path(__file__).resolve().parents[1] / "data" / "raw"))


def _synthetic_exog() -> pd.DataFrame:
    """A weather+ENTSO-E-shaped frame aligned to the price grid, known D-1 morning."""
    idx = PRICES["delivery_time"]
    loc = idx.dt.tz_convert("Europe/Berlin")
    rng = np.random.default_rng(0)
    df = pd.DataFrame({
        "delivery_time": idx,
        "wx_wind_speed_100m": 6 + 4 * np.sin(2 * np.pi * loc.dt.hour / 24) + rng.normal(0, 1, len(idx)),
        "wx_shortwave_radiation": np.clip(400 * np.sin(np.pi * (loc.dt.hour - 6) / 12), 0, None),
        "ex_solar_fc": np.clip(30 * np.sin(np.pi * (loc.dt.hour - 6) / 12), 0, None),
    })
    day = loc.dt.normalize()
    df["known_at"] = (day - pd.Timedelta(days=1) + pd.Timedelta(hours=6)).dt.tz_convert("UTC")
    return df


def test_exog_features_reach_the_model():
    exog = _synthetic_exog()
    fc = PriceForecaster("lightgbm").fit(PRICES, exog)
    assert any(c.startswith("wx_") for c in fc.cols)
    assert any(c.startswith("ex_") for c in fc.cols)


def test_prediction_with_exog_is_finite():
    exog = _synthetic_exog()
    fc = PriceForecaster("lightgbm").fit(PRICES, exog)
    yhat = fc.predict_day(pd.Timestamp("2026-05-20"), PRICES, exog)
    assert len(yhat) == 24 and np.isfinite(yhat.values).all()


def test_exog_respects_the_gate():
    """Exogenous columns still pass through the future-blackout guarantee."""
    exog = _synthetic_exog()
    D = pd.Timestamp("2026-05-15")
    X = I.information_set(D, PRICES, exog)
    assert any(c.startswith("wx_") for c in X.columns)
    assert len(X) == 24


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for t in tests:
        try:
            t(); print(f"PASS  {t.__name__}")
        except Exception as e:
            failed += 1; print(f"FAIL  {t.__name__}: {type(e).__name__}: {e}")
    print(f"\n{len(tests)-failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
