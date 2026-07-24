"""
Future-blackout tests for the information gate.

The headline test (`test_future_blackout`) poisons every price that only became
known at/after gate closure with an absurd sentinel value, then asserts day D's
features are byte-for-byte unchanged. If any feature secretly reached across the
gate, the poison would leak in and the test would fail. This is the automated
proof that the backtest cannot cheat — wire it into CI and a future refactor can
never silently reintroduce look-ahead bias.

Runs under pytest, or standalone: `python tests/test_information_set.py`.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data import ingest_smard  # noqa: E402
from features import information_set as I  # noqa: E402

PRICES = ingest_smard.load_cached_raw(str(Path(__file__).resolve().parents[1] / "data" / "raw"))
SAMPLE_DAYS = pd.to_datetime(["2026-04-20", "2026-05-01", "2026-05-15", "2026-06-01"])


def test_gate_closure_is_noon_local_on_D_minus_1():
    D = pd.Timestamp("2026-05-15")
    gate = I.gate_closure(D)
    local = gate.tz_convert("Europe/Berlin")
    assert (local.hour, local.minute) == (12, 0)
    assert local.date() == (D - pd.Timedelta(days=1)).date()
    # gate is strictly before the first delivery hour of D
    assert gate < I._day_index(D).min()


def test_future_blackout():
    """Poisoning post-gate prices must not change day D's features."""
    for D in SAMPLE_DAYS:
        gate = I.gate_closure(D)
        clean = I.information_set(D, PRICES)

        poisoned = PRICES.copy()
        mask = poisoned["known_at"] >= gate
        assert mask.any(), "test is vacuous if nothing is post-gate"
        poisoned.loc[mask, "price_eur_mwh"] = 9.9e8  # absurd sentinel

        after = I.information_set(D, poisoned)
        pd.testing.assert_frame_equal(clean, after)


def test_no_target_column_in_features():
    X = I.information_set(SAMPLE_DAYS[1], PRICES)
    assert "price_eur_mwh" not in X.columns
    assert len(X) == 24


def test_features_are_finite_after_warmup():
    """Once enough history exists, the core lag/roll features are fully populated."""
    X = I.information_set(pd.Timestamp("2026-05-15"), PRICES)
    core = ["lag_24h", "lag_48h", "lag_168h", "roll24_mean", "roll168_mean"]
    assert X[core].notna().all().all()


def test_lag24_equals_yesterday_same_hour():
    D = pd.Timestamp("2026-05-15")
    X = I.information_set(D, PRICES)
    truth = PRICES.set_index("delivery_time")["price_eur_mwh"]
    # lag_24h at each hour of D should equal the realized price 24h earlier (all of D-1).
    expected = truth.reindex(I._day_index(D) - pd.Timedelta(hours=24)).values
    assert np.allclose(X["lag_24h"].values, expected, equal_nan=True)


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"PASS  {t.__name__}")
        except Exception as e:
            failed += 1
            print(f"FAIL  {t.__name__}: {type(e).__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
