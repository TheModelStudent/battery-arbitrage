"""
Layer 3 — the walk-forward backtester. The whole project lives or dies here.

For each delivery day D, in strict chronological order:

  1. Information set I(D) = everything knowable before 12:00 CET on D-1
     (enforced by features.information_set — the model literally cannot query
     anything published later).
  2. The model is trained ONLY on days < D (retrained every `retrain_every_days`;
     between retrains the same frozen model is reused).
  3. Predict price_hat[D]  (24 values) from I(D).
  4. Optimize dispatch on price_hat[D], starting from yesterday's carried SoC
     → a LOCKED charge/discharge plan.
  5. SETTLE that fixed plan against the REALIZED prices → realized € for day D.
     Carry SoC forward.
  6. Also optimize on the realized prices → perfect-foresight € (the ceiling).

The asymmetry in 4–6 is the point: you DECIDE on the forecast and SETTLE on the
truth, exactly as a day-ahead bidder does. Truth touches the money, never the
decision. The headline metric is the capture ratio = forecast-driven € ÷
perfect-foresight €: it separates "how big is the opportunity" (denominator)
from "how much did my forecast capture" (ratio).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from features.information_set import realized_targets  # noqa: E402
from forecast.baselines import predict as baseline_predict  # noqa: E402
from forecast.model import PriceForecaster, mae, rmse  # noqa: E402
from optimize.dispatch import Battery, optimize_dispatch, settle  # noqa: E402

BERLIN = "Europe/Berlin"


def _complete_days(prices: pd.DataFrame) -> list[pd.Timestamp]:
    """Local delivery days that have all 24 hours present."""
    loc = prices.set_index("delivery_time").tz_convert(BERLIN)
    by_day = loc.groupby(loc.index.date)["price_eur_mwh"].count()
    return [pd.Timestamp(d) for d, n in by_day.items() if n == 24]


def _day_start_utc(D: pd.Timestamp) -> pd.Timestamp:
    return pd.Timestamp(pd.Timestamp(D).date(), tz=BERLIN).tz_convert("UTC")


def run_backtest(prices: pd.DataFrame, cfg: dict, strategy: str = "lightgbm",
                 weather: pd.DataFrame | None = None, verbose: bool = False) -> pd.DataFrame:
    """
    strategy: "lightgbm"/"hgb" (ML forecast) | a baseline name | "perfect".
    Returns a per-day frame with decision/realized/perfect € and forecast error.
    """
    bat = Battery.from_config(cfg)
    fo = cfg["optimizer"]
    reserve = cfg["battery"]["soc_initial_frac"] * bat.energy_capacity_mwh
    retrain_every = cfg["forecast"]["retrain_every_days"]
    train_min = cfg["forecast"]["train_min_days"]
    forbid = fo.get("forbid_simultaneous", True)
    solver = fo.get("solver", "HiGHS")

    days = _complete_days(prices)
    first = days[0] + pd.Timedelta(days=train_min)
    sim_days = [D for D in days if D >= first]

    soc = reserve           # SoC for the forecast-driven simulation
    soc_pf = reserve        # SoC for the perfect-foresight simulation (separate world)
    forecaster, last_train = None, None
    rows = []

    for D in sim_days:
        y_true = realized_targets(D, prices).values
        if np.isnan(y_true).any():
            continue

        # ---- decision-time price vector (never uses D's realized prices) ----
        if strategy in ("lightgbm", "hgb"):
            if forecaster is None or (D - last_train).days >= retrain_every:
                train = prices[prices["delivery_time"] < _day_start_utc(D)]
                forecaster = PriceForecaster(strategy).fit(train, weather)
                last_train = D
            p_hat = forecaster.predict_day(D, prices, weather).values
        elif strategy == "perfect":
            p_hat = y_true
        else:  # a named baseline
            p_hat = baseline_predict(strategy, D, prices).values
        if np.isnan(p_hat).any():
            continue

        # ---- decide on forecast, settle on truth ----
        plan = optimize_dispatch(p_hat, bat, s0=soc, terminal_floor=reserve,
                                 forbid_simultaneous=forbid, solver=solver)
        realized_profit = settle(plan, y_true, bat)
        soc = float(plan["soc"][-1])

        # ---- perfect-foresight ceiling (its own carried SoC) ----
        pf = optimize_dispatch(y_true, bat, s0=soc_pf, terminal_floor=reserve,
                               forbid_simultaneous=forbid, solver=solver)
        soc_pf = float(pf["soc"][-1])

        rows.append({
            "day": pd.Timestamp(D).date(),
            "decision_profit": plan["profit"],     # € the model THOUGHT it would make
            "realized_profit": realized_profit,    # € it ACTUALLY made (settled on truth)
            "perfect_profit": pf["profit"],        # € a perfect forecaster would make
            "forecast_mae": mae(y_true, p_hat),
            "forecast_rmse": rmse(y_true, p_hat),
            "soc_end": soc,
        })
        if verbose and len(rows) % 10 == 0:
            print(f"  {D.date()}  realized={realized_profit:7.1f}  perfect={pf['profit']:7.1f}")

    return pd.DataFrame(rows)


def summarize(bt: pd.DataFrame) -> dict:
    real = bt["realized_profit"].sum()
    perf = bt["perfect_profit"].sum()
    return {
        "days": len(bt),
        "realized_eur": real,
        "perfect_eur": perf,
        "capture_ratio": (real / perf) if perf else float("nan"),
        "realized_eur_per_day": real / len(bt) if len(bt) else float("nan"),
        "forecast_mae": bt["forecast_mae"].mean(),
        "losing_days_share": float((bt["realized_profit"] < 0).mean()),
        "worst_day_eur": bt["realized_profit"].min(),
    }
