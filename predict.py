"""
Live inference — the daily product. Forecast tomorrow's 24 DE-LU day-ahead
prices and the battery's optimal charge/discharge plan, using only what is known
before today's noon gate.

    python predict.py                 # forecast the next day after the latest data
    python predict.py --date 2026-06-15
    python predict.py --refresh       # pull the latest data live first (needs open network)

Writes results/tomorrow.json (forecast + plan) and artifacts/tomorrow_plan.png,
and prints an hour-by-hour schedule. This is a PLAN under stated assumptions, not
a trade — you would submit these as your day-ahead bids.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent
import sys; sys.path.insert(0, str(ROOT))
from data.loaders import load_prices, load_exog
from features.information_set import _day_index
from forecast.model import PriceForecaster
from optimize.dispatch import Battery, optimize_dispatch, validate

RESULTS = ROOT / "results"; RESULTS.mkdir(exist_ok=True)
ART = ROOT / "artifacts"; ART.mkdir(exist_ok=True)


def _next_forecast_day(prices: pd.DataFrame) -> pd.Timestamp:
    last = prices["delivery_time"].dt.tz_convert("Europe/Berlin").max().normalize()
    return (last + pd.Timedelta(days=1)).tz_localize(None)


def plan_chart(D, prices, p_hat, plan, path):
    idx = _day_index(D)
    hours = range(24)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True,
                                   gridspec_kw={"height_ratios": [2, 1]})
    ax1.plot(hours, p_hat, "-o", ms=3, color="#1f77b4", label="forecast price")
    ax1.axhline(0, color="grey", lw=.8); ax1.set_ylabel("€/MWh")
    ax1.set_title(f"Forecast & optimal battery plan — {pd.Timestamp(D).date()}")
    ax1.legend(loc="upper left"); ax1.grid(alpha=.3)
    ax2.bar(hours, plan["charge"], color="#2ca02c", label="charge (buy)")
    ax2.bar(hours, -plan["discharge"], color="#d62728", label="discharge (sell)")
    ax2b = ax2.twinx()
    ax2b.plot(hours, plan["soc"], "k--", lw=1.3, label="state of charge")
    ax2b.set_ylabel("SoC (MWh)")
    ax2.set_ylabel("MWh"); ax2.set_xlabel("hour of day"); ax2.grid(alpha=.3)
    ax2.legend(loc="upper left"); ax2b.legend(loc="upper right")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", help="delivery day to forecast (YYYY-MM-DD)")
    ap.add_argument("--refresh", action="store_true", help="pull latest data live before predicting")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(ROOT / "config.yaml"))
    if args.refresh:
        from data.build_dataset import build
        build(cfg)

    prices = load_prices()
    exog = load_exog()
    D = pd.Timestamp(args.date) if args.date else _next_forecast_day(prices)
    bat = Battery.from_config(cfg)
    reserve = cfg["battery"]["soc_initial_frac"] * bat.energy_capacity_mwh

    # train on all history available before the gate, forecast D, optimise the plan
    fc = PriceForecaster(cfg["forecast"]["model"]).fit(prices, exog)
    p_hat = fc.predict_day(D, prices, exog)
    plan = optimize_dispatch(p_hat.values, bat, s0=reserve, terminal_floor=reserve,
                             forbid_simultaneous=cfg["optimizer"].get("forbid_simultaneous", True),
                             solver=cfg["optimizer"].get("solver", "HiGHS"))
    assert not validate(plan, bat), validate(plan, bat)

    idx = _day_index(D)
    schedule = pd.DataFrame({
        "hour_utc": idx, "forecast_eur_mwh": np.round(p_hat.values, 2),
        "charge_mwh": np.round(plan["charge"], 3), "discharge_mwh": np.round(plan["discharge"], 3),
        "soc_mwh": np.round(plan["soc"], 3),
    })
    out = {
        "delivery_day": str(pd.Timestamp(D).date()),
        "market": "DE-LU day-ahead", "model": fc.kind,
        "battery": {"energy_mwh": bat.energy_capacity_mwh, "power_mw": bat.power_charge_mw,
                    "round_trip_eff": round(bat.eff_charge * bat.eff_discharge, 4)},
        "expected_profit_eur": round(plan["profit"], 2),
        "expected_spread_captured_eur_mwh": round(
            float(np.average(p_hat.values, weights=plan["discharge"]) -
                  np.average(p_hat.values, weights=plan["charge"]))
            if plan["discharge"].sum() and plan["charge"].sum() else 0.0, 2),
        "schedule": schedule.assign(hour_utc=schedule["hour_utc"].astype(str)).to_dict("records"),
        "disclaimer": "Modeled plan under stated assumptions; not a trade, not financial advice.",
    }
    json.dump(out, open(RESULTS / "tomorrow.json", "w"), indent=2)
    plan_chart(D, prices, p_hat.values, plan, ART / "tomorrow_plan.png")

    print(f"\nForecast & plan for {out['delivery_day']}  (model: {fc.kind}, {bat.energy_capacity_mwh} MWh / "
          f"{bat.power_charge_mw} MW battery)")
    print(f"Expected arbitrage profit: €{out['expected_profit_eur']:.2f}   "
          f"(buy≈€{np.average(p_hat.values, weights=plan['charge']) if plan['charge'].sum() else 0:.1f}, "
          f"sell≈€{np.average(p_hat.values, weights=plan['discharge']) if plan['discharge'].sum() else 0:.1f}/MWh)")
    disp = schedule.copy(); disp["hour"] = range(24)
    print(disp[["hour", "forecast_eur_mwh", "charge_mwh", "discharge_mwh", "soc_mwh"]].to_string(index=False))
    print(f"\n→ results/tomorrow.json + artifacts/tomorrow_plan.png")


if __name__ == "__main__":
    main()
