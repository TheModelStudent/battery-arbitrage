"""
One-command reproduction: data → forecast → dispatch → walk-forward backtest →
leak tests → charts. `make run` calls this.

  python run_all.py

Writes machine-readable results to results/ and figures to artifacts/, then
prints the honest headline: capture ratio, model-vs-baseline, and leak-test
verdict. Nothing here trades real money; every euro is a modeled, settled-on-
truth backtest result under the assumptions in the README.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from data import ingest_smard
from features.information_set import realized_targets
from forecast import baselines as B
from forecast.model import PriceForecaster
from backtest.engine import run_backtest, summarize
from backtest.leakage_tests import permutation_test, capture_ceiling_check
from data.loaders import load_exog

RESULTS = ROOT / "results"; RESULTS.mkdir(exist_ok=True)
ART = ROOT / "artifacts"; ART.mkdir(exist_ok=True)


def load_prices(cfg) -> pd.DataFrame:
    raw = ROOT / "data" / "raw"
    if not any(raw.glob("*.json")):
        print("· seeding demo price cache …")
        import importlib.util
        spec = importlib.util.spec_from_file_location("seed", ROOT / "data" / "_seed_demo.py")
        mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
        for ts, series in mod.WEEKS.items():
            (raw).mkdir(parents=True, exist_ok=True)
            json.dump({"series": series}, open(raw / f"4169_DE-LU_hour_{ts}.json", "w"))
    prices = ingest_smard.load_cached_raw(str(raw))
    prices.to_parquet(ROOT / "data" / "prices.parquet")
    return prices


def chart_cumulative(bts: dict, cfg):
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for name, bt in bts.items():
        ax.plot(pd.to_datetime(bt["day"]), bt["realized_profit"].cumsum(),
                label=name, lw=2.2 if name in ("LightGBM", "Perfect foresight") else 1.4)
    ax.set_title("Cumulative arbitrage profit (settled on realized prices)")
    ax.set_ylabel("€ (2 MWh / 1 MW battery)"); ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(ART / "cumulative_profit.png", dpi=130); plt.close(fig)


def chart_forecast_day(prices, cfg, exog=None):
    D = pd.Timestamp("2026-05-20")
    train = prices[prices["delivery_time"] < pd.Timestamp("2026-05-20", tz="Europe/Berlin")]
    fc = PriceForecaster(cfg["forecast"]["model"]).fit(train, exog)
    yhat = fc.predict_day(D, prices, exog); ytrue = realized_targets(D, prices)
    sn = B.seasonal_naive(D, prices)
    fig, ax = plt.subplots(figsize=(9, 4.6))
    h = range(24)
    ax.plot(h, ytrue.values, "k-o", ms=3, label="realized")
    ax.plot(h, yhat.values, "-s", ms=3, label="LightGBM forecast")
    ax.plot(h, sn.values, "--", label="seasonal-naive")
    ax.axhline(0, color="grey", lw=.8)
    ax.set_title(f"Forecast vs realized — {D.date()}"); ax.set_xlabel("hour"); ax.set_ylabel("€/MWh")
    ax.legend(); ax.grid(alpha=.3); fig.tight_layout()
    fig.savefig(ART / "forecast_vs_actual.png", dpi=130); plt.close(fig)


def chart_negative_heatmap(prices):
    s = prices.set_index("delivery_time").tz_convert("Europe/Berlin")["price_eur_mwh"]
    df = pd.DataFrame({"price": s.values, "date": s.index.date, "hour": s.index.hour})
    piv = df.pivot_table(index="hour", columns="date", values="price")
    fig, ax = plt.subplots(figsize=(11, 4.2))
    im = ax.imshow(piv.values, aspect="auto", cmap="RdBu_r", vmin=-150, vmax=150,
                   extent=[0, piv.shape[1], 24, 0])
    ax.set_title("DE-LU day-ahead price €/MWh (blue = negative)  ·  hour × day")
    ax.set_ylabel("hour of day"); ax.set_xlabel("day in sample")
    fig.colorbar(im, ax=ax, label="€/MWh"); fig.tight_layout()
    fig.savefig(ART / "price_heatmap.png", dpi=130); plt.close(fig)


def main():
    cfg = yaml.safe_load(open(ROOT / "config.yaml"))
    prices = load_prices(cfg)
    exog = load_exog()
    print(f"· prices: {len(prices):,} hourly rows  {prices.delivery_time.min().date()} → "
          f"{prices.delivery_time.max().date()}  ({(prices.price_eur_mwh<0).mean()*100:.1f}% negative)"
          + (f"  · exog features: {[c for c in exog.columns if c.startswith(('wx_','ex_'))]}"
             if exog is not None else "  · exog: none (price+calendar features)") + "\n")

    strategies = {"Perfect foresight": "perfect", "LightGBM": cfg["forecast"]["model"],
                  "Seasonal-naive": "seasonal_naive", "Naive": "naive"}
    bts, summ = {}, {}
    for label, strat in strategies.items():
        bt = run_backtest(prices, cfg, strategy=strat, weather=exog)
        bts[label] = bt; summ[label] = summarize(bt)
        bt.to_csv(RESULTS / f"backtest_{strat}.csv", index=False)

    # figures
    chart_cumulative(bts, cfg); chart_forecast_day(prices, cfg, exog); chart_negative_heatmap(prices)

    # leak tests
    pt = permutation_test(prices, cfg, strategy=cfg["forecast"]["model"])
    ceil_ok, ceil_msg = capture_ceiling_check(summ["LightGBM"]["capture_ratio"], cfg)

    report = {
        "window": {"start": str(prices.delivery_time.min().date()),
                   "end": str(prices.delivery_time.max().date()),
                   "hours": int(len(prices)), "pct_negative": round((prices.price_eur_mwh < 0).mean()*100, 1)},
        "summary": {k: {kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in v.items()}
                    for k, v in summ.items()},
        "leak_tests": {"real_capture": round(pt["real_capture"], 3),
                       "null_capture": round(pt["null_capture"], 3),
                       "capture_ceiling_ok": bool(ceil_ok)},
    }
    json.dump(report, open(RESULTS / "summary.json", "w"), indent=2)

    # console headline
    print("STRATEGY            €/day   MAE   capture")
    for k, v in summ.items():
        cap = "  —  " if k == "Perfect foresight" else f"{v['capture_ratio']*100:5.1f}%"
        print(f"  {k:18s}{v['realized_eur_per_day']:6.1f}  {v['forecast_mae']:5.1f}   {cap}")
    print(f"\nLEAK TESTS  null={pt['null_capture']*100:.1f}%  clean={pt['real_capture']*100:.1f}%  "
          f"leak(perfect)=100%  →  {ceil_msg}")
    print(f"\n→ results/summary.json + artifacts/*.png written")


if __name__ == "__main__":
    main()
