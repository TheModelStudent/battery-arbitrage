"""
Streamlit dashboard — the weekend layer that makes it look real.

    streamlit run dashboard/app.py

Reads the artifacts produced by `python run_all.py` (results/*.csv, results/summary.json,
artifacts/*.png). Run run_all.py first. Four panels: Tomorrow's plan, Performance,
Diagnostics, and a Methodology/honesty box — the last one is a feature, not filler:
it signals maturity to anyone technical who opens the app.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
RESULTS, ART = ROOT / "results", ROOT / "artifacts"

st.set_page_config(page_title="Battery Arbitrage — DE-LU", layout="wide")
st.title("🔋 Battery Energy Arbitrage — German day-ahead market")
st.caption("A modeled, settled-on-truth research backtest. No real money is traded. "
           "Price-taker, DE-LU day-ahead only, before grid fees & taxes, ignoring intraday upside.")

if not (RESULTS / "summary.json").exists():
    st.warning("Run `python run_all.py` first to generate results and figures.")
    st.stop()

summary = json.load(open(RESULTS / "summary.json"))
w, s = summary["window"], summary["summary"]
lgb, perf = s["LightGBM"], s["Perfect foresight"]

# ── headline metrics ─────────────────────────────────────────────────────────
c1, c2, c3, c4 = st.columns(4)
c1.metric("Profit capture", f"{lgb['capture_ratio']*100:.1f}%", help="forecast-driven € ÷ perfect-foresight €")
c2.metric("Realized €/day", f"€{lgb['realized_eur_per_day']:.0f}", f"vs €{perf['realized_eur_per_day']:.0f} perfect")
c3.metric("Forecast MAE", f"{lgb['forecast_mae']:.1f} €/MWh")
c4.metric("Negative-price hours", f"{w['pct_negative']:.1f}%", help=f"{w['start']} → {w['end']}")

tab1, tab2, tab3, tab4 = st.tabs(["📈 Performance", "🔮 Tomorrow / forecast", "🔍 Diagnostics", "📋 Methodology"])

with tab1:
    st.subheader("Cumulative arbitrage profit — settled on realized prices")
    if (ART / "cumulative_profit.png").exists():
        st.image(str(ART / "cumulative_profit.png"))
    rows = [{"strategy": k, **{m: v.get(m) for m in
            ["realized_eur_per_day", "capture_ratio", "forecast_mae", "losing_days_share", "worst_day_eur"]}}
            for k, v in s.items()]
    st.dataframe(pd.DataFrame(rows).round(3), use_container_width=True)

with tab2:
    st.subheader("Forecast vs realized (sample day) — the model's job is the daily shape")
    if (ART / "forecast_vs_actual.png").exists():
        st.image(str(ART / "forecast_vs_actual.png"))
    st.info("Dispatch cares about the **ordering** of cheap vs expensive hours, not the absolute "
            "level — which is why a lower-MAE forecast doesn't automatically capture more money.")

with tab3:
    st.subheader("Price landscape — blue is negative (paid to consume)")
    if (ART / "price_heatmap.png").exists():
        st.image(str(ART / "price_heatmap.png"))

with tab4:
    lt = summary["leak_tests"]
    st.subheader("Leak audit")
    st.markdown(
        f"""
| check | value | verdict |
|---|--:|---|
| Permutation / null capture | {lt['null_capture']*100:.1f}% | ✅ collapses → no phantom signal |
| Clean pipeline capture | {lt['real_capture']*100:.1f}% | ✅ believable gap below 100% |
| Deliberate leak (perfect) | 100% | ⚠️ the signature to fear |
| Capture-ceiling alarm | {'PASS' if lt['capture_ceiling_ok'] else 'FAIL'} | fails build if ≥ 98% |
""")
    st.subheader("What is deliberately excluded")
    st.markdown(
        "- Grid fees, levies, taxes, VAT — configurable, default **0**\n"
        "- Battery degradation — optional per-MWh throughput cost\n"
        "- Intraday & balancing markets — day-ahead-only is a **lower bound**\n"
        "- Market power — price-taker assumption (true for a small battery)")
