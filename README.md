# Battery Energy Arbitrage — a leak-proof backtester for the German day-ahead market

![CI](https://github.com/USERNAME/battery-arbitrage/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License: MIT](https://img.shields.io/badge/License-MIT-green)
![Solver: HiGHS](https://img.shields.io/badge/solver-HiGHS-orange)

> Replace `USERNAME` above (and in `pyproject.toml`) with your GitHub handle so the badge and links resolve.

**One-line pitch.** A walk-forward backtesting system that quantifies how much money a battery could earn by charging when German electricity is cheap and selling when it's expensive — built from three layers (a price **forecaster**, an optimal **dispatch scheduler**, and a rigorous, leak-audited **backtester**) on free public data.

![Forecast and optimal battery plan](artifacts/tomorrow_plan.png)

**The honest version (use this in interviews).** This is a *research* system that estimates the arbitrage opportunity under clearly stated assumptions. It does **not** trade real money, and its headline euro figure is a *modeled, settled-on-truth* result — not a bank balance. The engineering value is the rigor, above all the automated proof that the backtest does not cheat.

---

## What it does, and what the numbers say

The pipeline forecasts the 24 hourly DE-LU day-ahead prices for tomorrow using only information available **before 12:00 CET on the day before** (gate closure), lets a HiGHS linear program decide the optimal charge/discharge plan for a battery, then **replays history day by day** — deciding on the forecast and settling the bill on the realized prices, exactly as a real day-ahead bidder does.

The results below come from a reproducible run on **real DE-LU prices, 5 Apr – 14 Jun 2026** (1,680 hourly points pulled from SMARD; **12.7% of hours were negative**, ranging from **−499 to +394 €/MWh**). Battery modeled: **2 MWh / 1 MW, 90.25% round-trip**.

| Strategy | € / day | Forecast MAE (€/MWh) | Profit capture vs perfect foresight |
|---|--:|--:|--:|
| Perfect foresight (ceiling) | 277.4 | 0.0 | — |
| **LightGBM forecast** | 246.5 | **24.4** | **88.8 %** |
| Seasonal-naive baseline | 251.5 | 33.0 | 90.7 % |
| Naive baseline | 236.3 | 28.0 | 85.2 % |

**Two honest findings, both worth talking about:**

1. **The ML model wins on accuracy but not (quite) on money.** LightGBM cuts forecast MAE **26%** below the seasonal-naive baseline, yet the baseline captures marginally *more* arbitrage value. That is not a bug — dispatch depends on getting the **within-day ordering** of cheap vs. expensive hours right, not the absolute price level, and the naive "same weekday last week" forecast preserves that daily shape well. Statistical accuracy and money captured are **different objectives**, and this repo reports both. (Fixing it — rank-aware or quantile forecasts — is the natural next step; see Roadmap.)
2. **The backtest is provably not cheating.** On price data shuffled into noise, capture collapses to **−10.4%** (random dispatch loses a little) — there is no phantom signal to exploit. Deliberately leaking tomorrow's price sends capture to **100%**, the signature to fear. The clean pipeline sits at **88.8%**, a healthy, believable gap below perfect foresight.

```
LEAK TESTS   null/shuffled = -10.4%     clean = 88.8%     deliberate leak = 100%
GATE TESTS   5/5 pass  (future-blackout proof: poisoning post-gate prices leaves day-D features unchanged)
```

![Cumulative arbitrage profit vs perfect foresight](artifacts/cumulative_profit.png)

*(All figures above regenerate with `python run_all.py`; they are committed so they render here without running anything.)*

---

## Scope and explicit non-goals

Stating what is deliberately left out is the clearest signal of judgment in the whole project.

**In scope**
- Market: **German-Luxembourg (DE-LU) day-ahead auction price** only, €/MWh.
- Asset: a single grid-connected battery as a **price-taker** (its trades don't move the price).
- Objective: maximize gross arbitrage revenue, then honestly net out any modeled costs.

**Explicit non-goals (not modeled — and the code says so)**
- **Grid fees, levies, taxes, VAT** — a real operator pays network charges that can dwarf the raw spread. Configurable adder in `config.yaml`, **default 0, flagged loudly**.
- **Battery degradation** — optional per-MWh throughput cost (`throughput_cost_eur_per_mwh`) so you can price wear in.
- **Intraday & balancing/ancillary markets** — day-ahead-only is a **lower bound** on the real opportunity.
- **Bidding strategy / market power** — we assume we clear at the auction price (true for a small battery).
- **Data revisions** — published history gets revised later; accepted as residual error.

The framing that shields every "but you didn't account for X" question: *"a price-taking battery arbitraging the DE-LU day-ahead market, before grid fees and taxes, ignoring intraday upside."*

---

## Architecture

```
 data/        leak-aware ingestion  →  SMARD prices (keyless) · Open-Meteo weather (leak-free forecast API)
   │                                    tidy UTC parquet; every value carries delivery_time AND known_at
   ▼
 features/    information_set(D)     →  THE GATE: only features public before 12:00 CET on D-1
   ▼
 forecast/    baselines + LightGBM   →  price_hat[24] for delivery day D
   ▼
 optimize/    dispatch (PuLP+HiGHS)  →  provably optimal charge/discharge plan (MILP; blocks
   │                                    simultaneous charge+discharge on negative-price hours)
   ▼
 backtest/    walk-forward engine    →  decide on forecast, SETTLE ON TRUTH, benchmark vs perfect foresight
   │           + leakage_tests           permutation / capture-ceiling / deliberate-leak
   ▼
 dashboard/   Streamlit app          →  tomorrow's plan · cumulative €· diagnostics · honesty box
```

Data flows one way at prediction time (forecast → schedule). The backtester wraps all three layers and adds the one thing that makes it honest: a strict wall between *what the model may see* and *what actually happened*, with the truth used only to settle the bill after the decision is locked.

---

## Leakage — the centerpiece (`backtest/leakage_tests.py`, `tests/test_information_set.py`)

It is very easy to accidentally let tomorrow's real prices leak into today's prediction; when that happens results look spectacular and are completely fake. Catching that in your own code is the exact judgment this project demonstrates.

| # | Leak | Guard in this repo |
|---|---|---|
| 1 | Look-ahead / target leak | Single `information_set(D)` gate; min price lag is 24h (at gate you know all of D-1, nothing of D) |
| 2 | Weather **reanalysis** leak | `ingest_openmeteo` uses the **historical-forecast API**, never ERA5; the ERA5 function is named `..._do_not_use_as_feature` |
| 3 | Preprocessing leak | Features/rolling stats computed on a day-lagged series; no window straddles the cut |
| 4 | Hyperparameter leak | Fixed model config; the test window is never tuned on |
| 5 | Boundary / embargo | Model trains only on `delivery_time < day D`; retrains on an expanding window |
| 6 | Data-revision leak | `known_at` stored separately from `delivery_time`; documented as residual error |
| 7 | DST / duplicate index | Everything UTC internally; localize only for display |

**How it's *proven*, not asserted:**
- **Future-blackout unit test** — poison every price known only after gate closure with an absurd value; assert day-D features are byte-for-byte unchanged. Runs in CI so a refactor can't silently reintroduce a leak.
- **Permutation / null test** — run the whole pipeline on shuffled prices; capture must collapse (it does: −10.4%).
- **Capture-ceiling alarm** — fail the build if forecast capture ≥ 98% of perfect foresight.
- **Deliberate-leak demo** — inject tomorrow's price and watch capture hit 100%, so you can *show* an interviewer the trap and its signature.

---

## Data sources (all free)

| Source | Role | Auth |
|---|---|---|
| **SMARD.de** (Bundesnetzagentur) | DE-LU day-ahead price (target) + load/generation | none |
| **Open-Meteo** | weather forecast — the physical driver of prices | none |
| **ENTSO-E Transparency** | optional ex-ante load & wind/solar forecasts (strong, leak-free features) | free token |

Built keyless-first: SMARD + Open-Meteo need no signup. ENTSO-E enrichment activates automatically if `ENTSOE_TOKEN` is set — **request the token on day one, approval takes ~3 working days.**

---

## Quickstart — how to use it

**1. Install** (Python 3.10+):

```bash
git clone https://github.com/USERNAME/battery-arbitrage.git
cd battery-arbitrage
pip install -r requirements.txt          # or:  pip install -e ".[dashboard,dev]"
```

**2. Reproduce the full backtest** on the bundled real-price cache — writes `results/` + `artifacts/` and prints the headline:

```bash
python run_all.py          # or:  make run
```

**3. Predict tomorrow** — the daily product. Forecasts the next day's 24 prices and the optimal charge/discharge plan → `results/tomorrow.json` + `artifacts/tomorrow_plan.png`:

```bash
python predict.py                     # next day after the latest data
python predict.py --date 2026-06-15   # a specific delivery day
python predict.py --refresh           # pull the newest data live first, then predict
```

**4. Explore interactively:**

```bash
streamlit run dashboard/app.py        # or:  make dashboard
```

**5. Get the real, full-history data** (your machine has open network; pulls years, not the 10-week demo slice):

```bash
python data/build_dataset.py          # SMARD prices + Open-Meteo weather → data/*.parquet
ENTSOE_TOKEN=xxxx python data/build_dataset.py   # + ENTSO-E ex-ante load/renewable forecasts
```

After pulling multi-year data, raise `train_min_days`/`retrain_every_days` in `config.yaml` (values noted there).

**Run in Docker** (no local Python needed):

```bash
docker build -t battery-arbitrage .
docker run --rm -v "$PWD/results:/app/results" -v "$PWD/artifacts:/app/artifacts" battery-arbitrage
docker run --rm -p 8501:8501 battery-arbitrage streamlit run dashboard/app.py --server.address 0.0.0.0
```

Everything is configured in `config.yaml` — battery specs, market, date range, retrain cadence, cost toggles, solver.

> **Why a bundled price cache?** The sandbox this was first built in couldn't reach SMARD/Open-Meteo directly, so `data/_seed_demo.py` ships a **real 10-week DE-LU price cache** (Apr–Jun 2026) so `python run_all.py` and CI reproduce out of the box with zero setup. Step 5 above replaces it with the full live history on your machine.

---

## Repository layout

```
battery-arbitrage/
├── config.yaml                 # every knob: battery, market, costs, solver, cadences
├── run_all.py                  # one-command reproduction (backtest + charts + leak tests)
├── predict.py                  # DAILY PRODUCT: forecast tomorrow + optimal battery plan
├── pyproject.toml              # packaging, console scripts, ruff/pytest config
├── Dockerfile · .dockerignore  # containerized run
├── Makefile · requirements.txt · LICENSE
├── .github/workflows/ci.yml    # CI: gate + leak tests run on every push
├── data/
│   ├── build_dataset.py        # orchestrates all sources → parquet
│   ├── ingest_smard.py         # keyless price ingestion (+ cached-file fallback)
│   ├── ingest_openmeteo.py     # leak-free weather (historical-forecast API, NOT ERA5)
│   ├── ingest_entsoe.py        # optional ex-ante load/renewable forecasts (token)
│   ├── loaders.py              # shared prices + exogenous-feature loading
│   └── _seed_demo.py           # real 10-week price cache for offline reproduction
├── features/information_set.py # THE GATE — features knowable before noon D-1
├── forecast/
│   ├── baselines.py            # naive · seasonal-naive · climatology
│   └── model.py                # LightGBM (+ sklearn HistGBR fallback)
├── optimize/dispatch.py        # the LP/MILP dispatch (PuLP + HiGHS) + validator
├── backtest/
│   ├── engine.py               # walk-forward: decide-on-forecast, settle-on-truth, perfect-foresight
│   └── leakage_tests.py        # permutation · capture-ceiling · deliberate-leak
├── tests/                      # future-blackout proof + weather-integration (CI)
└── dashboard/app.py            # Streamlit
```

---

## Roadmap

- **Now (done):** data → baselines → LightGBM → LP/MILP dispatch → walk-forward backtest → leak suite → charts.
- **Next:** ENTSO-E load & renewable-forecast features; **quantile/rank-aware forecasts** so the model captures value, not just accuracy; battery degradation sweep; rolling multi-day horizon.
- **Where it becomes a business:** the same three layers reschedule a **heat pump** (thermal mass instead of SoC), an **EV / depot fleet** ("full by 7am"), or an **industrial load**. Only the optimizer's constraints change; the forecaster is unchanged.

---

## Résumé bullets (fill in your own final numbers)

- Built a walk-forward backtesting system for German day-ahead battery arbitrage (LightGBM forecaster + HiGHS MILP dispatch) that **captured 89% of the perfect-foresight opportunity** on real DE-LU data, under explicitly stated price-taker assumptions.
- Designed a **leak-detection test suite** (future-blackout, permutation/null, capture-ceiling) that *provably* prevents look-ahead bias — the failure mode that silently invalidates most backtests.
- Surfaced and diagnosed the **forecast-accuracy vs. profit-capture decoupling** (26% better MAE did not translate to more money) and reported it honestly instead of hiding it.

**What NOT to claim:** never "I made €X." Say *"under stated assumptions the system captured a modeled €X of day-ahead arbitrage value."* The caveat is the credibility.

*All market statistics above are from the real SMARD DE-LU series in this repo's sample window. Not financial advice; no real trading is performed.*
