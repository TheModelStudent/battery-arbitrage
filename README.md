# Battery arbitrage on the German day-ahead market

![CI](https://github.com/TheModelStudent/battery-arbitrage/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License: MIT](https://img.shields.io/badge/License-MIT-green)
![Solver: HiGHS](https://img.shields.io/badge/solver-HiGHS-orange)

Most of Germany's electricity comes from wind and solar these days. On a sunny afternoon,
Germany can make more solar power than it can consume and the price of electricity goes
negative. A few hours later, once the sun is gone, it's expensive again. So I had a
question, how much money could a battery make in Germany by charging when electricity is
cheap and selling it back when it's expensive. To find out, I wrote three layers that work
together. A forecaster predicts tomorrow's 24 hourly prices,
an optimizer works out the best charge and discharge plan for those prices, and a
backtester replays history day by day to see what that plan would really have earned. It
all runs on free public data.

![Forecast and optimal battery plan](artifacts/tomorrow_plan.png)

*This is a real output of `python predict.py`, the plan for 15 June 2026. The top panel is
my forecast of each hour's price. In the bottom panel, green bars are hours where the
battery buys, red bars are hours where it sells, and the dashed line is how full it is. It
fills up on the cheap midday hours (the price even goes negative at 15:00) and empties
into the evening peak at 19:00 and 20:00.*

It's a research tool and it doesn't trade real money, so every euro figure here is a
modelled result under the assumptions I list further down. The forecasting and the
optimization are fairly standard. Where I spent most of my effort was making sure the
backtest can't cheat by peeking at data it wouldn't have had in real life.

## What this is

Germany sells most of its electricity a day in advance, in an auction called the day-ahead
market. Every day before noon, buyers and sellers place their bids for each hour of the
next day, and the auction then sets one price per hour. Those prices swing a lot. On a
sunny afternoon there can be so much solar power that the price drops below zero, which
means you get paid to take electricity off the grid. In the evening, when the sun is gone
and everyone is cooking, it can climb past €150 per MWh.

This heatmap shows every hour of my sample window, one column per day. Blue is negative,
dark red is expensive:

![DE-LU day-ahead price, hour by day](artifacts/price_heatmap.png)

You can see the pattern straight away. The blue sits in the middle of the day, and in my
data negative prices happen most often between 11:00 and 16:00, peaking at 13:00. The
evenings stay dark red almost every day. A battery that charges at midday and sells in the
evening earns the difference, minus whatever it loses as heat on the way in and out. That
trade is called arbitrage.

The catch is that you have to commit to your plan before you know the prices. That's why
the project needs a forecaster, and it's also why testing it honestly is hard.

## What I found

I ran everything on real German-Luxembourg (DE-LU) prices from 5 April to 14 June 2026.
That's 1,680 hourly prices from SMARD, the German grid regulator's data site, and 12.7% of
those hours were negative, with prices ranging from −499 to +394 €/MWh. The battery I
modelled holds 2 MWh, charges and discharges at up to 1 MW, and gets back 90.25% of the
energy it stores.

| Strategy | € per day | Forecast error, MAE (€/MWh) | Profit captured vs perfect foresight |
|---|--:|--:|--:|
| Perfect foresight (the ceiling) | 277.4 | 0.0 | 100 % |
| **LightGBM forecast** | 246.5 | **24.4** | **88.8 %** |
| Seasonal-naive baseline | 251.5 | 33.0 | 90.7 % |
| Naive baseline | 236.3 | 28.0 | 85.2 % |

"Perfect foresight" means the optimizer is given the real prices in advance. No real
trader can do that, so it's the most money the battery could possibly have made, and I
measure every forecast against it. MAE (mean absolute error) is how far off a forecast was
on average, in €/MWh. The two baselines are deliberately simple forecasts: "naive" says
tomorrow will look exactly like today, and "seasonal-naive" says tomorrow will look like
the same weekday last week.

![Cumulative arbitrage profit vs perfect foresight](artifacts/cumulative_profit.png)

Two things stood out while I was building this.

The machine learning model wins on accuracy but not quite on money. LightGBM's forecast
error is 26% lower than the seasonal-naive baseline's, yet the baseline captures slightly
more of the possible profit. That's not a bug. The battery only cares about which hours of
the day are cheap and which are expensive, not about the exact price level, and copying
last week's same weekday keeps that daily shape surprisingly well. You can see it in this
sample day:

![Forecast vs realized prices for 20 May 2026](artifacts/forecast_vs_actual.png)

LightGBM (blue) follows the real price (black) more closely for most of the day, but both
forecasts miss how deep the midday dip goes. Being accurate and making money turn out to
be different goals, so I report both. The model is also optimistic: over the 40 backtest
days, its own forecast promised an average of €274.8 a day, and settling those plans on
the real prices gave €246.5.

The backtest doesn't cheat. When I shuffle the prices into random noise and run the whole
pipeline on that, the captured profit collapses to −10.4%. Trading on noise loses a little
money, which means there's no hidden signal sneaking in. When I deliberately leak
tomorrow's real price into the decision, the capture jumps to 100%, which is exactly what
a leak looks like. The honest pipeline sits at 88.8%, a believable gap below perfect.

```
LEAK TESTS   null/shuffled = -10.4%     clean = 88.8%     deliberate leak = 100%
GATE TESTS   5/5 pass  (future-blackout proof: poisoning post-gate prices leaves day-D features unchanged)
```

All the figures and charts above come out of `python run_all.py`. I committed them so they
show up here without you having to run anything.

## The one rule: nothing after the gate

The day-ahead auction closes at 12:00 (Berlin time) on the day before delivery. That
moment is called gate closure, and it's the deadline for my forecast. If I'm predicting
prices for day D, I may only use information that was public before 12:00 on day D−1.
Everything in the project is built around that line:

```mermaid
flowchart LR
    wx["morning of D−1<br/>weather forecast<br/>for day D is out"] --> gate
    gate{{"12:00 on D−1<br/>GATE CLOSURE<br/>bids must be in"}} --> pub["13:00 on D−1<br/>auction results:<br/>day D's prices published"]
    pub --> del["00:00 on D<br/>delivery day starts"]
    classDef ok fill:#14532d,stroke:#22c55e,color:#fff
    classDef wall fill:#7f1d1d,stroke:#ef4444,color:#fff
    classDef no fill:#374151,stroke:#9ca3af,color:#fff
    class wx ok
    class gate wall
    class pub,del no
```

Anything on the green side may go into the forecast. Anything to the right of the red gate
may not. Since day D's prices only appear at 13:00 on D−1, the newest price I'm allowed to
use is yesterday's, which is why my shortest price feature looks back exactly 24 hours.

To make this checkable, every value in the data carries two timestamps. `delivery_time` is
the hour the price applies to, and `known_at` is the moment it became public. These are
the first two rows of the dataset (times in UTC):

| delivery_time | known_at | price (€/MWh) |
|---|---|--:|
| 2026-04-05 22:00 | 2026-04-05 11:00 | 3.24 |
| 2026-04-05 23:00 | 2026-04-05 11:00 | 1.99 |

The first row is midnight on 6 April in Berlin, and its price became known at 13:00 Berlin
time on 5 April. Every feature for day D goes through one function, `information_set(D)`,
which drops anything whose `known_at` is at or after the gate, and the forecaster gets its
inputs for day D only through that function.

## How the pieces fit together

```mermaid
flowchart TD
    smard["SMARD<br/>DE-LU day-ahead prices"] --> data
    meteo["Open-Meteo<br/>weather forecasts as issued"] --> data
    entsoe["ENTSO-E (optional, free token)<br/>official load, wind and solar forecasts"] --> data
    data["data/<br/>tidy UTC tables, every value with<br/>delivery_time AND known_at"] --> gate
    gate{{"features/information_set(D)<br/>THE GATE: only what was public<br/>before 12:00 on D−1"}} --> fc
    fc["forecast/<br/>LightGBM + three baselines<br/>→ 24 predicted prices for day D"] --> opt
    opt["optimize/<br/>PuLP + HiGHS<br/>→ the best charge/discharge plan"] --> bt
    bt["backtest/<br/>walk forward one day at a time:<br/>decide on the forecast, settle on the truth"] --> leak
    leak["backtest/leakage_tests.py<br/>shuffled data · capture alarm · deliberate leak"] --> out
    out["results/ and artifacts/"] --> dash["dashboard/<br/>Streamlit app"]
    opt --> predict["predict.py<br/>tomorrow's plan"]
```

At prediction time, data only flows one way: forecast, then plan. The backtester wraps the
other layers and puts a strict wall between what the model may see and what actually
happened, which is what makes the results trustworthy. The real prices are only used to
settle the bill after the decision is locked in.

## One day in the backtest

The backtester walks through history one delivery day at a time, in order. For each day,
this is what happens:

```mermaid
flowchart TD
    start(["delivery day D"]) --> train["train the model only on days before D<br/>(retrained every 14 days)"]
    train --> predict["forecast D's 24 prices<br/>from information_set(D)"]
    predict --> plan["optimizer makes a plan<br/>from the FORECAST, starting at<br/>yesterday's state of charge"]
    plan --> lock["the plan is locked"]
    lock --> settle["settle the locked plan<br/>on the REAL prices<br/>→ euros actually earned"]
    start --> pf["separately: optimizer on the real prices<br/>with its own state of charge<br/>→ perfect-foresight euros"]
    settle --> ratio(["capture ratio =<br/>earned ÷ perfect foresight"])
    pf --> ratio
```

The forecast drives the decision and the truth only touches the money, exactly as it works
for a real day-ahead bidder. The perfect-foresight run lives in its own separate world
with its own battery charge, so it can't influence the forecast's results either.

The backtest waits for 30 days of history before its first forecast, so out of my 70 days
of data, it trades on the last 40 (6 May to 14 June 2026). On those days, perfect
foresight earned between €103.7 on its worst day and €695.4 on its best, and none of the
strategies had a single losing day.

## How the optimizer decides

I never hand-code rules like "charge at night". Instead I describe the physics to a linear
program and let a solver find the best plan. A linear program is a maths problem where you
maximise something (here, profit) subject to a set of limits, and a solver called HiGHS
finds the provably best answer in milliseconds. For every hour t it decides how much to
buy (charge), how much to sell (discharge), and how full the battery ends up:

```
maximize   Σ ( p[t]·d[t] − p[t]·c[t] )  −  λ·Σ ( c[t] + d[t] )
           └ arbitrage revenue ────────┘    └ optional wear cost ┘

subject to s[t] = s[t-1] + η_ch·c[t] − d[t]/η_dis     storage balance (losses live here)
           0 ≤ s[t] ≤ E_cap                            never below empty or above full
           0 ≤ c[t] ≤ P_ch ,  0 ≤ d[t] ≤ P_dis          power limits
           s[last] ≥ reserve                           end the day with a reserve
```

The efficiency η is 0.95 on the way in and 0.95 on the way out, so only 90.25% of what you
buy can be sold again. That means a trade only happens when the price gap beats the
losses. You can see a small one in the plan at the top of this page. At 10:00 the battery
buys 1 MWh at a forecast €82.89, stores 0.95 MWh of it, and at 11:00 sells the 0.902 MWh
it can give back at €96.56. That's €87.10 in for €82.89 out, about €4 of profit, so the
optimizer takes it.

Two details keep the results honest. The battery has to end each day with at least its
reserve (half full), otherwise the optimizer would empty it in the last hour to book a
sale it never has to refill. And because 12.7% of the hours are negative, I added a yes/no
variable for each hour that stops the battery from charging and discharging at the same
time. Without it, the solver could "earn" money at negative prices by pushing energy in
and out at once and burning it off as losses, which a real battery can't do. That extra
variable turns the linear program into a mixed-integer program (MILP), and HiGHS still
solves it quickly.

For tomorrow's plan, `predict.py` prints the whole schedule hour by hour:

```console
$ python predict.py
Forecast & plan for 2026-06-15  (model: lightgbm, 2.0 MWh / 1.0 MW battery)
Expected arbitrage profit: €338.98   (buy≈€65.2, sell≈€144.4/MWh)
 hour  forecast_eur_mwh  charge_mwh  discharge_mwh  soc_mwh
    ...
   10             82.89       1.000          0.000    0.950
   11             96.56       0.000          0.902    0.000
   12             45.38       0.000          0.000    0.000
   13             14.53       0.105          0.000    0.100
   14              4.81       1.000          0.000    1.050
   15             -5.98       1.000          0.000    2.000
    ...
   19            171.29       0.000          1.000    0.947
   20            169.08       0.000          0.900    0.000
    ...
```

## How I made sure it can't cheat

It's surprisingly easy to let tomorrow's real prices leak into today's prediction by
accident. When that happens, the results look spectacular and are completely fake. These
are the seven ways it can happen and what I did about each one:

| # | Leak | What I did about it |
|---|---|---|
| 1 | Look-ahead: using prices you couldn't have known yet | One `information_set(D)` gate for every feature; the shortest price lag is 24 h, because at the gate you know all of D−1 and nothing of D |
| 2 | Weather "truth" instead of weather forecasts | `ingest_openmeteo` uses Open-Meteo's historical-forecast API (the forecast as it was issued that day), never the ERA5 reanalysis; the ERA5 function is literally named `..._do_not_use_as_feature` |
| 3 | Rolling averages that reach into the future | Every rolling statistic is computed on a series already shifted back a day, so no window can cross the cut |
| 4 | Tuning the model on the test period | The model settings are fixed; the test window is never used for tuning |
| 5 | Training on the day you're predicting | The model only trains on `delivery_time` before day D, and retrains on a growing window |
| 6 | Later corrections to published data | `known_at` is stored separately from `delivery_time`; revisions are treated as leftover error |
| 7 | Daylight saving time and duplicate hours | Everything is UTC inside the pipeline and only converted to Berlin time for display |

Saying "I avoided look-ahead bias" is easy, so I wrote tests that prove it and that fail
loudly if a future change brings a leak back. This is where the three leak-test numbers
land:

```mermaid
flowchart LR
    null["shuffled prices<br/>−10.4%<br/>noise can't be forecast"] --> clean["real pipeline<br/>88.8%<br/>a believable gap"]
    clean --> alarm["alarm line<br/>98%<br/>CI fails above this"]
    alarm --> leakd["deliberate leak<br/>100%<br/>what cheating looks like"]
    classDef good fill:#14532d,stroke:#22c55e,color:#fff
    classDef warn fill:#78350f,stroke:#f59e0b,color:#fff
    classDef bad fill:#7f1d1d,stroke:#ef4444,color:#fff
    class null,clean good
    class alarm warn
    class leakd bad
```

- The future-blackout test takes every price that only became known at or after the gate
  and replaces it with an absurd value, 990,000,000 €/MWh. Then it checks that day D's
  features haven't changed by a single byte. If any feature secretly reached across the
  gate, the poison would show up and the test would fail. It runs in CI, so a refactor
  can't bring a leak back without anyone noticing.
- The shuffle test runs the whole pipeline on prices shuffled into random order. With no
  pattern left to learn, the capture should collapse, and it does: −10.4%.
- The capture-ceiling alarm fails the build if the forecast ever captures 98% or more of
  perfect foresight, because real forecasts leave a visible gap and a number that high
  usually means something is leaking.
- The deliberate-leak demo feeds tomorrow's real price in on purpose and watches the
  capture hit 100%, so you know what the failure looks like.

```console
$ python backtest/leakage_tests.py
[1] permutation/null test : real capture  88.8%   shuffled capture -10.4%
    PASS: shuffled-data capture is low (no phantom signal)
[2] capture-ceiling alarm : capture 88.8% < alarm 98% → OK (believable gap below perfect foresight)
    PASS
[3] deliberate-leak demo  : injecting tomorrow's true price → capture 100.0%  (this is the signature to fear)
    clean pipeline sits at 88.8% — a healthy, believable gap

ALL LEAK TESTS PASSED
```

## Where the data comes from

Everything is free:

| Source | What I use it for | Sign-up |
|---|---|---|
| SMARD.de (Bundesnetzagentur) | DE-LU day-ahead price (what I forecast) plus load and generation | none |
| Open-Meteo | weather forecasts, the physical driver of prices | none |
| ENTSO-E Transparency | optional official load, wind and solar forecasts, published before the gate | free token |

SMARD and Open-Meteo need no sign-up at all, so you can run everything without an account.
If you set `ENTSOE_TOKEN`, the ENTSO-E features switch on automatically. Request the token
early, because approval takes about 3 working days.

## Try it yourself

You need Python 3.10 or newer.

```bash
git clone https://github.com/TheModelStudent/battery-arbitrage.git
cd battery-arbitrage
pip install -r requirements.txt          # or:  pip install -e ".[dashboard,dev]"
```

Reproduce the whole backtest on the bundled real-price data. It writes `results/` and
`artifacts/` and prints the headline:

```bash
python run_all.py          # or:  make run
```

```console
STRATEGY            €/day   MAE   capture
  Perfect foresight  277.4    0.0     —
  LightGBM           246.5   24.4    88.8%
  Seasonal-naive     251.5   33.0    90.7%
  Naive              236.3   28.0    85.2%
```

Predict tomorrow. This forecasts the next day's 24 prices and the best plan, and writes
`results/tomorrow.json` and `artifacts/tomorrow_plan.png`:

```bash
python predict.py                     # next day after the latest data
python predict.py --date 2026-06-15   # a specific delivery day
python predict.py --refresh           # pull the newest data live first, then predict
```

Explore it in the browser with the dashboard, which has tabs for performance, the
forecast, diagnostics and the leak audit:

```bash
streamlit run dashboard/app.py        # or:  make dashboard
```

To get the real, full history instead of the 10-week sample (this needs an open internet
connection and pulls years of data):

```bash
python data/build_dataset.py          # SMARD prices + Open-Meteo weather → data/*.parquet
ENTSOE_TOKEN=xxxx python data/build_dataset.py   # + ENTSO-E ex-ante load/renewable forecasts
```

After pulling multi-year data, raise `train_min_days` and `retrain_every_days` in
`config.yaml`. The values to use are noted there.

If you'd rather not install Python at all, you can run it in Docker:

```bash
docker build -t battery-arbitrage .
docker run --rm -v "$PWD/results:/app/results" -v "$PWD/artifacts:/app/artifacts" battery-arbitrage
docker run --rm -p 8501:8501 battery-arbitrage streamlit run dashboard/app.py --server.address 0.0.0.0
```

Everything you can change lives in `config.yaml`: the battery's size and efficiency, the
market, the date range, how often the model retrains, the optional costs, and the solver.

I bundled the price data in `data/_seed_demo.py`, 10 weeks of real DE-LU prices from April
to June 2026, so that `python run_all.py` and CI work with zero setup and no network.
`data/build_dataset.py` replaces it with the full live history once you run it on your own
machine.

## What I left out on purpose

This models a small battery trading only on the DE-LU day-ahead market, before grid fees
and taxes, and ignoring any extra money from other markets. Specifically:

- Grid fees, levies, taxes and VAT. A real operator pays network charges that can be bigger
  than the price spread itself. There's a setting for them in `config.yaml`, set to 0 by
  default so it's obvious when it's off.
- Battery wear. There's an optional cost per MWh of throughput
  (`throughput_cost_eur_per_mwh`) if you want to price it in.
- Intraday and balancing markets. Trading only day-ahead means my numbers are a lower bound
  on the real opportunity.
- Bidding strategy and market power. I assume the battery always trades at the auction
  price, which is fair for a battery this small, since its trades don't move the price.
- Corrections to published data. History gets revised later, and I treat that as leftover
  error.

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
├── features/information_set.py # THE GATE: features knowable before noon D-1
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

## What I'd like to do next

The first version is done: data, baselines, LightGBM, the LP/MILP optimizer, the
walk-forward backtest, the leak suite and the charts. Next I want to add the ENTSO-E load
and renewable forecasts as features, and try forecasts that are judged on getting the
order of hours right instead of the exact price, or that predict a range instead of a
single number (quantile forecasts), so the model captures value and not just accuracy. I'd
also like to sweep different battery wear costs and plan over several days at once.

Further out, the same three layers could schedule other things that can shift when they
use power: a heat pump (where the building's thermal mass plays the role of the battery's
charge), an electric car or a depot fleet of them that has to be full by 7am, or a
factory's flexible load. Only the optimizer's limits would change, and the forecaster
would stay the same.

---

*Every market statistic here comes from the real SMARD DE-LU prices in this repo's sample
window. This is not financial advice, and no real trading happens.*
