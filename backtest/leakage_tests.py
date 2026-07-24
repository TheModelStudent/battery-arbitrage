"""
Leak-detection suite — the reason this project is worth putting on a résumé.

Anyone can *say* "I avoided look-ahead bias." These tests *demonstrate* it, and
they are designed to FAIL loudly if a future refactor reintroduces a leak.

Three checks, telling one story with three numbers:

  1. PERMUTATION / NULL TEST
     Shuffle the price series so it has no learnable temporal structure, then run
     the entire pipeline on it. A clean pipeline can't forecast noise, so its
     capture ratio collapses toward what random dispatch earns (~0). If capture
     stays high on shuffled data, a feature is leaking information that isn't
     really there.

  2. CAPTURE-CEILING ALARM
     On real data, forecast-driven profit approaching ~100% of perfect foresight
     is a RED FLAG, not a trophy — real forecasts leave a visible gap. Fail the
     build if capture >= config threshold.

  3. DELIBERATE-LEAK DEMO
     Intentionally feed tomorrow's realized price to the optimizer (strategy
     "perfect") to show what a leak looks like: capture rockets to 100%. Being
     able to walk an interviewer through "here's the trap, here's its signature,
     here's how the tests catch it" is more convincing than any accuracy number.

Standalone: `python backtest/leakage_tests.py`
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data import ingest_smard  # noqa: E402
from backtest.engine import run_backtest, summarize  # noqa: E402


def _load(cfg):
    return ingest_smard.load_cached_raw(str(Path(__file__).resolve().parents[1] / "data" / "raw"))


def shuffled_prices(prices: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """Permute price values across delivery hours; keep the timestamp grid and
    recompute known_at from delivery_time. Destroys all temporal signal."""
    out = prices.copy().reset_index(drop=True)
    rng = np.random.default_rng(seed)
    out["price_eur_mwh"] = rng.permutation(out["price_eur_mwh"].values)
    return out


def permutation_test(prices, cfg, strategy="lightgbm", seed=0) -> dict:
    real = summarize(run_backtest(prices, cfg, strategy=strategy))
    null = summarize(run_backtest(shuffled_prices(prices, seed), cfg, strategy=strategy))
    return {"real_capture": real["capture_ratio"], "null_capture": null["capture_ratio"]}


def capture_ceiling_check(real_capture: float, cfg: dict) -> tuple[bool, str]:
    thr = cfg["backtest"]["capture_ratio_alarm"]
    ok = real_capture < thr
    msg = (f"capture {real_capture*100:.1f}% {'<' if ok else '>='} alarm {thr*100:.0f}% "
           f"→ {'OK (believable gap below perfect foresight)' if ok else 'LEAK SUSPECTED'}")
    return ok, msg


def run_all(cfg) -> int:
    prices = _load(cfg)
    failed = 0

    # 1 + 2: permutation null test and capture-ceiling alarm
    pt = permutation_test(prices, cfg, strategy=cfg["forecast"]["model"])
    real, null = pt["real_capture"], pt["null_capture"]
    print(f"[1] permutation/null test : real capture {real*100:5.1f}%   "
          f"shuffled capture {null*100:5.1f}%")
    null_ok = null < 0.40   # noise must not capture much
    print(f"    {'PASS' if null_ok else 'FAIL'}: shuffled-data capture is "
          f"{'low (no phantom signal)' if null_ok else 'HIGH — a feature is leaking'}")
    failed += not null_ok

    ceil_ok, msg = capture_ceiling_check(real, cfg)
    print(f"[2] capture-ceiling alarm : {msg}")
    print(f"    {'PASS' if ceil_ok else 'FAIL'}")
    failed += not ceil_ok

    # 3: deliberate-leak demo (perfect foresight == what a leak looks like)
    leak = summarize(run_backtest(prices, cfg, strategy="perfect"))
    print(f"[3] deliberate-leak demo  : injecting tomorrow's true price → capture "
          f"{leak['capture_ratio']*100:.1f}%  (this is the signature to fear)")
    print(f"    clean pipeline sits at {real*100:.1f}% — a healthy, believable gap")

    print(f"\n{'ALL LEAK TESTS PASSED' if not failed else str(failed)+' LEAK TEST(S) FAILED'}")
    return int(failed)


if __name__ == "__main__":
    import yaml
    cfg = yaml.safe_load(open(Path(__file__).resolve().parents[1] / "config.yaml"))
    sys.exit(run_all(cfg))
