"""
Gradient-boosting price forecaster.

Design choices worth defending:
  * ONE global model predicting all 24 hours, with `hour` as a feature — simpler
    and usually as good as 24 per-hour models on this problem.
  * LightGBM is the workhorse; if it is not installed we fall back to sklearn's
    HistGradientBoostingRegressor (same histogram-GBDT idea), so the repo always
    runs. The résumé claim is LightGBM; the fallback is just for portability.
  * Trained only on history the caller passes in. The walk-forward engine (§7)
    guarantees that history ends before day D, so training never sees the future.

Escalate to fancier models (N-HiTS, TFT) ONLY if they beat this — and report it
honestly when, as usually happens on tabular price data, they merely tie.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from features.information_set import (FEATURE_COLS, feature_matrix,  # noqa: E402
                                      gate_closure, information_set)

try:
    import lightgbm as lgb
    _HAVE_LGB = True
except Exception:
    _HAVE_LGB = False
from sklearn.ensemble import HistGradientBoostingRegressor  # noqa: E402


def _make_regressor(kind: str, seed: int):
    if kind == "lightgbm" and _HAVE_LGB:
        return lgb.LGBMRegressor(
            n_estimators=400, learning_rate=0.05, num_leaves=31,
            min_child_samples=20, subsample=0.8, subsample_freq=1,
            colsample_bytree=0.8, reg_lambda=1.0, random_state=seed, n_jobs=-1, verbose=-1,
        )
    return HistGradientBoostingRegressor(
        max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
        min_samples_leaf=20, l2_regularization=1.0, random_state=seed,
    )


class PriceForecaster:
    def __init__(self, kind: str = "lightgbm", seed: int = 42):
        self.kind = kind if (kind != "lightgbm" or _HAVE_LGB) else "hgb"
        self.seed = seed
        self.model = None
        self.cols: list[str] = []

    # -- training set built causally from whatever history the caller allows --
    def _train_frame(self, prices: pd.DataFrame, weather: pd.DataFrame | None):
        s = prices.set_index("delivery_time")["price_eur_mwh"].asfreq("h")
        X = feature_matrix(s, weather)
        y = s.rename("price")
        exog_cols = [c for c in X.columns if c.startswith("wx_") or c.startswith("ex_")]
        self.cols = FEATURE_COLS + exog_cols
        df = X[self.cols].join(y)
        df = df.dropna(subset=["price"] + FEATURE_COLS)  # need target + core features present
        return df[self.cols], df["price"]

    def fit(self, prices: pd.DataFrame, weather: pd.DataFrame | None = None) -> "PriceForecaster":
        X, y = self._train_frame(prices, weather)
        self.model = _make_regressor(self.kind, self.seed)
        self.model.fit(X, y)
        return self

    def predict_day(self, delivery_day: pd.Timestamp, prices: pd.DataFrame,
                    weather: pd.DataFrame | None = None) -> pd.Series:
        X = information_set(delivery_day, prices, weather)
        Xc = X.reindex(columns=self.cols)
        # core features are always present after warm-up; impute any stray weather gap
        Xc = Xc.fillna(Xc.median(numeric_only=True)).fillna(0.0)
        pred = self.model.predict(Xc)
        return pd.Series(pred, index=X.index, name="price_hat")

    @property
    def feature_importances_(self) -> pd.Series:
        imp = getattr(self.model, "feature_importances_", None)
        if imp is None:
            return pd.Series(dtype=float)
        return pd.Series(imp, index=self.cols).sort_values(ascending=False)


def mae(a, b) -> float:
    return float(np.nanmean(np.abs(np.asarray(a) - np.asarray(b))))


def rmse(a, b) -> float:
    return float(np.sqrt(np.nanmean((np.asarray(a) - np.asarray(b)) ** 2)))
