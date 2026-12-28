"""Forecast of the cell's PRB need for the next slow-loop period (real Milan traffic).

Target, decided at the end of slot t: y(t) = max PRB need over slots t+1 .. t+P (P = period).
Features (all known at time t): need at t, t-1, t-2, mean over the last hour, max over the same
window yesterday, hour of day (sin, cos), weekend flag, constant. Linear least squares (NumPy),
fitted on the TRAINING days only, one model shared by all squares (needs are normalised per square).
Baseline = persistence (y_hat = need at t), which is what a reactive controller uses.
"""
from __future__ import annotations

import numpy as np

from .milan import SLOTS_PER_DAY, MilanTraffic, prb_need
from .env.simulator import SLICES

FEATURES = ["need_t", "need_t-1", "need_t-2", "mean_last_hour", "max_same_window_yesterday",
            "hour_sin", "hour_cos", "weekend", "const"]


def need_series(mt: MilanTraffic, cfg: dict, square: int) -> np.ndarray:
    prof = np.stack([mt.profile[(square, s)] for s in SLICES], axis=1)
    return prb_need(cfg, prof, mt.tcfg["milan"]["load"])


def features_at(r: np.ndarray, t: int, period: int, weekday_of_slot) -> np.ndarray:
    nxt = t + 1
    hour = 2 * np.pi * ((nxt % SLOTS_PER_DAY) / SLOTS_PER_DAY)
    return np.array([r[t], r[t - 1], r[t - 2], r[t - 5:t + 1].mean(),
                     r[nxt - SLOTS_PER_DAY:nxt - SLOTS_PER_DAY + period].max(),
                     np.sin(hour), np.cos(hour), float(weekday_of_slot(nxt) >= 5), 1.0])


class NeedForecaster:
    def __init__(self, mt: MilanTraffic, cfg: dict, period: int, quantile: float = 0.9):
        self.mt, self.cfg, self.period = mt, cfg, period
        self.series = {sq: need_series(mt, cfg, sq) for sq in mt.squares}
        days = np.array(mt.days)
        self._weekday = lambda slot: np.datetime64(days[slot // SLOTS_PER_DAY], "D").astype(
            "datetime64[D]").item().weekday()
        X, y = self._dataset(mt.train_days)
        self.coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        self.margin = float(np.quantile(y - X @ self.coef, quantile))
        # the reactive controller gets the same treatment: persistence + its own calibrated margin
        self.margin_persistence = float(np.quantile(y - X[:, 0], quantile))

    def _valid_slots(self, days):
        for d in days:
            i = self.mt.day_index(d)
            for t in range(i * SLOTS_PER_DAY, (i + 1) * SLOTS_PER_DAY):
                if t - SLOTS_PER_DAY >= 0 and t + self.period < len(self.mt.times):
                    yield t

    def _dataset(self, days):
        X, y = [], []
        for sq, r in self.series.items():
            for t in self._valid_slots(days):
                X.append(features_at(r, t, self.period, self._weekday))
                y.append(r[t + 1:t + 1 + self.period].max())
        return np.array(X), np.array(y)

    def predict(self, square: int, t: int, safe: bool = True) -> float:
        x = features_at(self.series[square], t, self.period, self._weekday)
        return float(x @ self.coef + (self.margin if safe else 0.0))

    def persistence(self, square: int, t: int, safe: bool = True) -> float:
        return float(self.series[square][t] + (self.margin_persistence if safe else 0.0))

    def report(self, days) -> dict:
        """Accuracy on `days` (test): MAE of persistence vs model, under-prediction rates."""
        X, y = self._dataset(days)
        pred = X @ self.coef
        persist = X[:, 0]
        return {"mae_persistence": float(np.abs(y - persist).mean()),
                "mae_model": float(np.abs(y - pred).mean()),
                "underpred_persistence_%": float(100 * (persist < y).mean()),
                "underpred_model_safe_%": float(100 * (pred + self.margin < y).mean()),
                "underpred_persistence_safe_%": float(100 * (persist + self.margin_persistence < y).mean()),
                "margin_prb": self.margin, "margin_persistence_prb": self.margin_persistence,
                "n": int(len(y)),
                "coef": dict(zip(FEATURES, np.round(self.coef, 3).tolist()))}


if __name__ == "__main__":
    from .env.simulator import load_config
    from .milan import load_two_timescale_config
    tcfg = load_two_timescale_config()
    mt = MilanTraffic(tcfg)
    fc = NeedForecaster(mt, load_config(), tcfg["slow_loop"]["period_slots"],
                        tcfg["slow_loop"]["forecast_quantile"])
    for name, days in (("train", mt.train_days), ("test", mt.test_days)):
        print(name, fc.report(days))
