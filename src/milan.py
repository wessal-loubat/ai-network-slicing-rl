"""Real traffic from the Telecom Italia Milan CDR dataset (data/milan/milan_selected.csv).

Each slice follows the 10-min activity profile of one CDR type in one grid square:
Internet -> eMBB, calls -> URLLC, SMS -> mMTC (proxies, see README). Profiles are
normalised per square by the 99th percentile of the TRAINING days only (no leakage), so
that profile 1.0 means the nominal peak demand of configs/env.yaml. A day of a square
becomes one episode: 144 slots x `steps_per_slot` decisions, Poisson packets around the
profile, CQI as in the synthetic simulator.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .env.simulator import SLICES, bits_per_prb, generate_trace, load_config, per_slice

ROOT = Path(__file__).resolve().parents[1]
SLOTS_PER_DAY = 144


def load_two_timescale_config(path: str | Path | None = None) -> dict:
    with open(path or ROOT / "configs" / "two_timescale.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


class MilanTraffic:
    """Normalised per-slice profiles, indexed [square][slice] -> array over all slots."""

    def __init__(self, tcfg: dict | None = None):
        self.tcfg = tcfg or load_two_timescale_config()
        m = self.tcfg["milan"]
        df = pd.read_csv(ROOT / m["data"], parse_dates=["time"])
        df["day"] = df["time"].dt.strftime("%Y-%m-%d")
        self.days = sorted(df["day"].unique())
        self.train_days = [str(d) for d in m["train_days"]]
        self.test_days = [str(d) for d in m["test_days"]]
        self.squares = sorted(df["square_id"].unique().tolist())
        self.times = np.sort(df["time"].unique())
        assert len(self.times) == len(self.days) * SLOTS_PER_DAY, "missing 10-min slots"
        train_mask = df["day"].isin(self.train_days)
        self.profile = {}  # (square, slice) -> np.ndarray over all slots, chronological
        for sq, g in df.groupby("square_id"):
            g = g.sort_values("time")
            for s in SLICES:
                col = m["slice_source"][s]
                scale = g.loc[train_mask[g.index], col].quantile(m["norm_quantile"])
                self.profile[(sq, s)] = (g[col].to_numpy() / max(scale, 1e-9)).astype(float)

    def day_index(self, day: str) -> int:
        return self.days.index(day)

    def slots(self, day: str) -> slice:
        i = self.day_index(day)
        return slice(i * SLOTS_PER_DAY, (i + 1) * SLOTS_PER_DAY)

    def day_profile(self, square: int, day: str) -> np.ndarray:
        """(144, 3) normalised profile of one square and day, slices in SLICES order."""
        sl = self.slots(day)
        return np.stack([self.profile[(square, s)][sl] for s in SLICES], axis=1)

    def trace(self, cfg: dict, square: int, day: str, load: float | None = None) -> dict:
        """Episode trace for one square and day (arrivals in bits, CQI), reproducible."""
        m = self.tcfg["milan"]
        load = m["load"] if load is None else load
        k = int(m["steps_per_slot"])
        prof = np.repeat(self.day_profile(square, day), k, axis=0)          # (144 k, 3)
        horizon = len(prof)
        seed = int(square) * 1000 + self.day_index(day)
        rng = np.random.default_rng([seed, 2013])
        nominal_cqi = per_slice(cfg["nominal_cqi"]).astype(int)
        peak_bits = per_slice(cfg["peak_prb_demand"]) * bits_per_prb(cfg, nominal_cqi) * load
        pkt = per_slice(cfg["packet_bits"])
        mean_bits = peak_bits[None, :] * prof
        if m.get("synthetic_bursts"):
            burst = generate_trace(cfg, seed, 1.0, horizon)["burst"]
            mean_bits = mean_bits * np.where(burst, per_slice(cfg["burst"]["multiplier"])[None, :], 1.0)
        arrivals = rng.poisson(mean_bits / pkt[None, :]) * pkt[None, :]
        cqi = generate_trace(cfg, seed, 1.0, horizon)["cqi"]                # same channel model
        return {"arrivals": arrivals.astype(float), "cqi": cqi, "seed": seed, "load": load,
                "square": square, "day": day, "slot_profile": self.day_profile(square, day)}


def prb_need(cfg: dict, profile: np.ndarray, load: float = 1.0) -> np.ndarray:
    """PRBs needed at nominal CQI for a (.., 3) profile: eMBB and mMTC their demand,
    URLLC twice its demand (drain within 5 ms of a 10-ms interval)."""
    factor = np.ones(len(SLICES))
    factor[SLICES.index("urllc")] = 1e3 * float(cfg["dt_s"]) / float(cfg["sla"]["urllc_max_latency_ms"])
    return (np.asarray(profile) * per_slice(cfg["peak_prb_demand"]) * factor * load).sum(axis=-1)


if __name__ == "__main__":
    mt = MilanTraffic()
    cfg = load_config()
    need = np.concatenate([prb_need(cfg, mt.day_profile(sq, d)) for sq in mt.squares for d in mt.test_days])
    print(f"{len(mt.squares)} squares, days {mt.days[0]} -> {mt.days[-1]}")
    print(f"PRB need on test days: median {np.median(need):.0f}, p90 {np.percentile(need, 90):.0f}, "
          f"max {need.max():.0f}")
