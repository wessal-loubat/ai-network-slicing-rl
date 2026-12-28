"""E8 - two-timescale control on real traffic (ZSM / O-RAN style).

Slow loop (rApp-like, every P x 10 min): chooses the capacity mode of the cell for the next
period (60 / 100 / 130 PRBs, relative energy 0.55 / 0.80 / 1.00) under the operator intent
"PRB need <= 90 % of the active capacity", with hysteresis (up at once, down after 2 decisions).
    static     : always the largest mode
    reactive   : persistence (last slot's need) + margin calibrated on training days
    predictive : linear forecast of the max need over the next period + calibrated margin
    oracle     : true max need over the next period (upper bound, not implementable)
Fast loop (xApp-like, every 10 ms): splits the active PRBs between slices (greedy or RL,
both behind the MAC-level URLLC safety shield).

Usage:
    python -m src.two_timescale --rl dqn --out results/e8.csv
"""
from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from .baselines import greedy_policy
from .env.simulator import SLICES, URLLC, SlicingSimulator, load_config
from .evaluate import load_rl_policies
from .forecast import NeedForecaster
from .milan import SLOTS_PER_DAY, MilanTraffic, load_two_timescale_config, prb_need
from .shield import shielded

ROOT = Path(__file__).resolve().parents[1]
SLOW = ("static", "reactive", "predictive", "oracle")


class SlowController:
    def __init__(self, kind: str, fc: NeedForecaster, tcfg: dict):
        sl = tcfg["slow_loop"]
        self.kind, self.fc = kind, fc
        self.prb = list(sl["modes"]["prb"])
        self.energy = list(sl["modes"]["energy"])
        self.target = float(sl["target_util"])
        self.down_needed = int(sl["down_confirmations"])

    def reset(self):
        self.mode = len(self.prb) - 1           # start at full capacity
        self.down_votes = 0

    def estimate(self, square: int, t: int) -> float:
        if self.kind == "reactive":
            return self.fc.persistence(square, t)
        if self.kind == "predictive":
            return self.fc.predict(square, t)
        r = self.fc.series[square]
        return float(r[t + 1:t + 1 + self.fc.period].max())   # oracle

    def decide(self, square: int, t: int) -> int:
        if self.kind == "static":
            return self.mode
        need = self.estimate(square, t)
        wanted = next((i for i, p in enumerate(self.prb) if p * self.target >= need), len(self.prb) - 1)
        if wanted > self.mode:                     # scale up at once
            self.mode, self.down_votes = wanted, 0
        elif wanted < self.mode:                   # scale down only after confirmations
            self.down_votes += 1
            if self.down_votes >= self.down_needed:
                self.mode, self.down_votes = wanted, 0
        else:
            self.down_votes = 0
        return self.mode


def capacity_timeline(slow: SlowController, mt: MilanTraffic, cfg: dict, square: int, day: str):
    """Slow-loop decisions only (no fast loop): (true need, active capacity) for each slot."""
    period = int(mt.tcfg["slow_loop"]["period_slots"])
    slow.reset()
    first = mt.day_index(day) * SLOTS_PER_DAY
    cap = []
    for slot in range(SLOTS_PER_DAY):
        if slot % period == 0:
            slow.decide(square, first + slot - 1)
        cap.append(slow.prb[slow.mode])
    return prb_need(cfg, mt.day_profile(square, day), mt.tcfg["milan"]["load"]), np.array(cap)


def run_day(fast, slow: SlowController, sim: SlicingSimulator, mt: MilanTraffic, cfg: dict,
            square: int, day: str, log: bool = False) -> dict:
    tcfg = mt.tcfg
    k = int(tcfg["milan"]["steps_per_slot"])
    period = int(tcfg["slow_loop"]["period_slots"])
    sim.reset_with_trace(mt.trace(cfg, square, day))
    slow.reset()
    first_slot = mt.day_index(day) * SLOTS_PER_DAY
    true_need = prb_need(cfg, mt.day_profile(square, day), tcfg["milan"]["load"])
    modes, ok_rows = [], []
    for slot in range(SLOTS_PER_DAY):
        if slot % period == 0:                      # slow decision with data up to the previous slot
            slow.decide(square, first_slot + slot - 1)
        sim.n_prb = slow.prb[slow.mode]
        modes.append(slow.mode)
        for _ in range(k):
            ok_rows.append(sim.step(fast(sim))["sla_ok"])
    ok = np.array(ok_rows)
    modes = np.array(modes)
    cap = np.array(slow.prb)[modes]
    out = {
        "energy": float(np.mean(np.array(slow.energy)[modes])),
        "switches_per_day": int((np.diff(modes) != 0).sum()),
        "shortfall_slots_%": float(100 * (true_need > cap * slow.target).mean()),
        "urllc_violation_prob": float(100 * (~ok[:, URLLC]).mean()),
        "noncritical_sla": float(100 * ok[:, [s for s in range(len(SLICES)) if s != URLLC]].mean()),
        **{f"sla_{s}": float(100 * ok[:, i].mean()) for i, s in enumerate(SLICES)},
    }
    if log:
        out["_log"] = pd.DataFrame({"slot": np.arange(SLOTS_PER_DAY), "need": true_need,
                                    "capacity": cap, "mode": modes})
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rl", nargs="*", default=["dqn"], choices=["ppo", "dqn"])
    p.add_argument("--margin", type=float, default=1.5, help="URLLC shield margin of the fast loop")
    p.add_argument("--squares", type=int, default=None, help="use only the first N squares (quick test)")
    p.add_argument("--out", default=str(ROOT / "results" / "e8.csv"))
    args = p.parse_args()

    cfg, tcfg = load_config(), load_two_timescale_config()
    mt = MilanTraffic(tcfg)
    sl = tcfg["slow_loop"]
    fc = NeedForecaster(mt, cfg, int(sl["period_slots"]), float(sl["forecast_quantile"]))
    report = fc.report(mt.test_days)
    print("forecast on test days:", {k: round(v, 2) for k, v in report.items() if k != "coef"})

    fast = {("greedy", 0): shielded(partial(greedy_policy, urllc_margin=args.margin), args.margin)}
    for (algo, seed), pol in load_rl_policies(args.rl, cfg, ROOT / "results" / "rl").items():
        fast[(f"{algo}+shield", seed)] = shielded(pol, args.margin)

    squares = mt.squares[:args.squares] if args.squares else mt.squares
    sim = SlicingSimulator(cfg)
    rows = []
    for (fname, seed), fpol in fast.items():
        for kind in SLOW:
            slow = SlowController(kind, fc, tcfg)
            for sq in squares:
                for day in mt.test_days:
                    res = run_day(fpol, slow, sim, mt, cfg, sq, day)
                    rows.append({"fast": fname, "seed": seed, "slow": kind, "square": sq, "day": day, **res})
        print(f"done: {fname} seed {seed}")
    df = pd.DataFrame(rows)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    cols = ["energy", "switches_per_day", "shortfall_slots_%", "urllc_violation_prob",
            "noncritical_sla", "sla_embb", "sla_mmtc"]
    per_seed = df.groupby(["fast", "slow", "seed"], sort=False)[cols].mean()
    g = per_seed.groupby(level=["fast", "slow"], sort=False)
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print(g.mean().round(3))
        print("std over seeds:\n", g.std().round(3))
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
