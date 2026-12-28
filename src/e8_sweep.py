"""E8b - energy vs QoS front of the slow loop: sweep of the safety-margin quantile.

For each quantile q, the reactive (persistence) and predictive (forecast) controllers get the
q-quantile of their own training residuals as margin. Same fast loop for all (greedy + MAC shield,
deterministic), 30 squares x 7 test days. The predictive front lying above / left of the reactive
one means: less energy for the same SLA compliance.

    python -m src.e8_sweep --out results/e8_sweep.csv
"""
from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from .baselines import greedy_policy
from .env.simulator import SlicingSimulator, load_config
from .forecast import NeedForecaster
from .milan import MilanTraffic, load_two_timescale_config
from .shield import shielded
from .two_timescale import SlowController, run_day

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--quantiles", nargs="+", type=float, default=[0.5, 0.7, 0.8, 0.9, 0.95, 0.99])
    p.add_argument("--out", default=str(ROOT / "results" / "e8_sweep.csv"))
    args = p.parse_args()
    cfg, tcfg = load_config(), load_two_timescale_config()
    mt = MilanTraffic(tcfg)
    period = int(tcfg["slow_loop"]["period_slots"])
    fast = shielded(partial(greedy_policy, urllc_margin=1.5), 1.5)
    sim = SlicingSimulator(cfg)
    rows = []
    for q in args.quantiles:
        fc = NeedForecaster(mt, cfg, period, q)
        for kind in ("reactive", "predictive"):
            slow = SlowController(kind, fc, tcfg)
            res = [run_day(fast, slow, sim, mt, cfg, sq, d) for sq in mt.squares for d in mt.test_days]
            r = pd.DataFrame(res).mean(numeric_only=True).to_dict()
            rows.append({"quantile": q, "slow": kind,
                         "margin_prb": fc.margin if kind == "predictive" else fc.margin_persistence, **r})
            print(f"q={q:.2f} {kind:10s} energy={r['energy']:.3f} noncritical={r['noncritical_sla']:.2f} "
                  f"shortfall={r['shortfall_slots_%']:.2f}% switches={r['switches_per_day']:.2f}")
    out = Path(args.out)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
