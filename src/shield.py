"""Safety shield for the critical slice (URLLC).

The shield sits between the policy and the radio scheduler (ZSM "execute" step).
It computes the PRB floor the URLLC slice needs to drain its buffer within the
latency budget, and if the policy gave less, it takes the missing PRBs from the
other slices (proportionally to what they received). Otherwise the policy's
decision is applied unchanged: the RL agent keeps full control above the floor.

This is the isolation-vs-efficiency trade-off of network slicing made explicit:
a guaranteed (dedicated-like) floor for the critical slice, shared and learned
allocation for everything else.
"""
from __future__ import annotations

from typing import Callable

import numpy as np

from .env.simulator import URLLC, SlicingSimulator, allocate_prb


MIN_PRB = 2  # PRBs always reserved for URLLC (guaranteed minimum, avoids starvation)


def urllc_floor(sim: SlicingSimulator, margin: float, min_prb: int = MIN_PRB) -> int:
    """PRBs needed so that the estimated URLLC drain time stays <= Lmax,
    using the persistence estimate of the offered load, times a safety margin,
    and never less than `min_prb` (a sporadic packet must not find zero PRBs)."""
    demand = sim.demand_prb_estimate()[URLLC]
    need = demand * (1e3 * sim.dt / sim.urllc_lmax) * margin
    return int(min(sim.n_prb, max(min_prb, np.ceil(need - 1e-9))))


def apply_floor(prb: np.ndarray, floor: int, n_prb: int) -> np.ndarray:
    """Raise prb[URLLC] to `floor`, taking PRBs from the other slices pro rata."""
    prb = np.asarray(prb, dtype=int).copy()
    deficit = floor - prb[URLLC]
    if deficit <= 0:
        return prb
    others = [s for s in range(len(prb)) if s != URLLC]
    pool = prb[others]
    keep = pool.sum() - deficit
    new_others = allocate_prb(pool, keep) if pool.sum() > 0 else np.zeros_like(pool)
    prb[others] = new_others
    prb[URLLC] = n_prb - new_others.sum()
    return prb


def shielded(policy: Callable[[SlicingSimulator], np.ndarray], margin: float,
             min_prb: int = MIN_PRB) -> Callable[[SlicingSimulator], np.ndarray]:
    """Wrap any policy(sim) -> PRB split with the URLLC safety floor."""
    def safe_policy(sim: SlicingSimulator) -> np.ndarray:
        return apply_floor(policy(sim), urllc_floor(sim, margin, min_prb), sim.n_prb)
    return safe_policy
