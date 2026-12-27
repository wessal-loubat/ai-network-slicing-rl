"""Classical slicing policies. Each policy maps the simulator state to an
integer PRB split (eMBB, URLLC, mMTC) summing to n_prb. They only use
information available before scheduling: backlog, last arrivals, current CQI."""
from __future__ import annotations

import numpy as np

from .env.simulator import EMBB, MMTC, SLICES, URLLC, SlicingSimulator, allocate_prb, bits_per_prb, per_slice


def fixed_policy(sim: SlicingSimulator) -> np.ndarray:
    """Static shares (BALANCED mode 60/20/20), whatever the traffic."""
    return allocate_prb(per_slice(sim.cfg["fixed_shares"]), sim.n_prb)


def proportional_policy(sim: SlicingSimulator) -> np.ndarray:
    """Shares proportional to the estimated PRB demand of each slice."""
    return allocate_prb(sim.demand_prb_estimate(), sim.n_prb)


def greedy_policy(sim: SlicingSimulator, urllc_margin: float | None = None) -> np.ndarray:
    """Strict priority URLLC > eMBB > mMTC, each served up to its SLA need
    (times a safety margin). Leftover PRBs go to eMBB (elastic best effort).
    urllc_margin overrides the URLLC margin of the config (shield sweep, E6)."""
    demand = sim.demand_prb_estimate()
    bpp = bits_per_prb(sim.cfg, sim.cqi)
    margin = per_slice(sim.cfg["greedy_margin"])
    if urllc_margin is not None:
        margin[URLLC] = urllc_margin
    # URLLC: drain time <= Lmax  <=>  capacity >= offered * dt / Lmax.
    need_u = demand[URLLC] * (1e3 * sim.dt / sim.urllc_lmax)
    need_e = min(demand[EMBB], sim.rmin_bits / bpp[EMBB])
    need_m = demand[MMTC]

    prb = np.zeros(len(SLICES), dtype=int)
    left = sim.n_prb
    for s, need in ((URLLC, need_u), (EMBB, need_e), (MMTC, need_m)):
        give = min(left, int(np.ceil(need * margin[s] - 1e-9)))
        prb[s] = give
        left -= give
    prb[EMBB] += left
    return prb


BASELINES = {
    "fixed": fixed_policy,
    "proportional": proportional_policy,
    "greedy": greedy_policy,
}
