"""Action -> PRB split mappings (shared by the Gymnasium env and evaluation; no Gymnasium import)."""
from __future__ import annotations

import itertools

import numpy as np

from .simulator import allocate_prb


def discrete_action_table(n_prb: int, grid: int) -> np.ndarray:
    """All (eMBB, URLLC, mMTC) PRB splits that are multiples of `grid` and sum to n_prb."""
    units = n_prb // grid
    table = [(e, u, units - e - u) for e, u in itertools.product(range(units + 1), repeat=2)
             if e + u <= units]
    table = np.array(table, dtype=int) * grid
    table[:, 0] += n_prb - table.sum(axis=1)  # leftover PRBs (if n_prb % grid) go to eMBB
    return table


def continuous_to_prb(action, n_prb: int) -> np.ndarray:
    """PPO action in [-1, 1]^3 -> shares (a + 1) / 2 -> integer PRB split."""
    shares = (np.clip(np.asarray(action, dtype=float), -1.0, 1.0) + 1.0) / 2.0
    return allocate_prb(shares, n_prb)
