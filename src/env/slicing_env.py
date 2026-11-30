"""Gymnasium wrapper around SlicingSimulator.

action_mode="continuous" (PPO): Box(0, 1, (3,)) -> normalised PRB shares.
action_mode="discrete"   (DQN): Discrete(K) over all PRB splits on a grid.
"""
from __future__ import annotations

import itertools

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .simulator import SLICES, SlicingSimulator, allocate_prb, load_config


def discrete_action_table(n_prb: int, grid: int) -> np.ndarray:
    """All (eMBB, URLLC, mMTC) PRB splits that are multiples of `grid` and sum to n_prb."""
    units = n_prb // grid
    table = [(e, u, units - e - u) for e, u in itertools.product(range(units + 1), repeat=2)
             if e + u <= units]
    table = np.array(table, dtype=int) * grid
    table[:, 0] += n_prb - table.sum(axis=1)  # leftover PRBs (if n_prb % grid) go to eMBB
    return table


class SlicingEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, config: dict | None = None, action_mode: str = "continuous",
                 load: float | None = None, train_load_range: tuple | None = None,
                 trace_seeds: list | None = None):
        """load: fixed load; train_load_range: load ~ U(range) per episode;
        trace_seeds: cycle over these traffic traces (validation curves)."""
        super().__init__()
        self.cfg = config if config is not None else load_config()
        self.sim = SlicingSimulator(self.cfg)
        self.action_mode = action_mode
        self.fixed_load = load
        self.load_range = train_load_range
        self.trace_seeds = list(trace_seeds) if trace_seeds else None
        self._next_trace = 0
        self.observation_space = spaces.Box(0.0, 1.0, shape=(SlicingSimulator.obs_dim,),
                                            dtype=np.float32)
        if action_mode == "continuous":
            # Symmetric [-1, 1] as recommended by SB3; mapped to shares (a + 1) / 2.
            self.action_space = spaces.Box(-1.0, 1.0, shape=(len(SLICES),), dtype=np.float32)
        elif action_mode == "discrete":
            self.table = discrete_action_table(self.sim.n_prb, int(self.cfg["discrete_grid"]))
            self.action_space = spaces.Discrete(len(self.table))
        else:
            raise ValueError(f"unknown action_mode {action_mode!r}")

    def action_to_prb(self, action) -> np.ndarray:
        if self.action_mode == "discrete":
            return self.table[int(action)].copy()
        shares = (np.clip(np.asarray(action, dtype=float), -1.0, 1.0) + 1.0) / 2.0
        return allocate_prb(shares, self.sim.n_prb)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        options = options or {}
        # Trace seeds: tuning/validation 0-999, test 10 000+, training >= 100 000.
        if "trace_seed" in options:
            trace_seed = int(options["trace_seed"])
        elif self.trace_seeds:
            trace_seed = self.trace_seeds[self._next_trace % len(self.trace_seeds)]
            self._next_trace += 1
        else:
            trace_seed = int(self.np_random.integers(100_000, 2**31 - 1))
        if "load" in options:
            load = float(options["load"])
        elif self.fixed_load is not None:
            load = self.fixed_load
        elif self.load_range is not None:
            load = float(self.np_random.uniform(*self.load_range))
        else:
            load = None
        obs = self.sim.reset(seed=trace_seed, load=load)
        return obs, {"trace_seed": trace_seed, "load": self.sim.trace["load"]}

    def step(self, action):
        info = self.sim.step(self.action_to_prb(action))
        obs = self.sim.observation()
        # The episode is cut by a time limit, not by a terminal state -> truncated.
        return obs, info["reward"], False, info["done"], info
