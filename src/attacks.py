"""Attacks on the monitoring data (telemetry poisoning), experiment E7.

Threat model: in an O-RAN / ZSM deployment the slicing controller (RL agent or
heuristic, e.g. an xApp in the near-RT RIC) decides from KPIs reported by the
base station. An attacker who can tamper with this telemetry changes what the
controller *sees*, not what the radio *does*: the physics (queues, channel,
latency) stays true, only the measurements are corrupted.

Attack kinds (strength s):
- hide_urllc : URLLC load (queue, arrivals, latency KPI) under-reported by a fraction s,
               so the controller under-provisions the critical slice.
- cqi_spoof  : URLLC CQI over-reported by s levels (channel looks better than it is),
               so the controller thinks fewer PRBs are needed.
- noise      : multiplicative Gaussian noise of std s on queues and arrivals (all slices).
Each attack is active in a given interval with probability `prob`.

Where the safety shield sits matters:
- "mac": the shield runs in the base-station scheduler and reads the true buffers
         (outside the attack surface of the telemetry);
- "ric": the shield runs next to the controller and reads the same poisoned telemetry.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from .env.simulator import URLLC, SlicingSimulator

KINDS = ("hide_urllc", "cqi_spoof", "noise")


class MeasuredView:
    """What the controller sees: the simulator with corrupted measurements.
    Every other attribute is read from the real simulator."""

    observation = SlicingSimulator.observation
    demand_prb_estimate = SlicingSimulator.demand_prb_estimate

    def __init__(self, sim: SlicingSimulator, queue, last_arrivals, last_latency, cqi):
        self._sim = sim
        self.queue = queue
        self.last_arrivals = last_arrivals
        self.last_latency = last_latency
        self.cqi = cqi

    def __getattr__(self, name):
        return getattr(self._sim, name)


@dataclass
class Attack:
    kind: str
    strength: float
    prob: float = 1.0

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"unknown attack kind {self.kind!r}, expected one of {KINDS}")
        self._rng = np.random.default_rng(0)
        self._episode = None

    def view(self, sim: SlicingSimulator):
        """Return the (possibly corrupted) view of `sim` for the current interval."""
        key = (sim.trace["seed"], sim.trace["load"])
        if sim.t == 0 or key != self._episode:  # reproducible per episode
            self._rng = np.random.default_rng([int(sim.trace["seed"]), 7])
            self._episode = key
        if self.strength <= 0 or self._rng.uniform() >= self.prob:
            return sim
        q, a = sim.queue.copy(), sim.last_arrivals.copy()
        lat, cqi = sim.last_latency.copy(), sim.cqi.copy()
        s = self.strength
        if self.kind == "hide_urllc":
            q[URLLC] *= 1 - s
            a[URLLC] *= 1 - s
            lat[URLLC] *= 1 - s
        elif self.kind == "cqi_spoof":
            cqi[URLLC] = min(15, cqi[URLLC] + int(round(s)))
        elif self.kind == "noise":
            q *= np.clip(1 + self._rng.normal(0, s, q.shape), 0, None)
            a *= np.clip(1 + self._rng.normal(0, s, a.shape), 0, None)
        return MeasuredView(sim, q, a, lat, cqi)


def attacked(policy: Callable, attack: Attack | None) -> Callable:
    """The policy decides from the attacked telemetry."""
    if attack is None:
        return policy
    return lambda sim: policy(attack.view(sim))
