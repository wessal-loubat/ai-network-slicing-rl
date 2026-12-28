"""Pure-NumPy RAN slicing simulator (no Gymnasium dependency).

One step = one decision interval (dt_s). At each step the controller splits
n_prb Physical Resource Blocks between 3 slices (eMBB, URLLC, mMTC). Each
slice is a fluid queue (bits): arrivals are added, the allocated capacity
is served, overflow above the buffer size is dropped.

The traffic/CQI trace of an episode is generated at reset from its own seed
and does not depend on the actions, so every policy can be evaluated on
exactly the same trace.
"""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import yaml

SLICES = ("embb", "urllc", "mmtc")
EMBB, URLLC, MMTC = 0, 1, 2

# 3GPP TS 38.214 Table 5.2.2.1-2 (4-bit CQI table 1): spectral efficiency
# in bit/s/Hz, indexed by CQI (index 0 = out of range).
CQI_EFFICIENCY = np.array([
    0.0, 0.1523, 0.2344, 0.3770, 0.6016, 0.8770, 1.1758, 1.4766,
    1.9141, 2.4063, 2.7305, 3.3223, 3.9023, 4.5234, 5.1152, 5.5547,
])

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "env.yaml"
LATENCY_CAP_MS = 1e3  # latency reported when a slice has traffic but no PRB


def _deep_update(base: dict, override: dict) -> dict:
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_update(base[key], value)
        else:
            base[key] = value
    return base


def load_config(path: str | Path | None = None, overrides: dict | None = None) -> dict:
    """Load the YAML config and apply nested overrides."""
    with open(path or DEFAULT_CONFIG, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if overrides:
        cfg = _deep_update(copy.deepcopy(cfg), overrides)
    return cfg


def per_slice(cfg_entry: dict) -> np.ndarray:
    """Convert a {embb:, urllc:, mmtc:} dict to an array in SLICES order."""
    return np.array([float(cfg_entry[s]) for s in SLICES])


def bits_per_prb(cfg: dict, cqi: np.ndarray) -> np.ndarray:
    """Bits one PRB carries during one interval at the given CQI."""
    return CQI_EFFICIENCY[np.asarray(cqi, dtype=int)] * cfg["prb_bandwidth_hz"] * cfg["dt_s"]


def allocate_prb(shares: np.ndarray, n_prb: int) -> np.ndarray:
    """Turn non-negative shares into an integer PRB split summing to n_prb
    (largest-remainder rounding). All-zero shares -> equal split."""
    shares = np.clip(np.asarray(shares, dtype=float), 0.0, None)
    total = shares.sum()
    if not np.isfinite(total) or total <= 1e-12:
        shares = np.ones_like(shares)
        total = shares.sum()
    raw = shares / total * n_prb
    prb = np.floor(raw).astype(int)
    remainder = n_prb - prb.sum()
    if remainder > 0:
        order = np.argsort(-(raw - prb), kind="stable")
        prb[order[:remainder]] += 1
    return prb


def generate_trace(cfg: dict, seed: int, load: float, horizon: int) -> dict:
    """Generate arrivals (bits) and CQI for each slice and step.

    Traffic = Poisson packets whose mean follows a day/night profile
    (random start phase) and random bursts (flash crowds / device storms).
    """
    rng = np.random.default_rng(seed)
    n = len(SLICES)
    nominal_cqi = per_slice(cfg["nominal_cqi"]).astype(int)
    peak_bits = per_slice(cfg["peak_prb_demand"]) * bits_per_prb(cfg, nominal_cqi) * load
    pkt = per_slice(cfg["packet_bits"])
    amp = per_slice(cfg["day_amplitude"])
    p_burst = per_slice(cfg["burst"]["start_prob"])
    mean_dur = per_slice(cfg["burst"]["mean_duration"])
    mult = per_slice(cfg["burst"]["multiplier"])
    cqi_lo, cqi_hi = cfg["cqi_range"]

    phase = rng.uniform()
    t = np.arange(horizon)
    # Profile in [1 - amp, 1]; peak (=1) at phase 0.5 of the day.
    day = 0.5 * (1 - np.cos(2 * np.pi * (phase + t / cfg["day_period_steps"])))
    profile = (1 - amp)[None, :] + amp[None, :] * day[:, None]          # (T, n)

    burst_left = np.zeros(n, dtype=int)
    burst_on = np.zeros((horizon, n), dtype=bool)
    cqi = np.zeros((horizon, n), dtype=int)
    rho, sigma = cfg["cqi_ar_coef"], cfg["cqi_noise_std"]
    x = nominal_cqi + rng.normal(0, sigma / np.sqrt(1 - rho**2), size=n)  # stationary start
    for k in range(horizon):
        start = (burst_left == 0) & (rng.uniform(size=n) < p_burst)
        burst_left[start] = rng.geometric(1.0 / mean_dur[start])
        burst_on[k] = burst_left > 0
        burst_left = np.maximum(burst_left - 1, 0)
        # AR(1) around the nominal CQI (slow fading / mobility, mean-reverting).
        x = nominal_cqi + rho * (x - nominal_cqi) + rng.normal(0, sigma, size=n)
        cqi[k] = np.clip(np.rint(x), cqi_lo, cqi_hi)

    mean_bits = peak_bits[None, :] * profile * np.where(burst_on, mult[None, :], 1.0)
    arrivals = rng.poisson(mean_bits / pkt[None, :]) * pkt[None, :]
    return {"arrivals": arrivals.astype(float), "cqi": cqi, "burst": burst_on,
            "load": load, "seed": seed}


class SlicingSimulator:
    """Closed-loop RAN slicing simulator (Monitor -> decide -> Execute)."""

    obs_dim = 5 * len(SLICES)

    def __init__(self, config: dict | None = None):
        self.cfg = config if config is not None else load_config()
        c = self.cfg
        self.n_prb = int(c["n_prb"])
        self.dt = float(c["dt_s"])
        self.horizon = int(c["horizon"])
        self.buffer = per_slice(c["buffer_bits"])
        self.lat_ref = per_slice(c["latency_ref_ms"])
        self.rmin_bits = float(c["sla"]["embb_min_rate_bps"]) * self.dt
        self.urllc_lmax = float(c["sla"]["urllc_max_latency_ms"])
        self.mmtc_min = float(c["sla"]["mmtc_min_access_ratio"])
        w = per_slice(c["reward"]["weights"])
        self.w = w / w.sum()
        self.trace = None

    # ------------------------------------------------------------------ API
    def reset(self, seed: int, load: float | None = None) -> np.ndarray:
        load = self.cfg["load"] if load is None else load
        return self.reset_with_trace(generate_trace(self.cfg, seed, load, self.horizon))

    def reset_with_trace(self, trace: dict) -> np.ndarray:
        """Start an episode on a given trace (dict with arrivals (T, 3), cqi (T, 3), seed, load),
        e.g. real traffic. The episode length is the trace length."""
        self.trace = trace
        self.horizon = len(trace["arrivals"])
        self.n_prb = int(self.cfg["n_prb"])
        self.t = 0
        self.queue = np.zeros(len(SLICES))
        self.last_arrivals = np.zeros(len(SLICES))
        self.last_served_prb = np.zeros(len(SLICES))
        self.last_latency = np.zeros(len(SLICES))
        return self.observation()

    @property
    def cqi(self) -> np.ndarray:
        """CQI reported for the current interval (known before scheduling)."""
        return self.trace["cqi"][min(self.t, self.horizon - 1)]

    def demand_prb_estimate(self) -> np.ndarray:
        """Persistence estimate of the PRBs needed now: backlog + last arrivals."""
        return (self.queue + self.last_arrivals) / bits_per_prb(self.cfg, self.cqi)

    def observation(self) -> np.ndarray:
        """15 features in [0, 1]: queue, served PRBs, latency, CQI, demand (x3 slices)."""
        feats = [
            self.queue / self.buffer,
            self.last_served_prb / self.n_prb,
            self.last_latency / (4 * self.lat_ref),
            self.cqi / 15.0,
            self.last_arrivals / bits_per_prb(self.cfg, self.cqi) / self.n_prb,
        ]
        return np.clip(np.concatenate(feats), 0.0, 1.0).astype(np.float32)

    def step(self, prb: np.ndarray) -> dict:
        """Apply an integer PRB split (sums to n_prb) and advance one interval."""
        prb = np.asarray(prb, dtype=int)
        assert prb.shape == (len(SLICES),) and (prb >= 0).all() and prb.sum() == self.n_prb, prb
        assert self.t < self.horizon, "episode finished, call reset()"

        bpp = bits_per_prb(self.cfg, self.cqi)
        arrivals = self.trace["arrivals"][self.t]
        capacity = prb * bpp
        offered = self.queue + arrivals
        served = np.minimum(offered, capacity)
        queue = offered - served
        dropped = np.maximum(queue - self.buffer, 0.0)
        queue -= dropped

        # Estimated latency = time to drain the offered bits at the allocated rate.
        with np.errstate(divide="ignore", invalid="ignore"):
            latency = np.where(capacity > 0, 1e3 * self.dt * offered / capacity,
                               np.where(offered > 0, LATENCY_CAP_MS, 0.0))
        latency = np.minimum(latency, LATENCY_CAP_MS)

        # Per-slice satisfaction in [0, 1] and SLA flags.
        embb_target = min(self.rmin_bits, offered[EMBB])
        sat_e = 1.0 if embb_target <= 0 else min(1.0, served[EMBB] / embb_target)
        ok_e = served[EMBB] >= embb_target - 1e-9
        ok_u = latency[URLLC] <= self.urllc_lmax and dropped[URLLC] == 0
        sat_u = 1.0 if ok_u else min(self.urllc_lmax / max(latency[URLLC], 1e-9), 1.0) * (dropped[URLLC] == 0)
        access = 1.0 if offered[MMTC] <= 0 else served[MMTC] / offered[MMTC]
        sat_m = min(1.0, access / self.mmtc_min)
        ok_m = access >= self.mmtc_min - 1e-9
        sat = np.array([sat_e, sat_u, sat_m])
        sla_ok = np.array([ok_e, ok_u, ok_m], dtype=bool)

        used_prb = served / bpp
        waste = float((prb - used_prb).sum() / self.n_prb)
        rw = self.cfg["reward"]
        # beta mixes the continuous satisfaction (dense shaping) with the binary SLA
        # indicator (what is actually evaluated). beta = 0 -> reward v1.
        beta = float(rw.get("sla_indicator_weight", 0.0))
        slice_term = (1 - beta) * (self.w * sat).sum() + beta * (self.w * sla_ok).sum()
        reward = float(slice_term - rw["urllc_violation_penalty"] * (not ok_u)
                       - rw["waste_penalty"] * waste)

        # Update state.
        self.queue = queue
        self.last_arrivals = arrivals
        self.last_served_prb = used_prb
        self.last_latency = latency
        self.t += 1

        return {
            "reward": reward,
            "done": self.t >= self.horizon,
            "prb": prb,
            "sla_ok": sla_ok,
            "satisfaction": sat,
            "latency_ms": latency,
            "utilization": float(used_prb.sum() / self.n_prb),
            "waste": waste,
            "dropped_bits": dropped,
            "served_bits": served,
            "arrivals_bits": arrivals,
        }
