"""Evaluate slicing policies (baselines and trained RL agents) on identical test traces.

Baselines sanity check:
    python -m src.evaluate --loads 0.5 0.8 1.0 1.2
E2 (5 methods, load 1.0):
    python -m src.evaluate --rl ppo dqn --out results/e2.csv
E3 (load sensitivity):
    python -m src.evaluate --rl ppo dqn --loads 0.5 0.8 1.0 1.2 --out results/e3.csv
E4 (unseen burstier traffic):
    python -m src.evaluate --rl ppo dqn --scenario configs/scenario_bursty.yaml --out results/e4.csv
E6 (safety shield: margin sweep -> efficiency vs URLLC-risk Pareto front):
    python -m src.evaluate --methods fixed proportional --rl ppo dqn --shield-sweep 1.0 1.25 1.5 2.0 3.0 --out results/e6.csv
E7 (telemetry attacks; shield at the MAC vs in the RIC):
    python -m src.evaluate --methods greedy --rl ppo dqn --shield-sweep 1.5 --shield-placement mac ric \\
        --attack configs/attack_hide_urllc.yaml --attack-sweep 0 0.25 0.5 0.75 --out results/e7_hide.csv
Every run also writes <out>_tail.csv: pooled URLLC tail statistics per (load, method, seed).
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from functools import partial

from .baselines import BASELINES, greedy_policy
from .env.simulator import LATENCY_CAP_MS, SLICES, URLLC, SlicingSimulator, allocate_prb, load_config
from .attacks import Attack, attacked
from .shield import shielded

ROOT = Path(__file__).resolve().parents[1]
TEST_SEED_OFFSET = 10_000  # test traces: 10 000+ (training >= 100 000, tuning/validation < 1 000)
ACTION_MODE = {"ppo": "continuous", "dqn": "discrete"}
METRICS = ["sla_embb", "sla_urllc", "sla_mmtc", "sla_all", "urllc_latency_mean_ms",
           "urllc_latency_p95_ms", "urllc_latency_p99_ms", "urllc_max_outage_ms",
           "utilization", "waste", "return"]
TAIL = ["urllc_violation_prob", "urllc_starved_prob", "urllc_latency_p99_ms",
        "urllc_latency_p999_ms", "urllc_max_outage_ms", "noncritical_sla"]


def longest_run(flags: np.ndarray) -> int:
    """Length of the longest run of True values (consecutive violated intervals)."""
    best = run = 0
    for f in flags:
        run = run + 1 if f else 0
        best = max(best, run)
    return best


def run_episode(policy: Callable[[SlicingSimulator], np.ndarray], sim: SlicingSimulator,
                trace_seed: int, load: float, sink: dict | None = None) -> dict:
    """Run one episode. If `sink` is given, per-interval URLLC latency and SLA flags
    are appended to it (pooled tail statistics over many episodes)."""
    sim.reset(seed=trace_seed, load=load)
    rows = []
    done = False
    while not done:
        info = sim.step(policy(sim))
        rows.append(info)
        done = info["done"]
    ok = np.array([r["sla_ok"] for r in rows])                 # (T, 3)
    lat_u = np.array([r["latency_ms"][URLLC] for r in rows])
    out = {f"sla_{s}": 100 * ok[:, i].mean() for i, s in enumerate(SLICES)}
    if sink is not None:
        sink.setdefault("lat", []).append(lat_u)
        sink.setdefault("ok", []).append(ok)
    out.update({
        "sla_all": 100 * ok.all(axis=1).mean(),
        "urllc_latency_mean_ms": lat_u.mean(),
        "urllc_latency_p95_ms": np.percentile(lat_u, 95),
        "urllc_latency_p99_ms": np.percentile(lat_u, 99),
        "urllc_max_outage_ms": 1e3 * sim.dt * longest_run(~ok[:, URLLC]),
        "utilization": 100 * np.mean([r["utilization"] for r in rows]),
        "waste": 100 * np.mean([r["waste"] for r in rows]),
        "return": float(np.sum([r["reward"] for r in rows])),
    })
    return out


def rl_policy(model_path: Path, algo: str, cfg: dict) -> Callable[[SlicingSimulator], np.ndarray]:
    """Wrap a trained model as a policy(sim) -> PRB split (deterministic actions).
    Uses Stable-Baselines3 when installed, otherwise the NumPy re-implementation
    of the same networks (src/sb3_numpy.py), which gives the same decisions."""
    from .env.actions import continuous_to_prb, discrete_action_table
    try:
        from stable_baselines3 import DQN, PPO
        model = (PPO if algo == "ppo" else DQN).load(str(model_path), device="cpu")
    except ImportError:
        from .sb3_numpy import load
        model = load(model_path, algo)
    if algo == "ppo":
        to_prb = lambda a, n: continuous_to_prb(a, n)  # noqa: E731
    else:  # DQN picks a split of the trained 100-PRB grid, applied as shares of the current PRBs
        table = discrete_action_table(int(cfg["n_prb"]), int(cfg["discrete_grid"]))
        to_prb = lambda a, n: allocate_prb(table[int(a)].astype(float), n)  # noqa: E731

    def policy(sim: SlicingSimulator) -> np.ndarray:
        action, _ = model.predict(sim.observation(), deterministic=True)
        return to_prb(action, sim.n_prb)
    return policy


def load_rl_policies(algos, cfg: dict, rl_dir: Path) -> dict:
    """{(algo, seed): policy} for every results/rl/<algo>/seed<k>/model.zip found."""
    policies = {}
    for algo in algos:
        runs = sorted((rl_dir / algo).glob("seed*/model.zip"))
        if not runs:
            raise FileNotFoundError(f"no trained model in {rl_dir / algo} - run src.train first")
        for path in runs:
            seed = int(path.parent.name.removeprefix("seed"))
            policies[(algo, seed)] = rl_policy(path, algo, cfg)
    return policies


def evaluate(policies: dict, cfg: dict, loads, n_episodes: int,
             seed_offset: int = TEST_SEED_OFFSET) -> tuple[pd.DataFrame, pd.DataFrame]:
    """policies: {(method, seed): policy}. Every policy sees the same traces.
    Returns per-episode metrics and pooled URLLC tail statistics per (load, method, seed)."""
    sim = SlicingSimulator(cfg)
    records, tails = [], []
    for load in loads:
        for (name, seed), policy in policies.items():
            sink: dict = {}
            for ep in range(n_episodes):
                res = run_episode(policy, sim, seed_offset + ep, load, sink)
                records.append({"method": name, "seed": seed, "load": load, "episode": ep, **res})
            lat = np.concatenate(sink["lat"])
            ok = np.concatenate(sink["ok"])
            starved = lat >= LATENCY_CAP_MS          # URLLC traffic but zero PRB in that interval
            lat = np.where(starved, np.inf, lat)     # unbounded delay: percentiles become inf
            outage = max(longest_run(~o[:, URLLC]) for o in sink["ok"])
            tails.append({
                "method": name, "seed": seed, "load": load, "n_intervals": len(lat),
                "urllc_violation_prob": 100 * (~ok[:, URLLC]).mean(),
                "urllc_starved_prob": 100 * starved.mean(),
                "urllc_latency_p99_ms": np.percentile(lat, 99, method="higher"),
                "urllc_latency_p999_ms": np.percentile(lat, 99.9, method="higher"),
                "urllc_max_outage_ms": 1e3 * sim.dt * outage,
                # efficiency of the non-critical slices: mean of eMBB and mMTC SLA compliance
                "noncritical_sla": 100 * ok[:, [s for s in range(len(SLICES)) if s != URLLC]].mean(),
            })
    return pd.DataFrame.from_records(records), pd.DataFrame.from_records(tails)


def tail_summary(tail: pd.DataFrame) -> pd.DataFrame:
    """Mean ± std over training seeds of the pooled tail statistics."""
    g = tail.replace(np.inf, np.nan).groupby(["load", "method"], sort=False)[TAIL]
    has_inf = tail.groupby(["load", "method"], sort=False)[TAIL].agg(lambda c: np.isinf(c).any())
    mean, std = g.mean(), g.std()
    out = pd.DataFrame(index=mean.index)
    for c in TAIL:
        out[c] = ["inf" if inf else (f"{m:.2f}" if pd.isna(s) else f"{m:.2f} ± {s:.2f}")
                  for m, s, inf in zip(mean[c], std[c], has_inf[c])]
    return out


def aggregate(df: pd.DataFrame) -> pd.DataFrame:
    """Mean over test episodes per (load, method, seed), then mean/std over training seeds.
    Baselines are deterministic (one 'seed'), so their std is NaN."""
    per_seed = df.groupby(["load", "method", "seed"], sort=False)[METRICS].mean()
    g = per_seed.groupby(level=["load", "method"], sort=False)
    mean, std = g.mean(), g.std()
    return pd.concat([mean, std.add_suffix("_std")], axis=1)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    agg = aggregate(df)
    cols = ["sla_embb", "sla_urllc", "sla_mmtc", "sla_all", "urllc_latency_p95_ms",
            "utilization", "waste"]
    out = pd.DataFrame(index=agg.index)
    for c in cols:
        out[c] = [f"{m:.1f}" if pd.isna(s) else f"{m:.1f} ± {s:.1f}"
                  for m, s in zip(agg[c], agg[f"{c}_std"])]
    return out


def key_result(df: pd.DataFrame, load: float = 1.0, agent: str = "ppo") -> str:
    """Key sentence of the project, computed from the results (never typed by hand)."""
    agg = aggregate(df).xs(load, level="load")
    heur = [m for m in agg.index if m in BASELINES]
    if agent not in agg.index or not heur:
        return ""
    best = agg.loc[heur, "sla_all"].idxmax()
    viol_a = 100 - agg.loc[agent, "sla_urllc"]
    viol_h = 100 - agg.loc[best, "sla_urllc"]
    rel = 100 * (viol_h - viol_a) / viol_h if viol_h > 0 else float("nan")
    trend = f"{rel:.0f} % fewer" if rel >= 0 else f"{-rel:.0f} % more"
    return (f"{agent.upper()} meets all three SLAs in {agg.loc[agent, 'sla_all']:.1f} % of intervals "
            f"vs {agg.loc[best, 'sla_all']:.1f} % for the best heuristic ({best}) at load {load:.0%}; "
            f"URLLC violations: {viol_a:.2f} % vs {viol_h:.2f} % ({trend}).")


def build_policies(base: dict, rl: dict, margins, attack=None, placements=("mac",)) -> dict:
    """All evaluated policies, each deciding from the (possibly attacked) telemetry.
    mac shield: floor computed from the true buffers; ric shield: from the attacked telemetry."""
    pols = {k: attacked(pol, attack) for k, pol in {**base, **rl}.items()}
    for m in margins:
        # greedy with URLLC margin m + the same guaranteed minimum as the shield (fair comparison)
        g = shielded(partial(greedy_policy, urllc_margin=m), m)
        pols[(f"greedy@{m:g}", 0)] = (shielded(attacked(g, attack), m) if "mac" in placements
                                      else attacked(g, attack))
        for (algo, seed), pol in rl.items():
            if "mac" in placements:
                pols[(f"{algo}+shield@{m:g}", seed)] = shielded(attacked(pol, attack), m)
            if "ric" in placements:
                pols[(f"{algo}+shield@{m:g}/ric", seed)] = attacked(shielded(pol, m), attack)
    return pols


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=None)
    p.add_argument("--scenario", default=None, help="YAML overrides for the TEST traffic (E4)")
    p.add_argument("--methods", nargs="*", default=list(BASELINES))
    p.add_argument("--rl", nargs="*", default=[], choices=list(ACTION_MODE))
    p.add_argument("--rl-dir", default=str(ROOT / "results" / "rl"))
    p.add_argument("--loads", nargs="+", type=float, default=[1.0])
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--shield-sweep", nargs="*", type=float, default=[],
                   help="URLLC safety margins: adds greedy@m and <rl>+shield@m for each m")
    p.add_argument("--shield-placement", nargs="+", default=["mac"], choices=["mac", "ric"],
                   help="where the shield reads its measurements (E7)")
    p.add_argument("--attack", default=None, help="YAML file with an `attack:` section (E7)")
    p.add_argument("--attack-sweep", nargs="*", type=float, default=None,
                   help="attack strengths to evaluate (overrides the file's strength)")
    p.add_argument("--trace-offset", type=int, default=TEST_SEED_OFFSET,
                   help="first trace seed (10000 = test; 0 = tuning traces)")
    p.add_argument("--out", default=str(ROOT / "results" / "baselines.csv"))
    args = p.parse_args()

    import yaml
    overrides = None
    if args.scenario:
        with open(args.scenario, encoding="utf-8") as f:
            overrides = yaml.safe_load(f)
    cfg = load_config(args.config, overrides)
    base = {(m, 0): BASELINES[m] for m in args.methods}
    rl = load_rl_policies(args.rl, cfg, Path(args.rl_dir))

    attacks = [None]
    if args.attack:
        with open(args.attack, encoding="utf-8") as f:
            a = yaml.safe_load(f)["attack"]
        strengths = args.attack_sweep if args.attack_sweep is not None else [a["strength"]]
        attacks = [Attack(a["kind"], float(st), float(a.get("prob", 1.0))) for st in strengths]

    dfs, tails = [], []
    for atk in attacks:
        pols = build_policies(base, rl, args.shield_sweep, atk, args.shield_placement)
        df, tail = evaluate(pols, cfg, args.loads, args.episodes, args.trace_offset)
        for d in (df, tail):
            d.insert(0, "attack_kind", atk.kind if atk else "none")
            d.insert(1, "attack_strength", atk.strength if atk else 0.0)
        dfs.append(df)
        tails.append(tail)
    df, tail = pd.concat(dfs, ignore_index=True), pd.concat(tails, ignore_index=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    tail.to_csv(out.with_name(out.stem + "_tail.csv"), index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 20, "display.max_rows", 200):
        for (kind, st), d in df.groupby(["attack_kind", "attack_strength"], sort=False):
            t = tail[(tail["attack_kind"] == kind) & (tail["attack_strength"] == st)]
            print(f"\n=== attack: {kind}, strength {st:g} ===")
            print(summarize(d))
            print("URLLC tail statistics (pooled over all test intervals):")
            print(tail_summary(t))
            if kind == "none":
                for agent in args.rl:
                    for load in args.loads:
                        print(key_result(d, load, agent))
    print(f"\nSaved per-episode results to {args.out}")


if __name__ == "__main__":
    main()
