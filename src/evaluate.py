"""Evaluate slicing policies (baselines and trained RL agents) on identical test traces.

Baselines sanity check:
    python -m src.evaluate --loads 0.5 0.8 1.0 1.2
E2 (5 methods, load 1.0):
    python -m src.evaluate --rl ppo dqn --out results/e2.csv
E3 (load sensitivity):
    python -m src.evaluate --rl ppo dqn --loads 0.5 0.8 1.0 1.2 --out results/e3.csv
E4 (unseen burstier traffic):
    python -m src.evaluate --rl ppo dqn --scenario configs/scenario_bursty.yaml --out results/e4.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from .baselines import BASELINES
from .env.simulator import SLICES, URLLC, SlicingSimulator, load_config

ROOT = Path(__file__).resolve().parents[1]
TEST_SEED_OFFSET = 10_000  # test traces: 10 000+ (training >= 100 000, tuning/validation < 1 000)
ACTION_MODE = {"ppo": "continuous", "dqn": "discrete"}
METRICS = ["sla_embb", "sla_urllc", "sla_mmtc", "sla_all", "urllc_latency_mean_ms",
           "urllc_latency_p95_ms", "utilization", "waste", "return"]


def run_episode(policy: Callable[[SlicingSimulator], np.ndarray], sim: SlicingSimulator,
                trace_seed: int, load: float) -> dict:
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
    out.update({
        "sla_all": 100 * ok.all(axis=1).mean(),
        "urllc_latency_mean_ms": lat_u.mean(),
        "urllc_latency_p95_ms": np.percentile(lat_u, 95),
        "utilization": 100 * np.mean([r["utilization"] for r in rows]),
        "waste": 100 * np.mean([r["waste"] for r in rows]),
        "return": float(np.sum([r["reward"] for r in rows])),
    })
    return out


def rl_policy(model_path: Path, algo: str, cfg: dict) -> Callable[[SlicingSimulator], np.ndarray]:
    """Wrap a trained SB3 model as a policy(sim) -> PRB split (deterministic actions)."""
    from stable_baselines3 import DQN, PPO
    from .env.slicing_env import SlicingEnv

    model = (PPO if algo == "ppo" else DQN).load(str(model_path), device="cpu")
    mapper = SlicingEnv(cfg, action_mode=ACTION_MODE[algo])  # only used for action -> PRB

    def policy(sim: SlicingSimulator) -> np.ndarray:
        action, _ = model.predict(sim.observation(), deterministic=True)
        return mapper.action_to_prb(action)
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


def evaluate(policies: dict, cfg: dict, loads, n_episodes: int) -> pd.DataFrame:
    """policies: {(method, seed): policy}. Every policy sees the same test traces."""
    sim = SlicingSimulator(cfg)
    records = []
    for load in loads:
        for (name, seed), policy in policies.items():
            for ep in range(n_episodes):
                res = run_episode(policy, sim, TEST_SEED_OFFSET + ep, load)
                records.append({"method": name, "seed": seed, "load": load, "episode": ep, **res})
    return pd.DataFrame.from_records(records)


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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=None)
    p.add_argument("--scenario", default=None, help="YAML overrides for the TEST traffic (E4)")
    p.add_argument("--methods", nargs="*", default=list(BASELINES))
    p.add_argument("--rl", nargs="*", default=[], choices=list(ACTION_MODE))
    p.add_argument("--rl-dir", default=str(ROOT / "results" / "rl"))
    p.add_argument("--loads", nargs="+", type=float, default=[1.0])
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--out", default=str(ROOT / "results" / "baselines.csv"))
    args = p.parse_args()

    overrides = None
    if args.scenario:
        import yaml
        with open(args.scenario, encoding="utf-8") as f:
            overrides = yaml.safe_load(f)
    cfg = load_config(args.config, overrides)
    policies = {(m, 0): BASELINES[m] for m in args.methods}
    policies.update(load_rl_policies(args.rl, cfg, Path(args.rl_dir)))
    df = evaluate(policies, cfg, args.loads, args.episodes)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(summarize(df))
    for agent in args.rl:
        for load in args.loads:
            print(key_result(df, load, agent))
    print(f"\nSaved per-episode results to {args.out}")


if __name__ == "__main__":
    main()
