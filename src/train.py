"""Train PPO (continuous shares) or DQN (discrete PRB grid) on the slicing env.

Smoke test:   python -m src.train --algo ppo --seeds 0 --timesteps 5000
E1 (full):    python -m src.train --algo ppo && python -m src.train --algo dqn

Outputs per run in results/rl/<algo>/seed<k>/:
  model.zip, evaluations.npz (validation curve), monitor/*.monitor.csv (training episodes)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import yaml
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.utils import set_random_seed

from .env.simulator import load_config
from .env.slicing_env import SlicingEnv

ROOT = Path(__file__).resolve().parents[1]
ACTION_MODE = {"ppo": "continuous", "dqn": "discrete"}


def build_model(algo: str, env, hp: dict, seed: int):
    hp = dict(hp)
    hp.pop("n_envs")
    policy_kwargs = {"net_arch": hp.pop("net_arch")}
    cls = PPO if algo == "ppo" else DQN
    return cls("MlpPolicy", env, seed=seed, policy_kwargs=policy_kwargs, verbose=0, **hp)


def train_one(algo: str, seed: int, env_cfg: dict, tcfg: dict, timesteps: int, out_root: Path):
    out = out_root / algo / f"seed{seed}"
    out.mkdir(parents=True, exist_ok=True)
    set_random_seed(seed)
    hp = tcfg[algo]
    mode = ACTION_MODE[algo]

    train_env = make_vec_env(
        lambda: SlicingEnv(env_cfg, action_mode=mode,
                           train_load_range=tuple(env_cfg["train_load_range"])),
        n_envs=hp["n_envs"], seed=seed, monitor_dir=str(out / "monitor"))
    eval_env = Monitor(SlicingEnv(env_cfg, action_mode=mode, load=tcfg["val_load"],
                                  trace_seeds=tcfg["val_trace_seeds"]))
    eval_cb = EvalCallback(
        eval_env, n_eval_episodes=len(tcfg["val_trace_seeds"]),
        eval_freq=max(tcfg["eval_every_steps"] // hp["n_envs"], 1),
        log_path=str(out), best_model_save_path=None, deterministic=True, verbose=0)

    model = build_model(algo, train_env, hp, seed)
    model.learn(total_timesteps=timesteps, callback=eval_cb, progress_bar=False)
    model.save(out / "model")
    train_env.close()
    print(f"[{algo} seed {seed}] done -> {out}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--algo", choices=["ppo", "dqn"], required=True)
    p.add_argument("--seeds", nargs="+", type=int, default=None)
    p.add_argument("--timesteps", type=int, default=None)
    p.add_argument("--env-config", default=None)
    p.add_argument("--train-config", default=str(ROOT / "configs" / "train.yaml"))
    p.add_argument("--out", default=str(ROOT / "results" / "rl"))
    args = p.parse_args()

    env_cfg = load_config(args.env_config)
    with open(args.train_config, encoding="utf-8") as f:
        tcfg = yaml.safe_load(f)
    seeds = args.seeds if args.seeds is not None else tcfg["seeds"]
    timesteps = args.timesteps or tcfg["total_timesteps"]
    for seed in seeds:
        train_one(args.algo, seed, env_cfg, tcfg, timesteps, Path(args.out))


if __name__ == "__main__":
    main()
