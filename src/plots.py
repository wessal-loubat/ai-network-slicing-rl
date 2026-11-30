"""Figures (read saved results only).

    python -m src.plots e1    # validation return vs training steps, mean ± std over seeds
    python -m src.plots e2    # 5-method comparison at load 1.0 (+ results/e2_table.csv)
    python -m src.plots e3    # SLA vs load
    python -m src.plots e4    # robustness table (results/e4_table.csv)
    python -m src.plots e5    # reward ablation v1 vs v2
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
COLORS = {"fixed": "#7f7f7f", "proportional": "#bcbd22", "greedy": "#2ca02c",
          "dqn": "#1f77b4", "ppo": "#d62728"}  # same color per method in every figure


def plot_e1(rl_dir: Path, fig_dir: Path):
    fig, ax = plt.subplots(figsize=(5, 3.2))
    for algo in ("ppo", "dqn"):
        runs = sorted((rl_dir / algo).glob("seed*/evaluations.npz"))
        if not runs:
            continue
        curves = [np.load(r) for r in runs]
        n = min(len(c["timesteps"]) for c in curves)
        steps = curves[0]["timesteps"][:n]
        ret = np.stack([c["results"][:n].mean(axis=1) for c in curves])  # (seeds, n)
        m, s = ret.mean(0), ret.std(0)
        ax.plot(steps, m, color=COLORS[algo], label=f"{algo.upper()} ({len(runs)} seeds)")
        ax.fill_between(steps, m - s, m + s, color=COLORS[algo], alpha=0.2)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1e3:.0f}k"))
    ax.set_xlabel("Training steps (decision intervals)")
    ax.set_ylabel("Validation return per episode")
    ax.set_title("E1 - Learning curves (load 1.0)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    _save(fig, fig_dir, "e1_learning_curves")


METHOD_ORDER = ["fixed", "proportional", "greedy", "dqn", "ppo"]
LABELS = {"fixed": "Fixed", "proportional": "Proportional", "greedy": "Greedy",
          "dqn": "DQN", "ppo": "PPO"}


def _save(fig, fig_dir: Path, name: str):
    fig_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(fig_dir / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    print(f"Saved {fig_dir}/{name}.(pdf|png)")


def plot_e2(csv: Path, fig_dir: Path, load: float = 1.0):
    import pandas as pd
    from .evaluate import aggregate, summarize

    df = pd.read_csv(csv)
    agg = aggregate(df).xs(load, level="load")
    methods = [m for m in METHOD_ORDER if m in agg.index]
    std = agg.filter(like="_std").fillna(0.0)  # baselines are deterministic -> no error bar

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), gridspec_kw={"width_ratios": [2.2, 1, 1]})
    groups = [("sla_embb", "eMBB"), ("sla_urllc", "URLLC"), ("sla_mmtc", "mMTC"), ("sla_all", "All 3")]
    width = 0.8 / len(methods)
    x = np.arange(len(groups))
    for i, m in enumerate(methods):
        axes[0].bar(x + (i - (len(methods) - 1) / 2) * width, [agg.loc[m, c] for c, _ in groups],
                    width, yerr=[std.loc[m, f"{c}_std"] for c, _ in groups], capsize=2,
                    color=COLORS[m], label=LABELS[m])
    axes[0].set_xticks(x, [g for _, g in groups])
    axes[0].set_ylabel("Intervals meeting the SLA (%)")
    axes[0].set_ylim(0, 105)
    axes[0].legend(ncol=len(methods), fontsize=7, loc="upper center", bbox_to_anchor=(0.5, 1.18))

    for ax, col, ylabel in [(axes[1], "urllc_latency_p95_ms", "URLLC p95 latency (ms)"),
                            (axes[2], "utilization", "PRB utilization (%)")]:
        ax.bar(range(len(methods)), [agg.loc[m, col] for m in methods],
               yerr=[std.loc[m, f"{col}_std"] for m in methods], capsize=2,
               color=[COLORS[m] for m in methods])
        ax.set_xticks(range(len(methods)), [LABELS[m] for m in methods], rotation=35, fontsize=8)
        ax.set_ylabel(ylabel)
    from .env.simulator import load_config
    axes[1].axhline(load_config()["sla"]["urllc_max_latency_ms"], ls="--", color="k", lw=0.8,
                    label="URLLC SLA")
    axes[1].legend(fontsize=7)
    for ax in axes:
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle(f"E2 - Comparison of the 5 methods (load {load:.0%}, 20 test traces)", y=1.04)
    fig.tight_layout()
    _save(fig, fig_dir, "e2_comparison")

    table = summarize(df).xs(load, level="load").reindex(methods)
    table.to_csv(csv.parent / "e2_table.csv")
    print(table.to_string())


SLA_GROUPS = [("sla_embb", "eMBB"), ("sla_urllc", "URLLC"), ("sla_mmtc", "mMTC"), ("sla_all", "All 3")]


def plot_e3(csv: Path, fig_dir: Path):
    """% of intervals meeting each SLA vs load, mean ± std over training seeds."""
    import pandas as pd
    from .evaluate import aggregate

    agg = aggregate(pd.read_csv(csv)).reset_index()
    methods = [m for m in METHOD_ORDER if m in set(agg["method"])]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.2), sharey=True)
    for ax, (col, title) in zip(axes, SLA_GROUPS):
        for m in methods:
            d = agg[agg["method"] == m].sort_values("load")
            ax.errorbar(100 * d["load"], d[col], yerr=d[f"{col}_std"].fillna(0.0), marker="o",
                        ms=3, capsize=2, color=COLORS[m], label=LABELS[m])
        ax.set_title(title)
        ax.set_xlabel("Load (% of nominal peak)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Intervals meeting the SLA (%)")
    axes[0].set_ylim(0, 105)
    axes[-1].legend(fontsize=7)
    fig.suptitle("E3 - Sensitivity to the traffic load", y=1.03)
    fig.tight_layout()
    _save(fig, fig_dir, "e3_load_sensitivity")


def table_e4(nominal_csv: Path, bursty_csv: Path, load: float = 1.0):
    """Gap between nominal test traffic (E2) and unseen burstier traffic (E4)."""
    import pandas as pd
    from .evaluate import aggregate

    nom = aggregate(pd.read_csv(nominal_csv)).xs(load, level="load")
    bur = aggregate(pd.read_csv(bursty_csv)).xs(load, level="load")
    methods = [m for m in METHOD_ORDER if m in nom.index and m in bur.index]
    rows = []
    for m in methods:
        row = {"method": m}
        for col, name in SLA_GROUPS:
            row[f"{name} nominal"] = round(nom.loc[m, col], 1)
            row[f"{name} bursty"] = round(bur.loc[m, col], 1)
            row[f"{name} delta"] = round(bur.loc[m, col] - nom.loc[m, col], 1)
        rows.append(row)
    table = pd.DataFrame(rows).set_index("method")
    out = bursty_csv.parent / "e4_table.csv"
    table.to_csv(out)
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print(table[[c for c in table.columns if "delta" in c or "All 3" in c]])
    print(f"Saved {out}")


def plot_e5(v1_csv: Path, v2_csv: Path, fig_dir: Path, load: float = 1.0):
    """Ablation: reward v1 (continuous satisfaction, beta=0) vs v2 (beta=0.5)."""
    import pandas as pd
    from .evaluate import aggregate

    v1 = aggregate(pd.read_csv(v1_csv)).xs(load, level="load")
    v2 = aggregate(pd.read_csv(v2_csv)).xs(load, level="load")
    agents = [a for a in ("ppo", "dqn") if a in v1.index and a in v2.index]
    fig, axes = plt.subplots(1, len(agents), figsize=(5.2 * len(agents), 3.3), sharey=True,
                             squeeze=False)
    x = np.arange(len(SLA_GROUPS))
    w = 0.27
    for ax, a in zip(axes[0], agents):
        bars = [("Greedy (ref.)", v2.loc["greedy"], None, COLORS["greedy"], 1.0),
                (f"{a.upper()} reward v1 (beta=0)", v1.loc[a], v1.loc[a], COLORS[a], 0.4),
                (f"{a.upper()} reward v2 (beta=0.5)", v2.loc[a], v2.loc[a], COLORS[a], 1.0)]
        for i, (label, vals, err, color, alpha) in enumerate(bars):
            ax.bar(x + (i - 1) * w, [vals[c] for c, _ in SLA_GROUPS], w, color=color, alpha=alpha,
                   yerr=None if err is None else [err[f"{c}_std"] for c, _ in SLA_GROUPS],
                   capsize=2, label=label)
        ax.set_xticks(x, [n for _, n in SLA_GROUPS])
        ax.set_title(a.upper())
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=7)
    axes[0][0].set_ylabel("Intervals meeting the SLA (%)")
    axes[0][0].set_ylim(0, 105)
    fig.suptitle(f"E5 - Reward ablation (load {load:.0%})", y=1.03)
    fig.tight_layout()
    _save(fig, fig_dir, "e5_reward_ablation")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("figure", choices=["e1", "e2", "e3", "e4", "e5"])
    p.add_argument("--rl-dir", default=str(ROOT / "results" / "rl"))
    p.add_argument("--csv", default=str(ROOT / "results" / "e2.csv"))
    p.add_argument("--fig-dir", default=str(ROOT / "figures"))
    p.add_argument("--results", default=str(ROOT / "results"))
    args = p.parse_args()
    res = Path(args.results)
    if args.figure == "e1":
        plot_e1(Path(args.rl_dir), Path(args.fig_dir))
    elif args.figure == "e2":
        plot_e2(Path(args.csv), Path(args.fig_dir))
    elif args.figure == "e3":
        plot_e3(res / "e3.csv", Path(args.fig_dir))
    elif args.figure == "e4":
        table_e4(res / "e2.csv", res / "e4.csv")
    elif args.figure == "e5":
        plot_e5(res / "e2_v1.csv", res / "e2.csv", Path(args.fig_dir))


if __name__ == "__main__":
    main()
