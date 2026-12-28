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
    fig.suptitle(f"E2 - Comparison of the 5 methods (load {load:.0%}, 20 test traces)")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=len(methods), fontsize=8, loc="upper center",
               bbox_to_anchor=(0.5, 0.95), frameon=False)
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
    fig.suptitle("E3 - Sensitivity to the traffic load")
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
    fig.suptitle(f"E5 - Reward ablation (load {load:.0%})")
    fig.tight_layout()
    _save(fig, fig_dir, "e5_reward_ablation")


def plot_e6(tail_csv: Path, fig_dir: Path, load: float = 1.0, name: str = "e6_shield_pareto",
            title: str = "E6 - Safety shield: efficiency vs URLLC risk"):
    """Pareto front: URLLC violation probability (x, log) vs non-critical SLA compliance (y).
    One line per family (greedy, PPO+shield, DQN+shield) across safety margins m."""
    import re
    import pandas as pd

    tail = pd.read_csv(tail_csv)
    tail = tail[tail["load"] == load]
    g = tail.groupby("method", sort=False)[["urllc_violation_prob", "noncritical_sla"]]
    mean, std = g.mean(), g.std().fillna(0.0)

    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    families = {"greedy": r"^greedy@([\d.]+)$", "dqn": r"^dqn\+shield@([\d.]+)$",
                "ppo": r"^ppo\+shield@([\d.]+)$"}
    for fam, pat in families.items():
        pts = sorted((float(re.match(pat, m).group(1)), m) for m in mean.index if re.match(pat, m))
        if not pts:
            continue
        xs = [max(mean.loc[m, "urllc_violation_prob"], 1e-2) for _, m in pts]
        ys = [mean.loc[m, "noncritical_sla"] for _, m in pts]
        label = "Greedy (margin m)" if fam == "greedy" else f"{fam.upper()} + shield (margin m)"
        ax.errorbar(xs, ys, xerr=[std.loc[m, "urllc_violation_prob"] for _, m in pts],
                    yerr=[std.loc[m, "noncritical_sla"] for _, m in pts], color=COLORS[fam],
                    marker="o", ms=4, capsize=2, label=label)
        for (mg, _), x, y in zip(pts, xs, ys):
            ax.annotate(f"m={mg:g}", (x, y), textcoords="offset points", xytext=(4, 4),
                        fontsize=6, color=COLORS[fam])
    for m in ("dqn", "ppo", "fixed", "proportional"):  # unshielded reference points
        if m in mean.index:
            ax.errorbar(max(mean.loc[m, "urllc_violation_prob"], 1e-2), mean.loc[m, "noncritical_sla"],
                        xerr=std.loc[m, "urllc_violation_prob"], yerr=std.loc[m, "noncritical_sla"],
                        marker="x", ms=7, ls="none", color=COLORS[m], label=f"{LABELS[m]} (no shield)")
    ax.set_xscale("log")
    ax.set_xlabel("URLLC violation probability (% of 10-ms intervals, log)")
    ax.set_ylabel("eMBB + mMTC SLA compliance (%)")
    ax.set_title(f"{title} (load {load:.0%})")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=7)
    fig.tight_layout()
    _save(fig, fig_dir, name)


def plot_e7(tail_csv: Path, fig_dir: Path, name: str, load: float = 1.0):
    """URLLC violation probability and non-critical SLA compliance vs attack strength.
    Line style: plain controller (dashed), shield at the MAC (solid), shield in the RIC (dotted)."""
    import pandas as pd

    tail = pd.read_csv(tail_csv)
    tail = tail[tail["load"] == load]
    kind = tail["attack_kind"].iloc[-1]
    g = tail.groupby(["method", "attack_strength"], sort=False)[["urllc_violation_prob", "noncritical_sla"]]
    mean, std = g.mean(), g.std().fillna(0.0)
    methods = list(dict.fromkeys(tail["method"]))

    def style(m):
        fam = m.split("+")[0].split("@")[0]
        protected = "shield" in m or "@" in m          # greedy@m carries the MAC floor too
        ls = ":" if m.endswith("/ric") else ("-" if protected else "--")
        suffix = " + shield (RIC)" if m.endswith("/ric") else (" + shield (MAC)" if protected else "")
        return COLORS.get(fam, "k"), ls, LABELS.get(fam, fam) + suffix

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for m in methods:
        d_m = mean.loc[m].sort_index()
        s_m = std.loc[m].reindex(d_m.index)
        color, ls, lab = style(m)
        for ax, col in zip(axes, ["urllc_violation_prob", "noncritical_sla"]):
            y = d_m[col].clip(lower=1e-2) if col == "urllc_violation_prob" else d_m[col]
            ax.errorbar(d_m.index, y, yerr=s_m[col], color=color, ls=ls, marker="o", ms=3,
                        capsize=2, label=lab)
    unit = "CQI levels added" if kind == "cqi_spoof" else ("noise std" if kind == "noise"
                                                         else "fraction of URLLC load hidden")
    for ax in axes:
        ax.set_xlabel(f"Attack strength ({unit})")
        ax.grid(alpha=0.3, which="both")
    axes[0].set_yscale("log")
    axes[0].set_ylabel("URLLC violation probability (%, log)")
    axes[1].set_ylabel("eMBB + mMTC SLA compliance (%)")
    fig.suptitle(f"E7 - Telemetry attack '{kind}' (load {load:.0%})")
    fig.tight_layout()
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=4,
               fontsize=8, frameon=False)
    _save(fig, fig_dir, name)


def plot_e8(csv: Path, fig_dir: Path, square: int | None = None, day: str = "2013-11-13"):
    """E8: slow-loop strategies on real traffic (bars) + one real day (capacity vs need)."""
    import pandas as pd
    from .env.simulator import load_config
    from .forecast import NeedForecaster
    from .milan import MilanTraffic, load_two_timescale_config
    from .two_timescale import SLOW, SlowController, capacity_timeline

    df = pd.read_csv(csv)
    cols = ["energy", "urllc_violation_prob", "noncritical_sla", "switches_per_day"]
    per_seed = df.groupby(["fast", "slow", "seed"], sort=False)[cols].mean()
    g = per_seed.groupby(level=["fast", "slow"], sort=False)
    mean, std = g.mean(), g.std().fillna(0.0)
    fasts = list(dict.fromkeys(df["fast"]))
    slow_colors = {"static": "#7f7f7f", "reactive": "#ff7f0e", "predictive": "#9467bd", "oracle": "#17becf"}

    fig = plt.figure(figsize=(13, 6.4))
    gs = fig.add_gridspec(2, 4, height_ratios=[1, 1.1])
    titles = {"energy": "Energy (relative to max mode)", "urllc_violation_prob": "URLLC violations (%)",
              "noncritical_sla": "eMBB + mMTC SLA (%)", "switches_per_day": "Mode switches per day"}
    w = 0.8 / len(SLOW)
    for j, col in enumerate(cols):
        ax = fig.add_subplot(gs[0, j])
        x = np.arange(len(fasts))
        for i, sk in enumerate(SLOW):
            ax.bar(x + (i - 1.5) * w, [mean.loc[(f, sk), col] for f in fasts], w,
                   yerr=[std.loc[(f, sk), col] for f in fasts], capsize=2,
                   color=slow_colors[sk], label=sk)
        ax.set_xticks(x, ["Greedy + shield" if f == "greedy" else f.upper().replace("+SHIELD", " + shield")
                          for f in fasts], fontsize=8)
        ax.set_title(titles[col], fontsize=9)
        ax.grid(axis="y", alpha=0.3)
        if col == "urllc_violation_prob":
            ax.set_yscale("log")
    fig.axes[0].legend(fontsize=7, title="slow loop", title_fontsize=7)

    cfg, tcfg = load_config(), load_two_timescale_config()
    mt = MilanTraffic(tcfg)
    sl = tcfg["slow_loop"]
    fc = NeedForecaster(mt, cfg, int(sl["period_slots"]), float(sl["forecast_quantile"]))
    if square is None:  # the square with the busiest weekday profile among the median ones
        square = sorted(mt.squares, key=lambda q: fc.series[q].mean())[len(mt.squares) // 2]
    ax = fig.add_subplot(gs[1, :])
    hours = np.arange(144) / 6
    need = None
    for sk, ls, lw in (("reactive", "-", 3.0), ("predictive", "--", 1.8), ("oracle", ":", 1.6)):
        need, cap = capacity_timeline(SlowController(sk, fc, tcfg), mt, cfg, square, day)
        ax.step(hours, cap * sl["target_util"], where="post", color=slow_colors[sk], lw=lw, ls=ls,
                label=f"{sk}: 90 % of active capacity")
    ax.plot(hours, need, color="k", lw=1.2, label="true PRB need (real traffic)")
    ax.set_xlabel(f"Hour of day, square {square}, {day} (test day, Milan local time)")
    ax.set_ylabel("PRBs")
    ax.set_xticks(range(0, 25, 3))
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, ncol=4, loc="upper left")
    fig.suptitle("E8 - Two-timescale control on real Milan traffic: slow loop (capacity mode, 30 min) "
                 "+ fast loop (10 ms)")
    fig.tight_layout()
    _save(fig, fig_dir, "e8_two_timescale")


def plot_e8b(sweep_csv: Path, e8_csv: Path, fig_dir: Path):
    """E8b: energy vs eMBB+mMTC SLA front of the slow loop (margin quantile sweep) + switches."""
    import pandas as pd
    sw = pd.read_csv(sweep_csv)
    e8 = pd.read_csv(e8_csv)
    e8 = e8[e8["fast"] == "greedy"].groupby("slow")[["energy", "noncritical_sla", "switches_per_day"]].mean()
    colors = {"reactive": "#ff7f0e", "predictive": "#9467bd", "static": "#7f7f7f", "oracle": "#17becf"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [1.5, 1]})
    for kind, mk in (("reactive", "o"), ("predictive", "s")):
        d = sw[sw["slow"] == kind].sort_values("quantile")
        axes[0].plot(d["energy"], d["noncritical_sla"], marker=mk, color=colors[kind], label=kind)
        for _, r in d.iterrows():
            axes[0].annotate(f"q={r['quantile']:g}", (r["energy"], r["noncritical_sla"]), fontsize=6,
                             textcoords="offset points", xytext=(4, -9 if kind == "reactive" else 4),
                             color=colors[kind])
        axes[1].plot(d["quantile"], d["switches_per_day"], marker=mk, color=colors[kind], label=kind)
    for kind in ("static", "oracle"):
        axes[0].plot(e8.loc[kind, "energy"], e8.loc[kind, "noncritical_sla"], marker="*", ms=11,
                     ls="none", color=colors[kind], label=f"{kind} (reference)")
    axes[0].set_xlabel("Energy (relative to the largest mode)")
    axes[0].set_ylabel("eMBB + mMTC SLA compliance (%)")
    axes[0].set_title("Energy vs QoS (margin quantile q swept)", fontsize=10)
    axes[1].set_xlabel("Margin quantile q")
    axes[1].set_ylabel("Capacity-mode switches per day")
    axes[1].set_title("Reconfigurations", fontsize=10)
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.suptitle("E8b - Slow loop on real Milan traffic: reactive vs predictive (30 squares x 7 test days)")
    fig.tight_layout()
    _save(fig, fig_dir, "e8b_energy_qos_front")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("figure", choices=["e1", "e2", "e3", "e4", "e5", "e6", "e6b",
                                      "e7-hide", "e7-cqi", "e7-noise", "e8", "e8b"])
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
    elif args.figure == "e6":
        plot_e6(res / "e6_tail.csv", Path(args.fig_dir))
    elif args.figure == "e8":
        plot_e8(res / "e8.csv", Path(args.fig_dir))
    elif args.figure == "e8b":
        plot_e8b(res / "e8_sweep.csv", res / "e8.csv", Path(args.fig_dir))
    elif args.figure.startswith("e7-"):
        short = args.figure.removeprefix("e7-")
        plot_e7(res / f"e7_{short}_tail.csv", Path(args.fig_dir), name=f"e7_attack_{short}")
    elif args.figure == "e6b":  # same front under unseen bursty traffic
        plot_e6(res / "e6_bursty_tail.csv", Path(args.fig_dir), name="e6_shield_pareto_bursty",
                title="E6b - Safety shield under unseen bursts")


if __name__ == "__main__":
    main()
