# Safe and Attack-Resilient Reinforcement Learning for 5G/6G RAN Slicing

> **Key results (v2: safety shield + telemetry attacks).**
> With a safety shield in the base-station scheduler (MAC), **DQN halves URLLC violations** vs the best heuristic (**0.73 % vs 1.47 %** of 10-ms intervals)
> at the same eMBB + mMTC SLA compliance (**59.9 % vs 60.3 %**), and cuts the URLLC **p99.9 latency from 54.9 ms to 8.1 ms**.
> Under **telemetry poisoning** that hides 75 % of the URLLC load, priority scheduling collapses (**100 %** URLLC violations), DQN alone degrades to **14 %**,
> and **DQN + MAC shield stays at 0.80 %**, while a shield reading the same poisoned telemetry (RIC) protects nothing (**13.95 %**).
> Lesson: a guardrail protects only if it sits **outside the attack surface**; RL then adds efficiency on top of a guaranteed floor.

![E6 - safety shield Pareto front](figures/e6_shield_pareto.png)

<details><summary>v1 key result (RL vs heuristics, no shield)</summary>

> At nominal load, DQN matches the best heuristic (strict-priority greedy): **37.5 %** of 10-ms intervals meet all three slice SLAs.
> It outperforms it under overload (**24.8 % vs 20.4 %** at 120 % load) and under unseen bursty traffic (**20.3 % vs 16.9 %**), and keeps mMTC SLA compliance at **72.0 % vs 40.3 %** for greedy.
> The price: more URLLC violations (**4.65 % vs 1.47 %** at nominal load). PPO protects URLLC best (1.24 % violations) but sacrifices eMBB.
> Main lesson: the RL agent optimises its reward, not the SLA metric; **the reward defines the slice trade-off** (ablation E5).
</details>

![E2 - comparison of the 5 methods](figures/e2_comparison.png)

## Problem

A 5G/6G cell shares 100 Physical Resource Blocks (PRBs) every 10 ms between three network slices:
**eMBB** (broadband, needs throughput), **URLLC** (critical communications, needs ≤ 5 ms latency) and
**mMTC** (IoT, needs ≥ 95 % access). Traffic changes all the time (day/night cycle, random bursts).
Can a reinforcement-learning agent split the PRBs better than classical rules, in a zero-touch
closed loop (ETSI ZSM: monitor → decide → execute)?

## Method

| Element | Choice |
|---|---|
| Simulator | Pure-NumPy fluid-queue model, wrapped as a Gymnasium environment |
| Channel | Per-slice CQI, AR(1) around nominal values (eMBB 10, URLLC 8, mMTC 6); spectral efficiency from 3GPP TS 38.214 CQI table 1 |
| Traffic | Poisson packets × time-compressed day/night profile × random bursts |
| Observation (15) | Per slice: queue, served PRBs, estimated latency, CQI, last demand (all in [0, 1]) |
| Action | PPO: 3 continuous shares; DQN: 66 splits on a 10-PRB grid |
| Reward (v2) | mean over slices of [0.5 × satisfaction + 0.5 × 1(SLA met)] − 1.0 × 1(URLLC violated) − 0.2 × wasted PRB fraction |
| SLAs | eMBB ≥ min(25 Mbit/s, offered); URLLC buffer drain time ≤ 5 ms, no drop; mMTC served/pending ≥ 95 % |
| Baselines | Fixed 60/20/20 · Proportional to demand · Greedy priority URLLC > eMBB > mMTC with safety margins |
| Training | Stable-Baselines3, 200k steps, 5 seeds per algorithm, load ~ U(0.5, 1.2) |
| Evaluation | 20 test traces never used for training or tuning, identical for all methods |

All parameters are in `configs/env.yaml` and `configs/train.yaml`.
Trace seeds: tuning/validation 0–999 · test 10 000+ · training ≥ 100 000.
RL results are mean ± std over the 5 training seeds; baselines are deterministic.

## Results

### E2 - Five methods at nominal load (% of intervals meeting the SLA)

| Method | eMBB | URLLC | mMTC | All 3 | URLLC p95 latency (ms) | PRB utilization (%) |
|---|---|---|---|---|---|---|
| Fixed | 84.2 | 79.5 | 40.0 | 28.1 | 9.1 | 71.1 |
| Proportional | 80.6 | 17.6 | 59.4 | 16.6 | 50.8 | 77.0 |
| Greedy | 80.1 | 98.5 | 40.3 | 37.5 | 4.2 | 70.9 |
| DQN | 52.1 ± 8.6 | 95.4 ± 1.9 | 72.0 ± 3.3 | 37.5 ± 4.6 | 4.8 ± 0.4 | 64.2 ± 3.2 |
| PPO | 21.7 ± 1.3 | 98.8 ± 0.3 | 76.3 ± 1.9 | 17.9 ± 1.7 | 3.8 ± 0.1 | 61.7 ± 0.2 |

### E3 - Load sensitivity

![E3](figures/e3_load_sensitivity.png)

All three SLAs met, DQN vs greedy: 85.3 vs 86.3 % (50 % load), 55.0 vs 59.6 % (80 %),
37.5 vs 37.5 % (100 %), 24.8 vs 20.4 % (120 %). Under overload, RL keeps mMTC much higher at the expense of eMBB.

### E4 - Robustness to unseen bursty traffic (bursts 3× more frequent, 1.5× stronger)

| Method | All 3, nominal | All 3, bursty | Gap |
|---|---|---|---|
| Fixed | 28.1 | 9.7 | −18.4 |
| Proportional | 16.6 | 7.2 | −9.3 |
| Greedy | 37.5 | 16.9 | −20.6 |
| DQN | 37.5 | 20.3 | −17.2 |
| PPO | 17.9 | 8.4 | −9.5 |

URLLC violations under bursts: greedy 3.72 %, PPO 7.18 %, DQN 8.99 %.

### E5 - Reward ablation

![E5](figures/e5_reward_ablation.png)

Reward v1 used only the continuous satisfaction (β = 0): a small eMBB throughput shortfall barely lowered
the reward but counted as a full SLA violation, so the agents sacrificed eMBB. Adding the binary SLA
indicator (β = 0.5) raised DQN's eMBB compliance from 39.8 % to 52.1 % and its all-three score from
32.0 % to 37.5 %; PPO changed little (16.9 % → 17.9 %).

### E1 - Learning curves

![E1](figures/e1_learning_curves.png)

## v2 - Safety shield and telemetry attacks (E6, E7)

**Safety shield** (`src/shield.py`). Between the controller and the scheduler, the shield computes the PRBs the URLLC
slice needs to drain its buffer within 5 ms (persistence estimate of the load × margin *m*, never fewer than 2 PRBs) and, if
the controller gave less, takes the missing PRBs from the other slices pro rata. Above that floor the RL decision is applied
unchanged: a guaranteed, dedicated-like floor for the critical slice, learned sharing for the rest (the isolation vs efficiency
trade-off of network slicing). The shield is applied to the already trained agents: no retraining.
"Greedy@m" is the priority heuristic with URLLC margin *m* and the same floor rule (fair comparison).

**Tail metrics** (pooled over 4,000 test intervals per method and seed): URLLC violation probability, p99 / p99.9 latency,
longest outage, starvation (URLLC traffic but zero PRB), and eMBB + mMTC SLA compliance (efficiency).

### E6 - Efficiency vs URLLC risk, nominal load (margin sweep m = 1 … 3)

| Method (m = 1.5) | URLLC violations (%) | URLLC p99.9 latency (ms) | Longest outage (ms) | eMBB + mMTC SLA (%) |
|---|---|---|---|---|
| Greedy | 1.47 | 54.9 | 10 | 60.3 |
| DQN, no shield | 4.65 ± 1.89 | 9.9 ± 1.5 | 52 ± 18 | 62.0 ± 3.2 |
| **DQN + shield** | **0.73 ± 0.21** | **8.1 ± 0.4** | **10** | **59.9 ± 2.7** |
| PPO, no shield | 1.24 ± 0.27 | 7.2 ± 0.2 | 42 ± 16 | 49.0 ± 1.6 |
| PPO + shield | 0.44 ± 0.04 | 7.0 ± 0.2 | 10 | 47.6 ± 1.7 |

DQN + shield dominates the greedy front: at m = 1.25 it is better on both axes (1.30 % violations, 61.5 % efficiency vs 1.47 % and 60.3 %).
Without the shield the shielded floor is missing during traffic peaks: longest URLLC outage 52 ms vs 10 ms.

### E6b - Same sweep under unseen bursty traffic

![E6b](figures/e6_shield_pareto_bursty.png)

RL + shield reaches lower risk than greedy can (2.8 % vs 3.35 % at best) and a 4× lower URLLC p99.9 latency (13.4 vs 52.0 ms at m = 1.5),
but at a cost in efficiency (41.0 % vs 47.5 %). A floor of ~2.8 % violations and 50-ms outages remains for every method and margin:
the shield reacts one interval late at burst onset (persistence estimate), which motivates traffic prediction (next step).

### E7 - Telemetry poisoning: shield in the scheduler (MAC) vs next to the controller (RIC)

Threat model: an attacker tampers with the KPIs the controller reads (O-RAN/ZSM telemetry); the radio physics is untouched.
`hide_urllc` under-reports the URLLC load, `cqi_spoof` over-reports the URLLC channel quality, `noise` perturbs all queues.
The MAC shield reads the true buffers; the RIC shield reads the same poisoned telemetry as the controller.

![E7 hide](figures/e7_attack_hide.png)

| URLLC violations (%) | no attack | hide 75 % of URLLC load | CQI +4 levels | noise σ = 1 |
|---|---|---|---|---|
| Greedy | 1.48 | 100.00 | 91.20 | 35.12 |
| DQN | 4.65 | 13.98 | 15.22 | 6.40 |
| PPO | 1.24 | 3.97 | 4.31 | 1.58 |
| Greedy + MAC shield | 1.48 | 1.48 | 1.48 | 1.05 |
| **DQN + MAC shield** | **0.73** | **0.80** | **1.02** | **0.70** |
| DQN + RIC shield | 0.73 | 13.95 | 15.22 | 4.46 |

Efficiency under the strongest attacks (eMBB + mMTC SLA, %): DQN + MAC shield 58.7 / 60.1 / 56.9 vs greedy + MAC shield 49.3 / 52.4 / 36.3.
Rule-based priority scheduling trusts one estimate and collapses; the RL agents degrade gracefully (they were not trained against attacks:
their robustness comes from using several features and keeping URLLC slack). Other attacks: `figures/e7_attack_cqi.png`, `figures/e7_attack_noise.png`.

## Limitations

- RL does not dominate: it trades eMBB (and, for DQN, URLLC) for mMTC. For a critical URLLC slice
  (defence, public safety), a safety layer (hard URLLC priority, safe RL) is still needed.
- Simplified fluid-queue simulator, no ns-3 / OpenAirInterface; synthetic traffic.
- SLAs are checked on every 10-ms interval, stricter than SLAs averaged over a window.
- PPO's learning curve was still rising at 200k steps.
- The shield uses a persistence estimate: under bursts a residual ~2.8 % of URLLC violations remains (reaction one interval late).
- E7 attacks are simple, non-adaptive perturbations; the RL agents were not trained adversarially.

Next steps (in progress): real traffic from the Telecom Italia Milan dataset (train and test on different days) and traffic
prediction in the agent's observation to anticipate bursts; then O-RAN xApp deployment.

## Reproduce

Python 3.12. From the repository root:

```bash
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q               # environment, baselines, reward, shield, attacks

python -m src.train --algo ppo    # 5 seeds, ~30 min on a laptop CPU
python -m src.train --algo dqn    # 5 seeds, ~40 min
python -m src.plots e1

python -m src.evaluate --rl ppo dqn --out results/e2.csv && python -m src.plots e2
python -m src.evaluate --rl ppo dqn --loads 0.5 0.8 1.0 1.2 --out results/e3.csv && python -m src.plots e3
python -m src.evaluate --rl ppo dqn --scenario configs/scenario_bursty.yaml --out results/e4.csv && python -m src.plots e4
python -m src.plots e5            # needs results/e2_v1.csv (reward v1, sla_indicator_weight: 0)

# v2: safety shield (E6) and telemetry attacks (E7), no retraining
python -m src.evaluate --methods fixed proportional --rl ppo dqn --shield-sweep 1.0 1.25 1.5 2.0 3.0 --out results/e6.csv
python -m src.evaluate --methods fixed proportional --rl ppo dqn --shield-sweep 1.0 1.25 1.5 2.0 3.0 --scenario configs/scenario_bursty.yaml --out results/e6_bursty.csv
python -m src.evaluate --methods greedy --rl ppo dqn --shield-sweep 1.5 --shield-placement mac ric --attack configs/attack_hide_urllc.yaml --attack-sweep 0 0.25 0.5 0.75 --out results/e7_hide.csv
python -m src.evaluate --methods greedy --rl ppo dqn --shield-sweep 1.5 --shield-placement mac ric --attack configs/attack_cqi_spoof.yaml --attack-sweep 0 1 2 3 4 --out results/e7_cqi.csv
python -m src.evaluate --methods greedy --rl ppo dqn --shield-sweep 1.5 --shield-placement mac ric --attack configs/attack_noise.yaml --attack-sweep 0 0.25 0.5 1.0 --out results/e7_noise.csv
python -m src.plots e6 && python -m src.plots e6b && python -m src.plots e7-hide && python -m src.plots e7-cqi && python -m src.plots e7-noise
```

Evaluation does not need PyTorch: when Stable-Baselines3 is not installed, `src/sb3_numpy.py` reads the trained weights from
`model.zip` and runs the same networks in NumPy (it reproduces the Stable-Baselines3 E2 results on every test episode; `tests/test_sb3_numpy.py`).

## Repository

```
configs/   env.yaml (simulator, SLAs, reward) · train.yaml · scenario_bursty.yaml (E4) · attack_*.yaml (E7)
src/env/   simulator.py (NumPy model) · slicing_env.py (Gymnasium wrapper)
src/       baselines.py · shield.py · attacks.py · train.py · evaluate.py · plots.py · sb3_numpy.py
tests/     test_env.py
results/   per-episode CSVs, tables, trained models (results/rl)
figures/   PNG (README) and PDF (report)
```

## References

- X. Foukas, G. Patounas, A. Elmokashfi, M. K. Marina, "Network Slicing in 5G: Survey and Challenges," *IEEE Communications Magazine*, 55(5), 2017.
- C. Benzaïd, T. Taleb, "AI-driven Zero Touch Network and Service Management in 5G and Beyond: Challenges and Research Directions," *IEEE Network*, 34(2), 2020.
- W. Saad, M. Bennis, M. Chen, "A Vision of 6G Wireless Systems: Applications, Trends, Technologies, and Open Research Problems," arXiv:1902.10265.
- G. Barlacchi et al., "A multi-source dataset of urban life in the city of Milan and the Province of Trentino," *Scientific Data*, 2:150055, 2015.
- 3GPP TS 38.214, "NR; Physical layer procedures for data" (CQI tables).
- J. Schulman et al., "Proximal Policy Optimization Algorithms," arXiv:1707.06347, 2017.
- V. Mnih et al., "Human-level control through deep reinforcement learning," *Nature*, 518, 2015.
- A. Raffin et al., "Stable-Baselines3: Reliable Reinforcement Learning Implementations," *JMLR*, 22(268), 2021.

Author: Wessal Loubat (ENSEEIHT, Toulouse INP).
