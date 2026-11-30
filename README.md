# AI-Driven RAN Slicing with Reinforcement Learning (5G/6G)

> **Key result:** _to be filled after E2 (no number is reported before the code produces it)._

A reinforcement-learning agent splits 100 PRBs every 10 ms between three network slices
(eMBB, URLLC, mMTC) under day/night traffic with random bursts, and is compared with
fixed, proportional and greedy (priority) baselines. The loop follows the ETSI ZSM
closed-loop idea: monitor (queues, CQI, demand) → decide (policy) → execute (PRB split).

## Quick start
```bash
pip install -r requirements.txt
python -m pytest -q                                   # env + baselines tests
python -m src.evaluate --loads 0.5 0.8 1.0 1.2        # baselines on test traces
python -m src.train --algo ppo --seeds 0 --timesteps 5000   # smoke test
python -m src.train --algo ppo && python -m src.train --algo dqn   # E1 (5 seeds each)
python -m src.plots e1                                # figures/e1_learning_curves.(pdf|png)
```

## Model
| Element | Choice |
|---|---|
| Resources | 100 PRBs (180 kHz) per 10 ms interval |
| Channel | per-slice CQI, AR(1) around nominal (eMBB 10, URLLC 8, mMTC 6), 3GPP TS 38.214 CQI table 1 |
| Traffic | Poisson packets × day/night profile × random bursts |
| Observation (15) | per slice: queue, served PRBs, latency, CQI, last demand (normalised to [0, 1]) |
| Action | PPO: 3 continuous shares; DQN: 66 splits on a 10-PRB grid |
| Reward | mean slice satisfaction − 1.0 × URLLC violation − 0.2 × wasted PRB fraction |
| SLAs | eMBB ≥ min(25 Mbit/s, offered); URLLC drain time ≤ 5 ms, no drop; mMTC access ≥ 95 % |

All parameters: `configs/env.yaml`, `configs/train.yaml`.

## Seeds
Tuning/validation traces: 0–999 · test traces: 10 000+ · training traces: ≥ 100 000.
All methods are evaluated on the same test traces.

## Repository
```
configs/  src/env/simulator.py  src/env/slicing_env.py  src/baselines.py
src/train.py  src/evaluate.py  src/plots.py  tests/  results/  figures/  report/
```
