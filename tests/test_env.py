"""Unit tests for the simulator, the baselines and the Gymnasium wrapper.
Run: python -m pytest -q"""
import numpy as np
import pytest

from src.baselines import BASELINES, fixed_policy, greedy_policy
from src.env.simulator import (EMBB, MMTC, URLLC, SlicingSimulator, allocate_prb,
                               generate_trace, load_config)
from src.evaluate import run_episode


@pytest.fixture
def cfg():
    return load_config()


# ---------------------------------------------------------------- allocation
@pytest.mark.parametrize("shares", [[1, 1, 1], [0.6, 0.2, 0.2], [0, 0, 0], [1, 0, 0],
                                    [0.333, 0.333, 0.334], [1e-9, 5, 3]])
def test_allocate_prb_sums_to_n(shares):
    prb = allocate_prb(np.array(shares), 100)
    assert prb.sum() == 100 and (prb >= 0).all()


def test_allocate_prb_random():
    rng = np.random.default_rng(0)
    for _ in range(500):
        prb = allocate_prb(rng.uniform(size=3), 100)
        assert prb.sum() == 100 and (prb >= 0).all()


# ---------------------------------------------------------------- traffic
def test_trace_reproducible(cfg):
    a = generate_trace(cfg, 7, 1.0, 200)
    b = generate_trace(cfg, 7, 1.0, 200)
    c = generate_trace(cfg, 8, 1.0, 200)
    assert np.array_equal(a["arrivals"], b["arrivals"]) and np.array_equal(a["cqi"], b["cqi"])
    assert not np.array_equal(a["arrivals"], c["arrivals"])


def test_load_scales_traffic(cfg):
    low = np.mean([generate_trace(cfg, s, 0.5, 200)["arrivals"].sum() for s in range(30)])
    high = np.mean([generate_trace(cfg, s, 1.0, 200)["arrivals"].sum() for s in range(30)])
    assert 1.8 < high / low < 2.2


def test_cqi_in_range(cfg):
    cqi = generate_trace(cfg, 3, 1.0, 500)["cqi"]
    lo, hi = cfg["cqi_range"]
    assert cqi.min() >= lo and cqi.max() <= hi


# ---------------------------------------------------------------- dynamics
def test_bit_conservation(cfg):
    sim = SlicingSimulator(cfg)
    sim.reset(seed=1, load=1.2)
    rng = np.random.default_rng(1)
    for _ in range(sim.horizon):
        q0 = sim.queue.copy()
        info = sim.step(allocate_prb(rng.uniform(size=3), sim.n_prb))
        lhs = sim.queue
        rhs = q0 + info["arrivals_bits"] - info["served_bits"] - info["dropped_bits"]
        assert np.allclose(lhs, rhs)
        assert (sim.queue >= 0).all() and (sim.queue <= sim.buffer + 1e-6).all()


def test_no_urllc_prb_violates_urllc_sla(cfg):
    sim = SlicingSimulator(cfg)
    sim.reset(seed=2, load=1.0)
    info = sim.step(np.array([50, 0, 50]))
    assert not info["sla_ok"][URLLC]
    assert info["reward"] < 0  # URLLC penalty dominates


def test_observation_bounds(cfg):
    sim = SlicingSimulator(cfg)
    obs = sim.reset(seed=4, load=1.2)
    for _ in range(sim.horizon):
        assert obs.shape == (15,) and obs.min() >= 0 and obs.max() <= 1
        sim.step(np.array([20, 0, 80]))
        obs = sim.observation()


def test_waste_when_overprovisioned(cfg):
    sim = SlicingSimulator(cfg)
    sim.reset(seed=5, load=0.5)
    info = sim.step(np.array([0, 100, 0]))  # all PRBs to a light slice
    assert info["waste"] > 0.5


@pytest.mark.parametrize("beta", [0.0, 0.5, 1.0])
def test_reward_formula(beta):
    cfg = load_config(overrides={"reward": {"sla_indicator_weight": beta}})
    sim = SlicingSimulator(cfg)
    sim.reset(seed=8, load=1.2)
    rw = cfg["reward"]
    for prb in ([60, 20, 20], [90, 5, 5], [10, 10, 80]):
        info = sim.step(np.array(prb))
        slice_term = np.mean((1 - beta) * info["satisfaction"] + beta * info["sla_ok"])
        expected = (slice_term - rw["urllc_violation_penalty"] * (not info["sla_ok"][URLLC])
                    - rw["waste_penalty"] * info["waste"])
        assert np.isclose(info["reward"], expected)


# ---------------------------------------------------------------- baselines
@pytest.mark.parametrize("name", list(BASELINES))
def test_baselines_valid(cfg, name):
    sim = SlicingSimulator(cfg)
    for load in (0.5, 1.2):
        sim.reset(seed=6, load=load)
        for _ in range(sim.horizon):
            prb = BASELINES[name](sim)
            assert prb.sum() == sim.n_prb and (prb >= 0).all()
            sim.step(prb)


def test_greedy_protects_urllc(cfg):
    sim = SlicingSimulator(cfg)
    res = {n: np.mean([run_episode(BASELINES[n], sim, s, 1.0)["sla_urllc"] for s in range(10)])
           for n in BASELINES}
    assert res["greedy"] > res["fixed"] and res["greedy"] > res["proportional"]
    assert res["greedy"] > 95


def test_fixed_wastes_under_low_load(cfg):
    sim = SlicingSimulator(cfg)
    low = np.mean([run_episode(fixed_policy, sim, s, 0.5)["waste"] for s in range(10)])
    high = np.mean([run_episode(fixed_policy, sim, s, 1.2)["waste"] for s in range(10)])
    assert low > high and low > 40  # % of PRBs allocated but unused


def test_greedy_gives_urllc_priority_under_overload(cfg):
    sim = SlicingSimulator(load_config(overrides={"peak_prb_demand": {"urllc": 40, "embb": 200, "mmtc": 200}}))
    sim.reset(seed=0, load=1.0)
    sim.step(np.array([34, 33, 33]))  # fill state with a first observation
    prb = greedy_policy(sim)
    assert prb[URLLC] > prb[MMTC] and prb[URLLC] > 33


# ---------------------------------------------------------------- safety shield
def test_apply_floor():
    from src.shield import apply_floor
    for prb, floor in (([60, 10, 30], 25), ([100, 0, 0], 40), ([0, 0, 100], 100), ([50, 30, 20], 10)):
        out = apply_floor(np.array(prb), floor, 100)
        assert out.sum() == 100 and (out >= 0).all()
        assert out[URLLC] >= min(floor, 100)
        if prb[URLLC] >= floor:
            assert np.array_equal(out, prb)  # no-op when the policy already meets the floor


def test_shield_reduces_urllc_violations(cfg):
    from src.baselines import proportional_policy
    from src.shield import shielded
    sim = SlicingSimulator(cfg)
    base = np.mean([run_episode(proportional_policy, sim, s, 1.0)["sla_urllc"] for s in range(5)])
    safe = np.mean([run_episode(shielded(proportional_policy, 1.5), sim, s, 1.0)["sla_urllc"]
                    for s in range(5)])
    assert safe > base + 50  # proportional ignores the latency budget; the shield fixes it


def test_greedy_margin_override(cfg):
    from src.baselines import greedy_policy
    sim = SlicingSimulator(cfg)
    sim.reset(seed=3, load=1.0)
    sim.step(np.array([34, 33, 33]))
    assert greedy_policy(sim, urllc_margin=3.0)[URLLC] >= greedy_policy(sim, urllc_margin=1.0)[URLLC]


def test_tail_statistics(cfg):
    from src.evaluate import evaluate
    df, tail = evaluate({("greedy", 0): BASELINES["greedy"]}, cfg, [1.0], 3)
    assert len(df) == 3 and len(tail) == 1
    t = tail.iloc[0]
    assert t["n_intervals"] == 3 * cfg["horizon"]
    assert t["urllc_latency_p999_ms"] >= t["urllc_latency_p99_ms"]
    assert np.isclose(t["urllc_violation_prob"], 100 - df["sla_urllc"].mean())


# ---------------------------------------------------------------- telemetry attacks
def test_attack_corrupts_view_not_physics(cfg):
    from src.attacks import Attack
    sim = SlicingSimulator(cfg)
    sim.reset(seed=4, load=1.0)
    sim.step(np.array([50, 25, 25]))
    true_q = sim.queue.copy()
    view = Attack("hide_urllc", 0.5).view(sim)
    assert np.isclose(view.demand_prb_estimate()[URLLC], 0.5 * sim.demand_prb_estimate()[URLLC])
    assert view.observation().shape == (15,)
    assert np.array_equal(sim.queue, true_q)  # the real state is untouched
    spoof = Attack("cqi_spoof", 3).view(sim)
    assert spoof.cqi[URLLC] == min(15, sim.cqi[URLLC] + 3)


def test_zero_strength_attack_is_identity(cfg):
    from src.attacks import Attack, attacked
    sim = SlicingSimulator(cfg)
    clean = run_episode(BASELINES["greedy"], sim, 11, 1.0)
    same = run_episode(attacked(BASELINES["greedy"], Attack("hide_urllc", 0.0)), sim, 11, 1.0)
    assert clean == same


def test_mac_shield_resists_hidden_urllc_load(cfg):
    from src.attacks import Attack, attacked
    from src.shield import shielded
    sim = SlicingSimulator(cfg)
    atk = Attack("hide_urllc", 0.75)
    hit = np.mean([run_episode(attacked(BASELINES["greedy"], atk), sim, s, 1.0)["sla_urllc"]
                   for s in range(5)])
    mac = np.mean([run_episode(shielded(attacked(BASELINES["greedy"], atk), 1.5), sim, s, 1.0)["sla_urllc"]
                   for s in range(5)])
    ric = np.mean([run_episode(attacked(shielded(BASELINES["greedy"], 1.5), atk), sim, s, 1.0)["sla_urllc"]
                   for s in range(5)])
    assert mac > hit + 20     # the attack hurts the controller, the MAC-level shield restores URLLC
    assert mac > ric + 20     # a shield reading the poisoned telemetry is fooled too


# ---------------------------------------------------------------- Gymnasium
def test_gym_env_api(cfg):
    gym = pytest.importorskip("gymnasium")
    from src.env.slicing_env import SlicingEnv, discrete_action_table

    table = discrete_action_table(100, 10)
    assert len(table) == 66 and (table.sum(axis=1) == 100).all()

    for mode in ("continuous", "discrete"):
        env = SlicingEnv(cfg, action_mode=mode, train_load_range=(0.5, 1.2))
        obs, info = env.reset(seed=0)
        assert env.observation_space.contains(obs)
        obs2, _ = env.reset(seed=0)
        assert np.array_equal(obs, obs2)  # same seed -> same episode
        steps, truncated = 0, False
        while not truncated:
            obs, r, terminated, truncated, info = env.step(env.action_space.sample())
            assert env.observation_space.contains(obs) and isinstance(r, float) and not terminated
            steps += 1
        assert steps == cfg["horizon"]


def test_sb3_check_env(cfg):
    pytest.importorskip("stable_baselines3")
    from stable_baselines3.common.env_checker import check_env
    from src.env.slicing_env import SlicingEnv

    for mode in ("continuous", "discrete"):
        check_env(SlicingEnv(cfg, action_mode=mode), warn=True)
