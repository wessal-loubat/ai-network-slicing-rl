"""Tests of the real-traffic generator, the forecaster and the two-timescale loop (E8)."""
from functools import partial
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not (ROOT / "data" / "milan" / "milan_selected.csv").exists(),
                                reason="Milan data not extracted (scripts/prepare_milan.py)")


@pytest.fixture(scope="module")
def setup():
    from src.env.simulator import load_config
    from src.forecast import NeedForecaster
    from src.milan import MilanTraffic, load_two_timescale_config
    cfg, tcfg = load_config(), load_two_timescale_config()
    mt = MilanTraffic(tcfg)
    fc = NeedForecaster(mt, cfg, int(tcfg["slow_loop"]["period_slots"]), 0.9)
    return cfg, tcfg, mt, fc


def test_normalisation_uses_training_days_only(setup):
    _, tcfg, mt, _ = setup
    sq = mt.squares[0]
    train = np.concatenate([mt.day_profile(sq, d) for d in mt.train_days])
    q = np.quantile(train, tcfg["milan"]["norm_quantile"], axis=0)
    assert np.allclose(q, 1.0, atol=1e-6)


def test_train_and_test_days_disjoint(setup):
    _, _, mt, _ = setup
    assert not set(mt.train_days) & set(mt.test_days)


def test_trace_is_reproducible(setup):
    cfg, tcfg, mt, _ = setup
    a = mt.trace(cfg, mt.squares[1], mt.test_days[0])
    b = mt.trace(cfg, mt.squares[1], mt.test_days[0])
    assert np.array_equal(a["arrivals"], b["arrivals"])
    assert len(a["arrivals"]) == 144 * tcfg["milan"]["steps_per_slot"]


def test_forecast_margins_are_calibrated(setup):
    _, _, mt, fc = setup
    rep = fc.report(mt.train_days)
    assert abs(rep["underpred_model_safe_%"] - 10) < 1
    assert abs(rep["underpred_persistence_safe_%"] - 10) < 1
    assert rep["mae_model"] < rep["mae_persistence"]


def test_slow_loop_hysteresis(setup):
    _, tcfg, _, fc = setup
    from src.two_timescale import SlowController
    slow = SlowController("oracle", fc, tcfg)
    slow.reset()
    slow.estimate = lambda sq, t: 10.0          # tiny need: wants the smallest mode
    assert slow.decide(0, 0) == 2               # first vote: stays up
    assert slow.decide(0, 0) == 0               # second vote: goes down
    slow.estimate = lambda sq, t: 1000.0        # huge need: up at once
    assert slow.decide(0, 0) == 2


def test_run_day_with_capacity_modes(setup):
    cfg, tcfg, mt, fc = setup
    from src.baselines import greedy_policy
    from src.env.simulator import SlicingSimulator
    from src.shield import shielded
    from src.two_timescale import SlowController, run_day
    fast = shielded(partial(greedy_policy, urllc_margin=1.5), 1.5)
    sim = SlicingSimulator(cfg)
    static = run_day(fast, SlowController("static", fc, tcfg), sim, mt, cfg, mt.squares[2], mt.test_days[1])
    pred = run_day(fast, SlowController("predictive", fc, tcfg), sim, mt, cfg, mt.squares[2], mt.test_days[1])
    assert static["energy"] == 1.0 and static["switches_per_day"] == 0
    assert 0.55 <= pred["energy"] < 1.0
