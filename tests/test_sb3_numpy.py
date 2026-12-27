"""The NumPy re-implementation of the trained policies must reproduce the E2 results
obtained with Stable-Baselines3 (same SLA outcome on every test episode)."""
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("algo", ["ppo", "dqn"])
def test_numpy_policies_reproduce_sb3_results(algo):
    ref_csv, model = ROOT / "results" / "e2.csv", ROOT / "results" / "rl" / algo / "seed0" / "model.zip"
    if not ref_csv.exists() or not model.exists():
        pytest.skip("trained models / E2 results not available")
    from src.env.simulator import load_config
    from src.evaluate import TEST_SEED_OFFSET, rl_policy, run_episode
    from src.env.simulator import SlicingSimulator
    from src.sb3_numpy import load
    import src.evaluate as ev

    cfg = load_config()
    ref = pd.read_csv(ref_csv)
    ref = ref[(ref.method == algo) & (ref.seed == 0)].set_index("episode")
    # force the NumPy backend even if stable_baselines3 is installed
    original = ev.rl_policy

    def numpy_policy(path, a, c):
        import builtins
        real_import = builtins.__import__

        def no_sb3(name, *args, **kw):
            if name.startswith("stable_baselines3"):
                raise ImportError
            return real_import(name, *args, **kw)
        builtins.__import__ = no_sb3
        try:
            return original(path, a, c)
        finally:
            builtins.__import__ = real_import

    pol = numpy_policy(model, algo, cfg)
    assert isinstance(load(model, algo).predict(SlicingSimulator(cfg).reset(seed=0))[0], object)
    sim = SlicingSimulator(cfg)
    for ep in range(5):
        res = run_episode(pol, sim, TEST_SEED_OFFSET + ep, 1.0)
        for c in ("sla_embb", "sla_urllc", "sla_mmtc", "sla_all"):
            assert res[c] == pytest.approx(ref.loc[ep, c], abs=1e-9)
