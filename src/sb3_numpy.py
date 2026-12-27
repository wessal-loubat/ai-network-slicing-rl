"""Run trained Stable-Baselines3 policies with NumPy only (no PyTorch needed).

SB3 saves the policy weights as a PyTorch state_dict inside model.zip
(policy.pth = a zip archive holding a pickle plus raw tensor storages).
This module reads that archive with a restricted unpickler and re-implements
the forward pass of the two MLP policies used in this project:

- PPO  (ActorCriticPolicy, net_arch [64, 64], Tanh): deterministic action =
  action_net(policy_net(obs)), clipped to the Box action space [-1, 1].
- DQN  (DQNPolicy, net_arch [64, 64], ReLU): greedy action = argmax Q(obs).

Used automatically by src.evaluate when stable_baselines3 is not installed.
Correctness is checked by reproducing the per-episode E2 results obtained
with Stable-Baselines3 (tests/test_sb3_numpy.py).
"""
from __future__ import annotations

import io
import pickle
import zipfile
from collections import OrderedDict
from pathlib import Path

import numpy as np

_DTYPES = {
    "FloatStorage": np.float32, "DoubleStorage": np.float64, "HalfStorage": np.float16,
    "LongStorage": np.int64, "IntStorage": np.int32, "ShortStorage": np.int16,
    "CharStorage": np.int8, "ByteStorage": np.uint8, "BoolStorage": np.bool_,
}


class _StorageType:
    def __init__(self, name):
        self.dtype = _DTYPES[name]


def _rebuild_tensor(storage, offset, size, stride, *args):
    if len(size) == 0:
        return storage[offset].copy()
    itemsize = storage.itemsize
    return np.lib.stride_tricks.as_strided(
        storage[offset:], shape=tuple(size), strides=tuple(s * itemsize for s in stride)).copy()


def load_state_dict(pth_bytes: bytes) -> dict:
    """Read a PyTorch state_dict (zip format) into {name: np.ndarray}."""
    zf = zipfile.ZipFile(io.BytesIO(pth_bytes))
    root = zf.namelist()[0].split("/")[0]

    class Unpickler(pickle.Unpickler):
        def find_class(self, module, name):
            if module == "collections" and name == "OrderedDict":
                return OrderedDict
            if module == "torch._utils" and name in ("_rebuild_tensor_v2", "_rebuild_tensor"):
                return _rebuild_tensor
            if module == "torch" and name in _DTYPES:
                return _StorageType(name)
            raise pickle.UnpicklingError(f"unexpected global {module}.{name}")

        def persistent_load(self, pid):
            _, storage_type, key, _location, _numel = pid
            raw = zf.read(f"{root}/data/{key}")
            return np.frombuffer(raw, dtype=storage_type.dtype)

    return dict(Unpickler(io.BytesIO(zf.read(f"{root}/data.pkl"))).load())


def _linear(x, sd, prefix):
    return x @ sd[f"{prefix}.weight"].T + sd[f"{prefix}.bias"]


class NumpyPPO:
    def __init__(self, sd: dict):
        self.sd = {k: v.astype(np.float32) for k, v in sd.items()}

    def predict(self, obs, deterministic=True):
        x = np.asarray(obs, dtype=np.float32)
        h = np.tanh(_linear(x, self.sd, "mlp_extractor.policy_net.0"))
        h = np.tanh(_linear(h, self.sd, "mlp_extractor.policy_net.2"))
        mean = _linear(h, self.sd, "action_net")
        return np.clip(mean, -1.0, 1.0), None


class NumpyDQN:
    def __init__(self, sd: dict):
        self.sd = {k: v.astype(np.float32) for k, v in sd.items()}

    def predict(self, obs, deterministic=True):
        x = np.asarray(obs, dtype=np.float32)
        h = np.maximum(_linear(x, self.sd, "q_net.q_net.0"), 0.0)
        h = np.maximum(_linear(h, self.sd, "q_net.q_net.2"), 0.0)
        q = _linear(h, self.sd, "q_net.q_net.4")
        return int(np.argmax(q)), None


def load(model_zip: str | Path, algo: str):
    """Load results/rl/<algo>/seed<k>/model.zip as a NumPy policy with .predict()."""
    with zipfile.ZipFile(model_zip) as z:
        sd = load_state_dict(z.read("policy.pth"))
    return NumpyPPO(sd) if algo == "ppo" else NumpyDQN(sd)
