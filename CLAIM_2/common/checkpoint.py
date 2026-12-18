"""Trusted local checkpoints only. ALE live state is not serialized."""
import os
import random
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch


@contextmanager
def atomic_writer(path, mode):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode=mode, dir=path.parent, prefix=f".{path.name}.",
                            suffix=".tmp", delete=False) as file:
        tmp = Path(file.name)
        try:
            yield file
            file.flush()
            os.fsync(file.fileno())
            file.close()
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def atomic_save(payload, path):
    with atomic_writer(path, "wb") as file:
        torch.save(payload, file)


def load(path):
    state = torch.load(path, map_location="cpu", weights_only=False)
    if state.get("version") != 1:
        raise ValueError("Unsupported checkpoint schema")
    return state


def rng_state(device, generators):
    result = {"python": random.getstate(), "numpy": np.random.get_state(),
              "torch": torch.get_rng_state(),
              "generators": {k: v.bit_generator.state for k, v in generators.items()}}
    if device.type == "cuda":
        result["cuda"] = torch.cuda.get_rng_state(device)
    if device.type == "mps":
        result["mps"] = torch.mps.get_rng_state()
    return result


def restore_rng(state, device, generators):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    for key, generator in generators.items():
        generator.bit_generator.state = state["generators"][key]
    if device.type == "cuda" and "cuda" in state:
        torch.cuda.set_rng_state(state["cuda"], device)
    if device.type == "mps" and "mps" in state:
        torch.mps.set_rng_state(state["mps"])
