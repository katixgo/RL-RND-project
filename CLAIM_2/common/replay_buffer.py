from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class Batch:
    obs: torch.Tensor
    next_obs: torch.Tensor
    action: torch.Tensor
    reward: torch.Tensor
    terminated: torch.Tensor
    truncated: torch.Tensor
    mask_e: torch.Tensor
    mask_i: torch.Tensor
    step: torch.Tensor


class ReplayBuffer:
    def __init__(self, capacity, obs_shape):
        self.capacity = capacity
        self.size = self.cursor = 0
        self.arrays = {
            "obs": np.empty((capacity, *obs_shape), np.uint8),
            "next_obs": np.empty((capacity, *obs_shape), np.uint8),
            "action": np.empty(capacity, np.int64),
            "reward": np.empty(capacity, np.float32),
            "terminated": np.empty(capacity, np.bool_),
            "truncated": np.empty(capacity, np.bool_),
            "mask_e": np.empty(capacity, np.float32),
            "mask_i": np.empty(capacity, np.float32),
            "step": np.empty(capacity, np.int64),
        }

    def __len__(self):
        return self.size

    @property
    def allocated_bytes(self):
        return sum(a.nbytes for a in self.arrays.values())

    def add(self, transition, step):
        for key, array in self.arrays.items():
            array[self.cursor] = step if key == "step" else getattr(transition, key)
        self.cursor = (self.cursor + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, size, rng, device):
        if self.size < size:
            raise ValueError("Not enough replay transitions")
        # Standard uniform sampling with replacement.
        index = rng.integers(self.size, size=size)
        return Batch(**{key: torch.as_tensor(a[index], device=device)
                        for key, a in self.arrays.items()})

    def state_dict(self):
        # Snapshot is consumed synchronously, before collection resumes. CPU
        # tensor storages let torch.save write each initialized span directly.
        return {"size": self.size, "cursor": self.cursor, "capacity": self.capacity,
                "arrays": {k: torch.from_numpy(v[:self.size]) for k, v in self.arrays.items()}}

    def load_state_dict(self, state):
        if self.capacity != state["capacity"]:
            raise ValueError("Replay capacity differs from checkpoint")
        size, cursor = state["size"], state["cursor"]
        if (type(size) is not int or type(cursor) is not int
                or not 0 <= size <= self.capacity or not 0 <= cursor < self.capacity
                or (size < self.capacity and size != cursor)):
            raise ValueError("Invalid replay size or cursor")
        restored = state["arrays"]
        if restored.keys() != self.arrays.keys():
            raise ValueError("Invalid replay checkpoint fields")
        checked = {}
        for key, array in self.arrays.items():
            source = restored[key]
            if isinstance(source, torch.Tensor) and source.device.type == "cpu":
                source = source.numpy()
            if (not isinstance(source, np.ndarray) or source.dtype != array.dtype
                    or source.shape != (size, *array.shape[1:])):
                raise ValueError(f"Invalid replay checkpoint field {key}: shape or dtype")
            checked[key] = source
        for key, array in self.arrays.items():
            np.copyto(array[:size], checked[key], casting="no")
        self.size, self.cursor = size, cursor
