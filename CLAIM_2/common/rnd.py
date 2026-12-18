"""Fresh-transition RND; replay scoring has no side effects."""
import numpy as np
import torch
from torch import nn

from common.normalization import IntrinsicScale, Moments


def embedding(predictor):
    layers = [
        nn.Conv2d(1, 32, 8, 4), nn.LeakyReLU(.2),
        nn.Conv2d(32, 64, 4, 2), nn.LeakyReLU(.2),
        nn.Conv2d(64, 64, 3), nn.LeakyReLU(.2), nn.Flatten(),
        nn.Linear(3136, 512),
    ]
    if predictor:
        layers += [nn.ReLU(), nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, 512)]
    network = nn.Sequential(*layers)
    for layer in network:
        if isinstance(layer, (nn.Conv2d, nn.Linear)):
            nn.init.orthogonal_(layer.weight, gain=2 ** .5)
            nn.init.zeros_(layer.bias)
    return network


class RND:
    def __init__(self, cfg, device, model_seed, sample_seed):
        self.cfg, self.device = cfg, device
        # Isolated CPU initialization keeps base RL randomness unchanged.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(model_seed)
            self.target = embedding(False).requires_grad_(False).eval().to(device)
            self.predictor = embedding(True).to(device)
        self.optimizer = torch.optim.Adam(self.predictor.parameters(), lr=cfg.rnd_lr)
        self.obs = Moments((84, 84))
        self.reward = IntrinsicScale(cfg.num_envs, cfg.gamma_i, cfg.rnd_reward_floor)
        self.rng = np.random.default_rng(sample_seed)
        self.frozen = False
        self.mean = self.std = None
        self.pending = []
        self.updates = self.samples = 0
        self.last_loss = None

    def warmup(self, frames):
        if self.frozen:
            raise RuntimeError("Observation normalizer is frozen")
        self.obs.update(frames)

    def freeze(self):
        if self.obs.count == 0:
            raise ValueError("RND requires a nonempty observation warm-up")
        self.mean = torch.tensor(self.obs.mean, dtype=torch.float32, device=self.device)
        self.std = torch.tensor(np.sqrt(self.obs.variance).clip(self.cfg.rnd_obs_floor),
                                dtype=torch.float32, device=self.device)
        self.frozen = True

    def inputs(self, frames):
        if not self.frozen:
            raise RuntimeError("Freeze the RND observation normalizer before scoring")
        if frames.ndim != 3 or frames.shape[1:] != (84, 84):
            raise ValueError(f"RND expects one frame per observation, got {frames.shape}")
        x = torch.as_tensor(frames, device=self.device, dtype=torch.float32)
        return ((x - self.mean) / self.std).clamp(-5, 5).unsqueeze(1)

    def error(self, frames):
        x = self.inputs(frames)
        with torch.no_grad():
            target = self.target(x)
        return (self.predictor(x) - target).square().mean(dim=-1)

    @torch.no_grad()
    def replay_bonus(self, observations):
        return self.error(observations[:, -1]) / self.reward.scale

    def collect(self, frames, streams):
        """Score using one predictor snapshot; update traces and normalize before fitting.

        Batches are split exactly at fresh-transition schedule boundaries, even
        when the vector width does not divide the update interval.
        """
        raw_parts, normalized_parts = [], []
        start = 0
        while start < len(frames):
            n = min(len(frames) - start, self.cfg.rnd_interval - len(self.pending))
            fresh = frames[start:start + n]
            with torch.no_grad():
                raw = self.error(fresh).cpu().numpy()
            scales = self.reward.observe(raw, streams[start:start + n])
            normalized = (raw / scales).astype(np.float32)
            if not np.isfinite(normalized).all():
                raise FloatingPointError("Non-finite normalized intrinsic reward")
            raw_parts.append(raw)
            normalized_parts.append(normalized)
            self.pending.extend(np.array(fresh, copy=True))
            if len(self.pending) == self.cfg.rnd_interval:
                count = min(self.cfg.rnd_batch_size,
                            max(1, int(self.cfg.rnd_sample_fraction * len(self.pending))))
                indices = self.rng.choice(len(self.pending), count, replace=False)
                self.train_predictor(np.stack([self.pending[i] for i in indices]))
                self.pending.clear()
            start += n
        return np.concatenate(raw_parts), np.concatenate(normalized_parts)

    def train_predictor(self, frames):
        self.optimizer.zero_grad(set_to_none=True)
        loss = self.error(frames).mean()
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite RND predictor loss")
        loss.backward()
        nn.utils.clip_grad_norm_(self.predictor.parameters(), float("inf"), error_if_nonfinite=True)
        self.optimizer.step()
        self.updates += 1
        self.samples += len(frames)
        self.last_loss = loss.item()
        return self.last_loss

    def state_dict(self):
        return {
            "target": self.target.state_dict(), "predictor": self.predictor.state_dict(),
            "optimizer": self.optimizer.state_dict(), "obs": self.obs.state_dict(),
            "frozen": self.frozen, "reward": self.reward.moments.state_dict(),
            "traces": self.reward.traces.copy(), "pending": np.asarray(self.pending, np.uint8),
            "rng": self.rng.bit_generator.state, "updates": self.updates,
            "samples": self.samples, "last_loss": self.last_loss,
        }

    def load_state_dict(self, state, *, new_segment=False):
        self.target.load_state_dict(state["target"])
        self.target.requires_grad_(False).eval()
        self.predictor.load_state_dict(state["predictor"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.obs.load_state_dict(state["obs"])
        self.frozen = False
        if state["frozen"]:
            self.freeze()
        self.reward.moments.load_state_dict(state["reward"])
        self.reward.traces[:] = 0 if new_segment else state["traces"]
        self.pending = list(state["pending"])
        self.rng.bit_generator.state = state["rng"]
        self.updates, self.samples, self.last_loss = (
            state["updates"], state["samples"], state["last_loss"])
