from dataclasses import dataclass, fields
from math import isfinite
from pathlib import Path

import yaml

from common.atari_env import ENV_ID

ROOT = Path(__file__).resolve().parents[1]
ALGORITHMS = ("ppo", "dqn", "discrete_sac")


@dataclass(frozen=True)
class Config:
    algo: str = "ppo"
    rnd: bool = False
    device: str = "auto"
    seed: int = 42
    env_id: str = ENV_ID
    total_timesteps: int = 1_000_000
    num_envs: int = 4
    episode_cap: int = 18_000
    warmup: int = 4096
    gamma_e: float = .999
    gamma_i: float = .99
    w_e: float = 2.
    w_i: float = 1.
    rnd_lr: float = .0001
    rnd_interval: int = 512
    rnd_batch_size: int = 128
    rnd_sample_fraction: float = .25
    rnd_obs_floor: float = 1.
    rnd_reward_floor: float = .01
    learning_rate: float = .0001
    batch_size: int = 128
    rollout_steps: int = 128
    ppo_epochs: int = 4
    gae_lambda: float = .95
    clip: float = .1
    value_coef: float = .5
    entropy_coef: float = .001
    max_grad_norm: float = .5
    normalize_advantage: bool = True
    anneal_lr: bool = True
    replay_capacity: int = 50_000
    learning_starts: int = 20_000
    train_frequency: int = 4
    target_frequency: int = 8000
    epsilon_start: float = 1.
    epsilon_end: float = .01
    epsilon_fraction: float = .1
    critic_lr: float = .0003
    alpha: float = .4
    autotune: bool = True
    target_entropy_scale: float = .89
    tau: float = 1.
    eval_interval: int = 100_000
    eval_episodes: int = 5
    eval_seed: int = 8_132_700
    checkpoint_interval: int = 250_000
    checkpoint_replay: bool = False
    log_interval: int = 4096
    output_dir: str = "results"
    cpu_threads: int = 2
    deterministic: bool = False
    smoke: bool = False

    @property
    def intrinsic_weight(self):
        return self.w_i if self.rnd else 0.

    def validate(self):
        if self.algo not in ALGORITHMS or self.env_id != ENV_ID:
            raise ValueError(f"Choose one of {ALGORITHMS} with {ENV_ID}")
        if self.device not in ("auto", "cpu", "mps", "cuda"):
            raise ValueError("Invalid device")
        for field in fields(self):
            name, value = field.name, getattr(self, field.name)
            default = field.default
            valid = (type(value) in (float, int) and isfinite(value)
                     if isinstance(default, float) else type(value) is type(default))
            if not valid:
                raise ValueError(f"Invalid value for {name}: {value!r}")
        positive = ("num_envs", "episode_cap", "rnd_interval", "rnd_batch_size",
                    "rnd_lr", "rnd_obs_floor", "rnd_reward_floor", "learning_rate",
                    "batch_size", "rollout_steps", "ppo_epochs", "max_grad_norm",
                    "replay_capacity", "train_frequency", "target_frequency", "critic_lr",
                    "alpha", "eval_episodes", "log_interval", "cpu_threads", "w_e")
        if any(getattr(self, name) <= 0 for name in positive):
            raise ValueError("Batch sizes, schedules, learning rates, floors and w_e must be positive")
        if not 0 <= self.seed < 2**32 or not 0 <= self.eval_seed < 2**32 - self.eval_episodes:
            raise ValueError("Seeds out of range")
        if self.eval_seed <= self.seed < self.eval_seed + self.eval_episodes:
            raise ValueError("Training seed must be disjoint from evaluation seeds")
        if not 0 < self.warmup < self.total_timesteps:
            raise ValueError("Require 0 < warmup < total_timesteps")
        for name in ("gamma_e", "gamma_i"):
            if not 0 <= getattr(self, name) < 1:
                raise ValueError(f"{name} must be in [0, 1)")
        for name in ("rnd_sample_fraction", "epsilon_fraction", "tau"):
            if not 0 < getattr(self, name) <= 1:
                raise ValueError(f"{name} must be in (0, 1]")
        if not (0 <= self.gae_lambda <= 1 and 0 < self.clip < 1 and
                0 <= self.epsilon_end <= self.epsilon_start <= 1 and
                0 <= self.target_entropy_scale <= 1 and self.w_i >= 0 and
                self.entropy_coef >= 0 and self.value_coef > 0):
            raise ValueError("Invalid reward weight, clipping, entropy, or exploration setting")
        if min(self.learning_starts, self.eval_interval, self.checkpoint_interval) < 0:
            raise ValueError("Start and optional intervals must be nonnegative")
        if self.algo != "ppo":
            eligible = max(self.batch_size, self.learning_starts)
            first_update = (eligible + self.train_frequency - 1) // self.train_frequency * self.train_frequency
            if (self.replay_capacity < self.batch_size or
                    first_update > self.total_timesteps - self.warmup):
                raise ValueError("Off-policy budget must reach a post-prefill optimizer step "
                                 "and replay capacity must fit a batch")
        return self


def load_config(algo, path=None, overrides=None):
    if algo not in ALGORITHMS:
        raise ValueError(f"Unknown algorithm: {algo}")
    base = yaml.safe_load((ROOT / "configs" / f"{algo}.yaml").read_text()) or {}
    custom = yaml.safe_load(Path(path).read_text()) if path else {}
    if not isinstance(custom, dict) or custom.get("algo", algo) != algo:
        raise ValueError("Configuration must be a mapping for the chosen algorithm")
    overrides = {k: v for k, v in (overrides or {}).items() if v is not None}
    smoke = overrides.get("smoke", custom.get("smoke", False))
    preset = {}
    if smoke:
        preset = dict(total_timesteps=1024, num_envs=2, warmup=128, rnd_interval=128,
                      rnd_batch_size=16, batch_size=16, rollout_steps=32,
                      ppo_epochs=1, replay_capacity=1024, learning_starts=64,
                      train_frequency=32, target_frequency=128, eval_interval=0,
                      eval_episodes=1, episode_cap=256, checkpoint_interval=0,
                      log_interval=128, checkpoint_replay=algo != "ppo")
    return Config(**(base | preset | custom | overrides | {"algo": algo})).validate()
