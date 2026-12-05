"""MiniGrid environments for the PPO+RND study (gymnasium + minigrid).

Built from small wrappers around a MiniGrid env, so that the output matches
atari_env.make_vector_env and the training loop, Agent and rnd.py stay unchanged.
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
from functools import partial

import cv2
import gymnasium as gym
import minigrid  # registers the MiniGrid-* env ids with gymnasium
import numpy as np

cv2.setNumThreads(1)  # one env per process; avoid oversubscribing CPU cores (as in atari_env.py)

class FixedLayout(gym.Wrapper):
    """Every reset builds the same layout, independent of the training seed.

    MiniGrid generates a new layout from its random generator at every reset (DoorKey: wall,
    door, key and agent position). Re-seeding it with the same `layout_seed` at every reset
    gives an identical layout in every episode and every parallel env.
    """

    def __init__(self, env: gym.Env, layout_seed: int = 0):
        super().__init__(env)
        self.layout_seed = layout_seed

    def reset(self, *, seed=None, options=None):
        # The training seed is ignored on purpose: it only drives sticky actions (step 4).
        return self.env.reset(seed=self.layout_seed, options=options)

class PixelObs(gym.Wrapper):
    """Observation: the last `stack_num` frames of the full map, grayscale, img_size x img_size, uint8.

    Each frame: MiniGrid's RGB render of the whole grid (no view-cone highlight) -> grayscale
    -> resize with INTER_AREA -> optional passive observation noise. After a reset the stack is
    padded with black frames, as in the `paper` preset of atari_env.py. The newest frame is the
    last one, as for Atari.
    """

    def __init__(
        self,
        env: gym.Env,
        tile_size: int = 21,
        img_size: int = 84,
        stack_num: int = 4,
        noise_type: str = "none",
        noise_prob: float = 0.05,
        patch_size: int = 16,
        noise_seed: int = 0,
    ):
        super().__init__(env)
        if noise_type not in ("none", "white", "static", "patch"):
            raise ValueError(f"noise_type must be 'none', 'white', 'static', or 'patch', got {noise_type!r}")
        if not 0.0 <= noise_prob <= 1.0:
            raise ValueError(f"noise_prob must be in [0, 1], got {noise_prob}")
        if not 1 <= patch_size <= img_size:
            raise ValueError(f"patch_size must be in [1, {img_size}], got {patch_size}")
        self.tile_size = tile_size
        self.img_size = img_size
        self.noise_type = noise_type
        self.noise_prob = noise_prob
        self.patch_size = patch_size
        self._noise_rng = np.random.default_rng(noise_seed)
        self.observation_space = gym.spaces.Box(0, 255, (stack_num, img_size, img_size), np.uint8)
        self._zeros = np.zeros((img_size, img_size), np.uint8)
        self._stack = deque([self._zeros] * stack_num, maxlen=stack_num)

    def reset(self, *, seed=None, options=None):
        _, info = self.env.reset(seed=seed, options=options)  # MiniGrid's own observation is not used
        self._stack.extend([self._zeros] * (self._stack.maxlen - 1) + [self._frame()])
        return self._obs(), info

    def step(self, action):
        _, reward, terminated, truncated, info = self.env.step(action)
        self._stack.append(self._frame())
        return self._obs(), reward, terminated, truncated, info

    def _corrupt(self, frame: np.ndarray) -> np.ndarray:
        if self.noise_type == "none":
            return frame
        out = frame.copy()
        if self.noise_type == "patch":
            p = self.patch_size
            out[:p, :p] = self._noise_rng.integers(0, 256, size=(p, p), dtype=np.uint8)
            return out
        mask = self._noise_rng.random(out.shape) < self.noise_prob
        if self.noise_type == "white":
            out[mask] = 255
        elif self.noise_type == "static":
            out[mask] = self._noise_rng.integers(0, 256, size=int(mask.sum()), dtype=np.uint8)
        return out

    def _frame(self) -> np.ndarray:
        rgb = self.env.unwrapped.get_frame(highlight=False, tile_size=self.tile_size)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        resized = cv2.resize(gray, (self.img_size, self.img_size), interpolation=cv2.INTER_AREA)
        return self._corrupt(resized)

    def _obs(self) -> np.ndarray:
        return np.stack(self._stack, axis=0)

class GoalReward(gym.Wrapper):
    """Reward 1.0 at the goal, with optional one-time intermediate (+0.5) and hazard (-1.0) rewards.

    Replaces MiniGrid's step-discounted reward 1 - 0.9 * step_count / max_steps, which would
    depend on the episode limit. MiniGrid's reward is kept in info["minigrid_reward"].
    """

    def __init__(self, env: gym.Env, intermediate_rewards: bool = False):
        super().__init__(env)
        self.intermediate_rewards = intermediate_rewards
        self._got_key = False
        self._opened_door = False

    def reset(self, *, seed=None, options=None):
        self._got_key = False
        self._opened_door = False
        return self.env.reset(seed=seed, options=options)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        base = self.env.unwrapped
        cell = base.grid.get(*base.agent_pos)
        at_goal = bool(terminated and cell is not None and cell.type == "goal")
        info["minigrid_reward"] = float(reward)
        info["at_goal"] = at_goal

        if not self.intermediate_rewards:
            return obs, 1.0 if at_goal else 0.0, terminated, truncated, info

        shaped = 0.0
        if at_goal:
            shaped += 1.0
        elif terminated:
            shaped -= 1.0

        if not self._got_key and base.carrying is not None and base.carrying.type == "key":
            self._got_key = True
            shaped += 0.5

        if not self._opened_door and any(
            getattr(obj, "type", None) == "door" and getattr(obj, "is_open", False)
            for obj in base.grid.grid
        ):
            self._opened_door = True
            shaped += 0.5

        return obs, shaped, terminated, truncated, info

class StickyAction(gym.Wrapper):
    """With probability `prob`, execute the previously executed action instead of the chosen one.

    No repeat on the first step of an episode. The random generator is private and re-seeded by
    reset(seed=...), so the training seed drives only this randomness (the layout is fixed by
    FixedLayout). info["sticky_repeat"] tells whether the step repeated the previous action.
    Unlike ALE, which applies sticky actions per emulator frame, this acts per agent step.
    """

    def __init__(self, env: gym.Env, prob: float = 0.25, seed: int = 0):
        super().__init__(env)
        if not 0.0 <= prob <= 1.0:
            raise ValueError(f"sticky probability must be in [0, 1], got {prob}")
        self.prob = prob
        self._rng = np.random.default_rng(seed)
        self._last_action = None

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self._last_action = None
        return self.env.reset(seed=seed, options=options)

    def step(self, action):
        repeat = self._last_action is not None and self._rng.random() < self.prob
        if repeat:
            action = self._last_action
        self._last_action = action
        obs, reward, terminated, truncated, info = self.env.step(action)
        info["sticky_repeat"] = repeat
        return obs, reward, terminated, truncated, info

class EpisodeStats(gym.Wrapper):
    """At the end of an episode, info["episode"] holds its return "r", length "l",
    "success" (0/1), and "unique_tiles" visited.

    Same core keys as atari_env.AtariEnv, so ppo_rnd.finished_games reads them unchanged.
    In MiniGrid every episode end is a full game end (no lives).
    """

    def reset(self, *, seed=None, options=None):
        self._return = 0.0
        self._length = 0
        self._success = False
        obs, info = self.env.reset(seed=seed, options=options)
        self._visited = {tuple(int(v) for v in self.env.unwrapped.agent_pos)}
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._return += reward
        self._length += 1
        self._visited.add(tuple(int(v) for v in self.env.unwrapped.agent_pos))
        if info.get("at_goal"):
            self._success = True
        if terminated or truncated:
            info["episode"] = {
                "r": self._return,
                "l": self._length,
                "success": float(self._success),
                "unique_tiles": len(self._visited),
            }
        return obs, reward, terminated, truncated, info

@dataclass(frozen=True)
class MiniGridConfig:
    """MiniGrid settings. Stage 2 adds the RoomChain settings."""

    sticky_prob: float = 0.25
    """probability of repeating the previously executed action (--mg-sticky-prob)"""
    layout_seed: int = 0
    """seed of MiniGrid's layout generator, the same in every episode and env"""
    noise_type: str = "none"
    """passive observation noise: none, white, static, or patch (--mg-noise-type)"""
    noise_prob: float = 0.05
    """pixel corruption probability for white/static noise (--mg-noise-prob)"""
    patch_size: int = 16
    """square patch size in pixels for patch noise (--mg-patch-size)"""
    intermediate_rewards: bool = False
    """if True, +0.5 key (once), +0.5 door (once), +1.0 goal, -1.0 hazard (--mg-intermediate-rewards)"""


def describe(config: MiniGridConfig) -> str:
    return ", ".join(f"{k}={v}" for k, v in asdict(config).items())

def make_env(env_id: str, config: MiniGridConfig, seed: int = 0) -> gym.Env:
    """One MiniGrid env; wrappers from the inside out. `seed` drives sticky actions and noise."""
    env = gym.make(env_id)
    env = FixedLayout(env, config.layout_seed)
    env = GoalReward(env, intermediate_rewards=config.intermediate_rewards)
    env = StickyAction(env, config.sticky_prob, seed)
    env = PixelObs(
        env,
        noise_type=config.noise_type,
        noise_prob=config.noise_prob,
        patch_size=config.patch_size,
        noise_seed=seed,
    )
    env = EpisodeStats(env)
    return env


def make_vector_env(
    env_id: str, num_envs: int, seed: int, config: MiniGridConfig, vector_mode: str = "async"
) -> gym.vector.VectorEnv:
    """Same interface and behaviour as atari_env.make_vector_env: same-step autoreset,
    sub-env i is seeded with seed + i, "async" = one process per env (spawn), "sync" = in-process.
    """
    fns = [partial(make_env, env_id, config, seed + i) for i in range(num_envs)]
    mode = gym.vector.AutoresetMode.SAME_STEP
    if vector_mode == "sync":
        return gym.vector.SyncVectorEnv(fns, autoreset_mode=mode)
    if vector_mode == "async":
        return gym.vector.AsyncVectorEnv(fns, autoreset_mode=mode, context="spawn", shared_memory=True)
    raise ValueError(f"vector_mode must be 'async' or 'sync', got {vector_mode!r}")

def is_minigrid_env(env_id: str) -> bool:
    """True for the env ids this module handles: MiniGrid-* and RoomChain-v0."""
    return env_id.startswith("MiniGrid-") or env_id == "RoomChain-v0"

