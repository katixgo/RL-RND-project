"""Explicit synchronous streams with no hidden vector autoreset calls."""
from dataclasses import dataclass
from collections.abc import Callable
from contextlib import ExitStack

import numpy as np

from common.atari_env import OBS_SHAPE


@dataclass
class Transition:
    obs: np.ndarray
    action: int
    final_obs: np.ndarray
    next_obs: np.ndarray
    raw_reward: float
    reward: float
    terminated: bool
    truncated: bool
    mask_e: float
    mask_i: float
    stream: int
    frames: int
    room: int | None
    reset_room: int | None


class Collector:
    def __init__(self, factory: Callable, seeds, episode_cap, room_reader):
        self.envs = []
        self.obs, self.frame_numbers, self.initial_rooms = [], [], []
        self.episode_cap = episode_cap
        self.room_reader = room_reader
        self.cursor = 0
        self._valid = False
        self._resources = ExitStack()
        try:
            action_mapping = None
            for seed in seeds:
                env = factory()
                self._resources.callback(env.close)
                self.envs.append(env)
                meanings = getattr(env.unwrapped, "get_action_meanings", None)
                signature = (int(env.action_space.n), int(env.action_space.start),
                             tuple(meanings()) if meanings else None)
                if signature[1] != 0 or (action_mapping is not None and signature != action_mapping):
                    raise ValueError("Collector streams must use the same zero-based action mapping")
                action_mapping = signature
                env.action_space.seed(seed)
                obs, info = env.reset(seed=seed)
                self.obs.append(self._observation(obs))
                self.frame_numbers.append(int(info["episode_frame_number"]))
                self.initial_rooms.append(room_reader(env))
            if action_mapping is None:
                raise ValueError("Collector requires at least one stream")
            self.actions = action_mapping[0]
            self._valid = True
        except BaseException:
            self.close()
            raise

    def active(self, count):
        return [(self.cursor + offset) % len(self.envs) for offset in range(count)]

    @staticmethod
    def _observation(obs):
        if not isinstance(obs, np.ndarray) or obs.shape != OBS_SHAPE or obs.dtype != np.uint8:
            raise ValueError(f"Collector expected a uint8 observation with shape {OBS_SHAPE}")
        return obs.copy()

    def step(self, actions):
        if not self._valid:
            raise RuntimeError("Collector is closed or a previous partial batch failed")
        if not 0 < len(actions) <= len(self.envs):
            raise ValueError("Invalid collection batch size")
        if any(not isinstance(a, (int, np.integer)) or isinstance(a, (bool, np.bool_))
               or not 0 <= a < self.actions for a in actions):
            raise ValueError("Invalid collector action: expected integers in the action space")
        try:
            return self._step(actions)
        except BaseException:
            # Some emulators may have advanced before the exception. Their
            # histories cannot safely be combined with a retried batch.
            self._valid = False
            raise

    def _step(self, actions):
        # Round-robin partial batches; frequency < vector width must not starve streams.
        transitions = []
        for stream, action in zip(self.active(len(actions)), actions, strict=True):
            env = self.envs[stream]
            final, raw, terminated, truncated, info = env.step(int(action))
            final = self._observation(final)
            if not np.isfinite(raw):
                raise FloatingPointError("Non-finite raw Atari reward")
            frame = int(info["episode_frame_number"])
            frames = frame - self.frame_numbers[stream]
            if not 1 <= frames <= 4:
                raise RuntimeError(f"Unexpected emulator-frame delta: {frames}")
            if truncated and frame != self.episode_cap:
                raise RuntimeError(f"Unexpected truncation at frame {frame}; "
                                   f"configured ALE cap is {self.episode_cap}")
            room = self.room_reader(env)
            boundary = terminated or truncated
            reset_room = None
            if boundary:
                successor, reset_info = env.reset()
                successor = self._observation(successor)
                self.frame_numbers[stream] = int(reset_info["episode_frame_number"])
                reset_room = self.room_reader(env)
            else:
                successor = final
                self.frame_numbers[stream] = frame
            transitions.append(Transition(
                self.obs[stream], int(action), final, successor, float(raw),
                float(np.clip(raw, -1, 1)), bool(terminated), bool(truncated),
                float(not boundary), 1.0, stream, frames, room, reset_room,
            ))
            self.obs[stream] = successor
        self.cursor = (self.cursor + len(actions)) % len(self.envs)
        return transitions

    def close(self):
        self._valid = False
        self._resources.close()
