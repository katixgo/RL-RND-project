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

import room_chain  # registers RoomChain-v0 with gymnasium
from room_chain import ROOMCHAIN_ID, RoomChainEnv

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
    """Observation: the last `stack_num` frames, grayscale, img_size x img_size, uint8.

    Each frame: the env's get_frame (no view-cone highlight) -> grayscale -> resize with
    INTER_AREA. For MiniGrid's own envs get_frame is the whole grid; for RoomChain-v0 it is the
    current room, already 84 x 84 (the resize then changes nothing). After a reset the stack is padded with black frames, as in the
    `paper` preset of atari_env.py. The newest frame is the last one, as for Atari.
    """

    def __init__(self, env: gym.Env, tile_size: int = 21, img_size: int = 84, stack_num: int = 4):
        super().__init__(env)
        self.tile_size = tile_size
        self.img_size = img_size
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

    def _frame(self) -> np.ndarray:
        rgb = self.env.unwrapped.get_frame(highlight=False, tile_size=self.tile_size)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        return cv2.resize(gray, (self.img_size, self.img_size), interpolation=cv2.INTER_AREA)

    def _obs(self) -> np.ndarray:
        return np.stack(self._stack, axis=0)

def agent_on_goal(env: gym.Env) -> bool:
    """True if the agent stands on a goal cell."""
    base = env.unwrapped
    cell = base.grid.get(*base.agent_pos)
    return cell is not None and cell.type == "goal"

class GoalReward(gym.Wrapper):
    """Reward 1 when the agent reaches the goal, 0 otherwise; plus RoomChain's door and key rewards
    if they are turned on (info["subgoal_reward"], see room_chain.py).

    Replaces MiniGrid's step-discounted reward 1 - 0.9 * step_count / max_steps, which would
    depend on the episode limit. MiniGrid's reward is kept in info["minigrid_reward"].
    """

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        at_goal = terminated and agent_on_goal(self.env)
        info["minigrid_reward"] = float(reward)
        return obs, (1.0 if at_goal else 0.0) + info.get("subgoal_reward", 0.0), terminated, truncated, info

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

def room_map(grid) -> np.ndarray:
    """Room number of every cell, shape (width, height): 1, 2, ... from left to right, 0 for walls.

    A room is an area connected without passing a wall or a door. A door cell belongs to the
    lower-numbered room next to it (the room before the door, seen from the left).
    """
    rooms = np.zeros((grid.width, grid.height), dtype=np.int64)

    def neighbours(x, y):
        for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
            if 0 <= nx < grid.width and 0 <= ny < grid.height:
                yield nx, ny

    def is_floor(x, y):  # anything the agent can stand on, except doors
        obj = grid.get(x, y)
        return obj is None or obj.type not in ("wall", "door")

    number = 0
    for x in range(grid.width):  # column by column, so rooms are numbered from left to right
        for y in range(grid.height):
            if rooms[x, y] or not is_floor(x, y):
                continue
            number += 1
            rooms[x, y] = number
            todo = [(x, y)]  # flood fill: give every connected floor cell the same number
            while todo:
                for nx, ny in neighbours(*todo.pop()):
                    if not rooms[nx, ny] and is_floor(nx, ny):
                        rooms[nx, ny] = number
                        todo.append((nx, ny))
    for x in range(grid.width):
        for y in range(grid.height):
            obj = grid.get(x, y)
            if obj is not None and obj.type == "door":
                rooms[x, y] = min(rooms[n] for n in neighbours(x, y) if rooms[n])
    return rooms


def room_numbers(env: gym.Env) -> np.ndarray:
    """Room number of every cell: RoomChain's own numbering (chain rooms first, then detours), or
    room_map for every other env."""
    base = env.unwrapped
    return base.room_numbers() if isinstance(base, RoomChainEnv) else room_map(base.grid)


class EpisodeStats(gym.Wrapper):
    """Episode statistics in `info`, read by ppo_rnd.finished_games and minigrid_logging.py.

    Every step (and reset): info["agent_pos"] = the agent's cell (x, y) after the step.
    At the end of an episode, info["episode"] holds
      "r"  return,  "l"  length in agent steps (same keys as atari_env.AtariEnv),
      "success"        1 if the episode terminated with the agent on a goal cell, else 0
                       (independent of the reward, so other rewards or penalties don't count),
      "cells"          number of distinct cells the agent stood on (start cell included),
      "furthest_room"  highest room number reached (see room_numbers); RoomChain: of the chain,
      "detour_steps"   only for RoomChain with detours: steps that ended in a detour room.
    In MiniGrid every episode end is a full game end (no lives).
    """

    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        self._rooms = room_numbers(self.env)
        base = self.env.unwrapped
        self._has_detours = isinstance(base, RoomChainEnv) and base.detours > 0
        self._chain_rooms = base.num_rooms if isinstance(base, RoomChainEnv) else int(self._rooms.max())
        self._detour_steps = 0
        self._return = 0.0
        self._length = 0
        pos = self._agent_pos()
        self._cells = {pos}
        self._furthest_room = int(self._rooms[pos])
        info["agent_pos"] = np.array(pos)
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._return += reward
        self._length += 1
        pos = self._agent_pos()
        self._cells.add(pos)
        room = int(self._rooms[pos])
        if room <= self._chain_rooms:
            self._furthest_room = max(self._furthest_room, room)
        else:
            self._detour_steps += 1
        info["agent_pos"] = np.array(pos)
        if terminated or truncated:
            info["episode"] = {
                "r": self._return,
                "l": self._length,
                "success": int(terminated and agent_on_goal(self.env)),
                "cells": len(self._cells),
                "furthest_room": self._furthest_room,
            }
            if self._has_detours:
                info["episode"]["detour_steps"] = self._detour_steps
        return obs, reward, terminated, truncated, info

    def _agent_pos(self) -> tuple[int, int]:
        x, y = self.env.unwrapped.agent_pos
        return int(x), int(y)

@dataclass(frozen=True)
class MiniGridConfig:
    """MiniGrid settings. The room fields are RoomChain-v0 only and None for every other env."""

    sticky_prob: float = 0.25
    """probability of repeating the previously executed action (--mg-sticky-prob)"""
    layout_seed: int = 0
    """seed of MiniGrid's layout generator, the same in every episode and env"""
    num_rooms: int | None = None
    """RoomChain: number of rooms N (--mg-num-rooms)"""
    steps_per_room: int | None = None
    """RoomChain: episode limit = steps_per_room * N agent steps (--mg-steps-per-room)"""
    room_tiles: int | None = None
    """RoomChain: floor tiles per room (--mg-room-tiles)"""
    room_max_shared: int | None = None
    """RoomChain: most tile cells any two rooms share (--mg-room-max-shared)"""
    reward_every: int | None = None
    """RoomChain: every how many doors one pays a reward, 0 = none (--mg-reward-every)"""
    keys: bool | None = None
    """RoomChain: locked doors, one key per door (--mg-keys)"""
    key_rewards: bool | None = None
    """RoomChain: reward for finding a key (--mg-key-rewards)"""
    subgoal_reward: float | None = None
    """RoomChain: size of each door / key reward (--mg-subgoal-reward)"""
    detours: int | None = None
    """RoomChain: number of dead ends (--mg-detours)"""
    detour_depth: int | None = None
    """RoomChain: rooms per dead end (--mg-detour-depth)"""

ROOM_FIELDS = tuple(room_chain.DEFAULTS)

def make_config(env_id: str, **overrides) -> MiniGridConfig:
    """MiniGridConfig with every override that is not None applied (as atari_env.make_config).

    For RoomChain-v0 the room fields start from room_chain.DEFAULTS, so the config (and the
    `env_config` text in TensorBoard) lists every value used. Other envs take no room fields.
    """
    values = {k: v for k, v in overrides.items() if v is not None}
    if env_id == ROOMCHAIN_ID:
        values = {**room_chain.DEFAULTS, **values}
    elif any(k in values for k in ROOM_FIELDS):
        raise ValueError(f"{', '.join(k for k in ROOM_FIELDS if k in values)}: only for {ROOMCHAIN_ID}")
    return MiniGridConfig(**values)

def describe(config: MiniGridConfig) -> str:
    return ", ".join(f"{k}={v}" for k, v in asdict(config).items() if v is not None)

def make_env(env_id: str, config: MiniGridConfig, seed: int = 0) -> gym.Env:
    """One MiniGrid env; wrappers from the inside out. `seed` drives only the sticky actions."""
    room_kwargs = {k: getattr(config, k) for k in ROOM_FIELDS if getattr(config, k) is not None}
    if env_id == ROOMCHAIN_ID:
        env = gym.make(env_id, **room_kwargs)  # missing fields: room_chain.DEFAULTS
        pixel_obs = partial(PixelObs, tile_size=room_chain.TILE_PIXELS)  # 7 cells * 12 px = 84 px
    elif room_kwargs:
        raise ValueError(f"{', '.join(room_kwargs)}: only for {ROOMCHAIN_ID}")
    else:
        env = gym.make(env_id)
        pixel_obs = PixelObs
    env = FixedLayout(env, config.layout_seed)
    env = GoalReward(env)
    env = StickyAction(env, config.sticky_prob, seed)
    env = pixel_obs(env)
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
    return env_id.startswith("MiniGrid-") or env_id == ROOMCHAIN_ID

