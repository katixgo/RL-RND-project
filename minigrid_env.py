"""MiniGrid environments for the PPO+RND study (gymnasium + minigrid).

Built from small wrappers around a MiniGrid env, so that the output matches
atari_env.make_vector_env and the training loop, Agent and rnd.py stay unchanged.
"""

from __future__ import annotations

from collections import deque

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
    -> resize with INTER_AREA. After a reset the stack is padded with black frames, as in the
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

class GoalReward(gym.Wrapper):
    """Reward 1 when the agent reaches the goal, 0 otherwise.

    Replaces MiniGrid's step-discounted reward 1 - 0.9 * step_count / max_steps, which would
    depend on the episode limit. MiniGrid's reward is kept in info["minigrid_reward"].
    """

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        base = self.env.unwrapped
        cell = base.grid.get(*base.agent_pos)
        at_goal = terminated and cell is not None and cell.type == "goal"
        info["minigrid_reward"] = float(reward)
        return obs, 1.0 if at_goal else 0.0, terminated, truncated, info