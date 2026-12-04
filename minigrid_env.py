"""MiniGrid environments for the PPO+RND study (gymnasium + minigrid).

Built from small wrappers around a MiniGrid env, so that the output matches
atari_env.make_vector_env and the training loop, Agent and rnd.py stay unchanged.
"""

from __future__ import annotations

import gymnasium as gym
import minigrid  # registers the MiniGrid-* env ids with gymnasium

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