import numpy as np
import torch

from common.atari_env import make_atari, room_id
from common.collector import Collector


class EvaluationStopped(Exception):
    """The learner is safe to retain, but this evaluation did not finish."""


@torch.no_grad()
def evaluate(agent, cfg, factory=None, stop_requested=lambda: False):
    """Held-out deterministic action selection, with no learner or RND updates."""
    factory = factory or (lambda: make_atari(cfg.env_id, cfg.episode_cap))
    was_training = agent.training
    agent.eval()
    episodes = []
    try:
        for seed in range(cfg.eval_seed, cfg.eval_seed + cfg.eval_episodes):
            if stop_requested():
                raise EvaluationStopped()
            c = Collector(factory, [seed], cfg.episode_cap, room_id)
            ret = 0.
            length = frames = 0
            try:
                while True:
                    if stop_requested():
                        raise EvaluationStopped()
                    actions, _ = agent.act(np.stack(c.obs), greedy=True)
                    t, = c.step(actions)
                    ret += t.raw_reward
                    length += 1
                    frames += t.frames
                    if t.terminated or t.truncated:
                        episodes.append(dict(eval_seed=seed, raw_return=ret, transitions=length,
                                             emulator_frames=frames, terminated=t.terminated,
                                             truncated=t.truncated))
                        break
            finally:
                c.close()
    finally:
        agent.train(was_training)
    return episodes
