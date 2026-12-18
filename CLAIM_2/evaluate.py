"""Evaluate a trusted checkpoint in independent held-out Atari episodes."""
import argparse
import json
from dataclasses import replace

import numpy as np

from common import checkpoint
from common.atari_env import make_atari
from common.config import Config
from common.evaluation import evaluate
from common.utils import choose_device, seed_everything
from train import AGENTS


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    parser.add_argument("--episodes", type=int)
    args = parser.parse_args(argv)
    state = checkpoint.load(args.checkpoint)
    cfg = Config(**state["config"])
    cfg = replace(cfg, eval_episodes=cfg.eval_episodes if args.episodes is None else args.episodes,
                  device=args.device).validate()
    device = choose_device(cfg.device)
    seed_everything(cfg.seed, cfg.cpu_threads, cfg.deterministic)
    env = make_atari(cfg.env_id, cfg.episode_cap)
    try:
        if env.action_space.n != state["actions"]:
            raise ValueError("Checkpoint action space mismatch")
        agent = AGENTS[cfg.algo](env.action_space.n, cfg, device)
    finally:
        env.close()
    agent.load_state_dict(state["agent"])
    episodes = evaluate(agent, cfg)
    print(json.dumps({"step": state["step"], "device": str(device), "episodes": episodes,
                      "mean_raw_return": float(np.mean([e["raw_return"] for e in episodes]))}, indent=2))


if __name__ == "__main__":
    main()
