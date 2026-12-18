# Project: challenging Random Network Distillation (RND)

## What this is
University project (4 people) on "Exploration by Random Network Distillation"
(Burda et al., 2019, https://arxiv.org/abs/1810.12894). We test two questions:
1. Why does RND perform better on Montezuma's Revenge but not on other sparse-reward games?
2. How does RND perform with other RL algorithms (e.g., DQN) instead of PPO?
We don't need the paper's exact numbers, but RND behavior must stay faithful to the paper.

## Code base
- `reference/ppo_rnd_envpool.py`: unmodified CleanRL RND+PPO script (MIT license, see
  `reference/LICENSE-cleanrl`). Read-only; the basis of our port.
- Paper's original code: https://github.com/openai/random-network-distillation
  (TensorFlow 1, not runnable for us). Use it only as a reference for the paper's settings
  (e.g., `atari_wrappers.py`, `run_atari.py`). It has no license file, so don't copy code from it.
- Our code: PyTorch, `gymnasium` + `ale-py`, managed with `uv`.

## Hardware
- Team machines are mixed and partly unknown: Windows/macOS/Linux; NVIDIA GPU, Apple GPU
  or CPU only. Code must run natively on all of them, scaled via CLI flags.
- Long runs will later go to a Linux university cluster (specs unknown).
- This machine: native Windows, RTX 3050 Laptop GPU, 4 GB GPU memory, driver supports
  CUDA up to 12.9.

## Rules
- Don't change RND/PPO logic or hyperparameters silently; list every deviation from the reference.
- No long experiments; smoke tests only (few environments, short runs).
- Explain changes briefly; the team is new to dependencies and environment setup.
- Work in small commits.