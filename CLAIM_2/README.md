# Random Network Distillation across Atari learners

Montezuma’s Revenge rarely awards points, so an agent can play for a long time without a useful learning signal. Random Network Distillation (RND) adds a second signal: a fixed random network and a trainable predictor look at the newest frame, and the prediction error becomes a novelty bonus. Unfamiliar screens score higher, which can encourage exploration before the game itself gives any points.

This repository asks whether that bonus helps three different learners by different amounts when each of them receives the same number of training decisions. The learners are PPO, DQN, and Discrete SAC. Each is trained twice under the same seed, once with RND and once without it. That gives six cells. The comparison is the paired difference, RND on minus RND off, rather than a single score pooled across algorithms.

The main outcome is how many distinct rooms the agent reaches during training, and how early it reaches them. That is summarized as the normalized area under the room-coverage curve. Game score is recorded separately, in the original Atari points. Held-out evaluation uses greedy actions on separate seeds and does not count toward the training budget.

The protocol, update rules, and references are in [docs/methodology.md](docs/methodology.md), [docs/references.md](docs/references.md), and [docs/validation_report.md](docs/validation_report.md).

## How the code is organized

`train.py` runs one cell. It loads the configuration, builds the Atari environment, and calls the selected learner. It does not implement the learning rule itself.

`algorithms/` contains the three learners:

- `ppo.py` collects a rollout and updates an actor and value heads.
- `dqn.py` stores transitions in a replay buffer and regresses Q-values.
- `discrete_sac.py` learns a categorical policy and two critics, with a tunable entropy temperature.

`common/` is shared by all three. `atari_env.py` and `collector.py` step Montezuma’s Revenge. `rnd.py` scores novelty and trains the predictor. `networks.py` is the convolutional encoder. `replay_buffer.py` is the off-policy buffer used by DQN and SAC. `evaluation.py` and `metrics.py` handle held-out episodes and room coverage. `config.py` merges defaults, `configs/<algorithm>.yaml`, and command-line overrides.

`scripts/run_experiments.py` launches the cells. `scripts/aggregate_results.py` reads finished runs and pairs them by seed. `scripts/plot_results.py` draws figures from those tables. `evaluate.py` loads a saved policy and prints held-out scores.

## Install

From the repository root, with Python 3.11:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-macos-arm64.txt   # or requirements-linux-cu126.txt
python -m pip check
python -m pytest -q
```

`--device auto` selects CUDA, then MPS, then CPU. The pinned ALE wheel includes the Montezuma’s Revenge ROM.

## Run one cell

```bash
python train.py --algo ppo --rnd --device mps --seed 42 --total-timesteps 10000
python train.py --algo ppo --no-rnd --device mps --seed 42 --total-timesteps 10000
```

`--algo` is `ppo`, `dqn`, or `discrete_sac`. `--rnd` and `--no-rnd` select the two sides of a pair. `--total-timesteps` is the number of training decisions across the parallel streams. Evaluation steps are counted separately and are not part of that budget.

Each launch writes a new directory:

```text
results/MontezumaRevenge/<algorithm>/rnd_on|rnd_off/seed_<seed>/<run-id>/
  config.yaml          settings actually used
  summary.json         final coverage, scores, and status
  episodes.jsonl       completed training episodes
  evaluations.jsonl    held-out episodes
  checkpoints/policy.pt    weights for evaluation
  checkpoints/latest.pt    full state for resume
```

```bash
python evaluate.py RUN_DIR/checkpoints/policy.pt --device cpu --episodes 5
python train.py --resume RUN_DIR/checkpoints/latest.pt
```

## Run and analyze the cohort

```bash
python -m scripts.run_experiments --device cuda --seeds 42 123 456 \
  --total-timesteps 1000000 --output-dir results/final --dry-run
python -m scripts.aggregate_results --root results/final --seeds 42 123 456 \
  --budget 1000000 --output results/analysis
python -m scripts.plot_results --source results/analysis --output results/plots
```

`--dry-run` only prints the six cells for each seed. Aggregation keeps completed runs, matches RND on with RND off by algorithm and seed, and writes the paired coverage gains.
