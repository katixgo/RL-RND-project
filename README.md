# RL-RND-project

University project on *Exploration by Random Network Distillation* (Burda et al., 2019,
[arXiv:1810.12894](https://arxiv.org/abs/1810.12894)). This repository contains a port of
CleanRL's PPO+RND script to current libraries (`gymnasium` + `ale-py`, PyTorch). It runs
natively on Windows, macOS and Linux. The same script also trains on small grid worlds
(MiniGrid and our own `RoomChain-v0`), where we can count how often the agent visits each cell.

| File | What it is |
|---|---|
| `ppo_rnd.py` | the training script (PPO + RND). Every change to the original is marked `PORT:` |
| `rnd.py` | the RND parts, independent of PPO (networks, observation and intrinsic-reward normalization, intrinsic reward, predictor loss), so that other algorithms (e.g. DQN) can use them |
| `atari_env.py` | the Atari environments (preprocessing, `paper` / `cleanrl` presets, room tracking) |
| `minigrid_env.py` | the grid-world environments: wrappers that give MiniGrid envs the same 4 x 84 x 84 observations and vector-env interface as Atari |
| `room_chain.py` | our own grid world `RoomChain-v0`: N rooms in a row, connected by doors |
| `minigrid_logging.py` | grid-world statistics for TensorBoard (successes, cells visited, intrinsic reward vs. visit count per cell) |
| `compare_runs.py` | plots learning curves of two groups of runs (e.g. reference vs. port) |
| `same_scalars.py` | checks that two runs logged identical values (used to show that a code change leaves training unchanged) |
| `save_minigrid_frames.py` | saves sample frames of the grid worlds to `results/minigrid_frames/` |
| `plot_poster.py` | writes the poster plots and tables of the final runs (Montezuma's Revenge, 3-room RoomChain) from `runs/` to `results/` |
| `experiment_log.md` | one entry per run or check: date, code version, command, result |
| `results/` | result tables and poster plots of the final runs, saved plots of early Atari pilot runs, and the grid-world sample frames |
| `tests/` | tests for the environments, the networks, the RND parts and the training loop (`uv run pytest`) |
| `reference/` | the **unmodified** CleanRL script `ppo_rnd_envpool.py` with its own environment (Linux/WSL only) |
| `pyproject.toml`, `uv.lock` | the packages we need and their exact versions (read by uv) |

---

## 1. Setup

We use [uv](https://docs.astral.sh/uv/) to manage Python and all packages. uv reads
`pyproject.toml` (what we need) and `uv.lock` (the exact versions), creates a virtual
environment in `.venv/` and downloads the right Python version (3.12).

**1. Install uv** (once per machine):

- Windows (PowerShell): `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"`
- macOS / Linux: `curl -LsSf https://astral.sh/uv/install.sh | sh`

Open a new terminal afterwards so that `uv` is found.

**2. Install the project** (in the repository folder):

```bash
uv sync
```

The first time this downloads PyTorch (about 2.5 GB with CUDA on Windows/Linux). Later runs are fast.

**3. Check the GPU:**

```bash
uv run python -c "import torch; print('CUDA:', torch.cuda.is_available(), '| MPS:', torch.backends.mps.is_available())"
```

`uv run <command>` runs a command inside the project's environment, so you never need to
"activate" anything. If uv warns that `VIRTUAL_ENV=... does not match the project environment`,
you can ignore it (some other environment is active in your shell; uv uses `.venv` anyway).

### Which PyTorch build you get

| Platform | Build | Notes |
|---|---|---|
| Windows x86_64, Linux x86_64 | CUDA 12.6 (`cu126` index) | Also runs on machines **without** an NVIDIA GPU (falls back to CPU). Needs an NVIDIA driver ≥ 528 (Windows) / ≥ 525 (Linux) for GPU use. |
| macOS on Apple Silicon (M1-M4) | standard PyPI build | Uses the Apple GPU via MPS. |
| macOS on Intel | not supported | Current PyTorch has no Intel-Mac builds. |

**GPUs the `cu126` build does not support:** the build contains code for compute capability
5.0 to 9.0 (Maxwell, Pascal, Volta, Turing, Ampere, Ada, Hopper). It does **not** support
Blackwell GPUs (GeForce RTX 50xx, B100/B200) or GPUs older than Maxwell (Kepler).
Find your GPU's compute capability on <https://developer.nvidia.com/cuda-gpus>.

**Switching the CUDA version** (e.g. for an RTX 50xx): in `pyproject.toml`, change the index
URL from `.../whl/cu126` to `.../whl/cu130` (the name `pytorch-cu126` can stay or be renamed
in both places), then run `uv lock` and `uv sync`. `cu130` supports Turing and newer
(compute capability ≥ 7.5, including Blackwell) and needs an NVIDIA driver ≥ 580. Check your
driver version with `nvidia-smi`. The pinned PyTorch version (2.14.1) must exist on the index
you choose; see <https://download.pytorch.org/whl/torch/>. Please don't commit such a change
unless the whole team switches.

---

## 2. Running

```bash
uv run python ppo_rnd.py --help                        # all options with explanations
uv run python ppo_rnd.py --env-id MontezumaRevenge-v5   # full run with the paper settings (very long!)
```

All of CleanRL's options exist with CleanRL's defaults (`--num-envs 128`, `--num-steps 128`,
`--total-timesteps 2000000000`, ...), except the training-loop settings below, which follow the
original RND code. Results go to `runs/<run_name>/` (TensorBoard) and
checkpoints to `checkpoints/<run_name>/`.

A short smoke test (8 environments, ~50k steps, a few minutes on a laptop GPU):

```bash
uv run python ppo_rnd.py --num-envs 8 --total-timesteps 50000 --exp-name smoke
```

### Environment presets (`--env-preset`)

| Setting | `paper` (default) | `cleanrl` | Override flag |
|---|---|---|---|
| Episode ends | at game over only | also at every life loss (the game continues) | `--episodic-life True\|False` |
| Step cap per episode (agent steps) | 4500 (= 18,000 frames) | 108,000 (envpool 0.6.6) | `--max-episode-steps N` |
| Noop actions at reset | none | 1-30 random (incl. the FIRE press) | `--noop-max N` |
| Press FIRE at reset | no | yes (if the game has FIRE) | `--fire-reset True\|False` |
| Frame stack after a game reset | zero-padded | first frame repeated | `--stack-padding zeros\|first_frame` |

`paper` follows the original RND code
([openai/random-network-distillation](https://github.com/openai/random-network-distillation):
`atari_wrappers.py`, `run_atari.py`, `vec_env.py`). `cleanrl` reproduces exactly what the
reference script gets from envpool and is meant for verification against it.

Shared by both presets: frame skip 4 with max-pooling over the last two frames, grayscale,
84x84 resize (`INTER_AREA`), stack of 4 frames, sticky actions with probability 0.25,
minimal action set, rewards clipped to their sign for training.

Logged episode returns are always **unclipped, full-game scores** (from game start to game over
or step cap), in both presets.

### Grid worlds (`MiniGrid-...` and `RoomChain-v0`)

Env ids that start with `MiniGrid-`, and `RoomChain-v0`, are built by `minigrid_env.py`; all
other ids are Atari. The networks, the training loop and RND are the same for both. The Atari
flags (`--env-preset` and its overrides) give an error for a grid world, and the `--mg-...`
flags give an error for Atari. We have used and tested `MiniGrid-DoorKey-8x8-v0` and
`RoomChain-v0`.

```bash
uv run python ppo_rnd.py --env-id RoomChain-v0 --mg-num-rooms 2 --num-envs 32 --vector-mode sync \
    --update-proportion 1.0 --original-code --total-timesteps 81920 --exp-name smoke_chain
```

What the agent gets in a grid world:

- **Observation:** the last 4 frames, grayscale, 84x84, as for Atari; black frames after a
  reset. MiniGrid's own envs show the whole grid (without the highlighted view cone);
  RoomChain shows only the room the agent is in.
- **Actions:** MiniGrid's 7 actions (turn left, turn right, forward, pick up, drop, toggle,
  done).
- **Reward:** 1 for reaching the goal, 0 otherwise. This replaces MiniGrid's reward, which
  falls with the number of steps and so depends on the episode limit.
- **Layout:** the same in every episode and every env. `--seed` changes the networks, the
  sampled actions and the sticky actions, not the map.
- **Sticky actions:** with probability 0.25 the previous action is repeated, per agent step.
- **Episode end:** at the goal or at the step limit (DoorKey-8x8: 640 steps; RoomChain:
  40 steps per room).

**RoomChain-v0** (`room_chain.py`) is our own environment: N rooms of 7x7 cells (walls
included) in a row. Neighbouring rooms are connected by one door, which the agent opens with
`toggle` and which then stays open. The agent starts in room 1; the goal is in room N. The
shortest path takes 11 actions in every room with a door and 7 in the last room (N = 2: 18).

The rooms differ only in *where* their 6 gray floor tiles lie; any two rooms share at most 2
tile positions. The reason: RND normalises every pixel and clips it at ±5, so for a rarely
seen room only the position of a pattern reaches RND, not its brightness. In a control where
rooms differed only in brightness, 680 pixels differed in the raw frames but only 242 after
the normalisation; with the tile positions, the two most similar rooms differ in at least
1,110 pixels (`experiment_log.md`, RoomChain checks). The tiles don't block the agent. With
these settings at most 23 rooms are possible. Sample frames are in `results/minigrid_frames/`.

| Flag | Default | Effect |
|---|---|---|
| `--mg-sticky-prob` | 0.25 | probability of repeating the previous action (0 = no sticky actions) |
| `--mg-bonus-window` | 10 | number of recent iterations for the windowed statistics (see "MiniGrid statistics") |
| `--mg-num-rooms` | 6 | RoomChain only: number of rooms N |
| `--mg-steps-per-room` | 40 | RoomChain only: the episode limit is this × N agent steps |
| `--mg-room-tiles` | 6 | RoomChain only: floor tiles per room |
| `--mg-room-max-shared` | 2 | RoomChain only: most tile positions any two rooms may share |

The settings all grid-world runs share are under "Standard settings for grid-world runs".

### Training-loop settings (CleanRL vs. original RND code)

The port follows the original code by default (one rule: follow the original code wherever
the port allows; its default of 32 envs per worker is also our scale). The last column restores
CleanRL's value.

| Setting | CleanRL | Original RND code = **port default** | Flag for CleanRL's value |
|---|---|---|---|
| Learning-rate schedule | linear decay to 0 | constant² | `--anneal-lr` |
| Gradient clipping | max norm 0.5 | none¹ (`--max-grad-norm 0`) | `--max-grad-norm 0.5` |
| Advantage normalization | per minibatch | none | `--norm-adv` |
| Extrinsic value loss | clipped | unclipped | `--clip-vloss` |
| Value-loss weight (per value head) | 0.5 · 0.5 · MSE | 0.5 · MSE (`--vf-coef 1.0`) | `--vf-coef 0.5` |
| Adam epsilon | 1e-5 | 1e-8 (TensorFlow default)³ | `--adam-eps 1e-5` |

¹ The original code computes a clipped gradient but then applies the unclipped one, and
`run_atari.py` sets `max_grad_norm=0` anyway.

² CleanRL's decay runs from the start to `--total-timesteps`. In a shortened run it reaches
zero at the end of that run, so learning is cut off early and the results depend on the planned
run length.

³ TensorFlow's Adam adds epsilon before the bias correction, PyTorch's after it. In PyTorch
terms, TensorFlow's epsilon is `1e-8 / sqrt(1 - 0.999^t)` at optimizer step `t`: about 32 times
larger at the first step, 1.26 times at step 1000, and practically equal after a few thousand
steps. Because epsilon is tiny compared to the gradient scale, this has no practical effect.

With these defaults the total loss is the original code's: policy surrogate (clip 0.1)
− 0.001 · entropy + 0.5 · MSE for each of the two value heads + RND predictor loss (mean
over the 512 features, masked by `--update-proportion`, divided by the number of kept samples),
summed with weight 1, in one Adam step with no gradient clipping and no advantage normalization.

All CleanRL training-loop settings together:

```bash
uv run python ppo_rnd.py --anneal-lr --max-grad-norm 0.5 --norm-adv --clip-vloss \
    --vf-coef 0.5 --adam-eps 1e-5
```

### Intrinsic-reward normalization (`--int-reward-norm`, default differs from CleanRL)

RND divides the intrinsic rewards by a running estimate of the standard deviation of the
discounted intrinsic return. `RewardForwardFilter` computes that return, and `RunningMeanStd`
tracks its statistics.

- `paper` (**default**): as in the original RND code. For each environment, the filter
  accumulates the discounted return **over time**. The statistics count all
  `num_steps × num_envs` values.
- `cleanrl`: as in the reference script. `curiosity_rewards` has shape
  `(num_steps, num_envs)`, and the script iterates over its transpose. So the filter
  discounts **across environments** instead of over time, and each rollout counts as
  `num_envs` values. This looks like a bug: the original code uses the same loop, but on a
  `(nenvs, nsteps)` buffer.

Because this is part of RND itself, the default follows the paper. Use
`--int-reward-norm cleanrl` to reproduce the reference script, e.g. for verification.

### Report configuration (`--original-code`)

**All runs for the report use `--original-code`.** It turns on the four settings that follow
the original code and are off by default (off = as the CleanRL reference):

| Flag | Off (default, as CleanRL) | On (as the original code) |
|---|---|---|
| `--rnd-score-reset-frame` | at an episode end, the intrinsic reward is computed on the last frame of the finished episode | on the first frame of the new episode; RND never sees an episode's last frame |
| `--rnd-train-on-scored` | the predictor trains on the rollout observations | the predictor trains on the frames that were scored |
| `--original-actor-head` | two layers, both with init scale 0.01, no skip connection | `hidden + relu(linear(hidden))` with init scale 0.1, then one linear layer (0.01): the critic's layout |
| `--rnd-leaky-slope 0.2` | slope 0.01 in the RND networks (PyTorch's default) | slope 0.2 (TensorFlow's default) |

Each flag can also be given on its own. With `--original-code`, the frames RND scores in a
rollout are the rollout observations shifted by one step, and the predictor trains on exactly
these frames (`tests/test_rnd_scored_frames.py`).

Full commands. We run 32 envs, and `--update-proportion 1.0` belongs to 32 envs (see below):

```bash
# Atari: RND, then the PPO baseline
uv run python ppo_rnd.py --env-id MontezumaRevenge-v5 --num-envs 32 --update-proportion 1.0 \
    --original-code --seed 1 --exp-name report_rnd
uv run python ppo_rnd.py --env-id MontezumaRevenge-v5 --num-envs 32 --update-proportion 1.0 \
    --original-code --int-coef 0 --seed 1 --exp-name report_ppo

# Grid world (RoomChain with 2 rooms, no sticky actions): RND, then the PPO baseline
uv run python ppo_rnd.py --env-id RoomChain-v0 --mg-num-rooms 2 --num-envs 32 --vector-mode sync \
    --update-proportion 1.0 --original-code --mg-sticky-prob 0 --seed 1 --exp-name report_chain_n2_rnd
uv run python ppo_rnd.py --env-id RoomChain-v0 --mg-num-rooms 2 --num-envs 32 --vector-mode sync \
    --update-proportion 1.0 --original-code --mg-sticky-prob 0 --int-coef 0 --seed 1 --exp-name report_chain_n2_ppo
```

**`--update-proportion` is not adjusted automatically.** It is the share of each batch the
predictor trains on. The paper's rule is 32 / num_envs: 0.25 for 128 envs (the two defaults),
1.0 for 32 envs. `--num-envs 32` alone keeps 0.25, and the predictor then learns from a
quarter of each batch.

**The PPO baseline is `--int-coef 0`.** It removes the intrinsic reward from the advantages.
The intrinsic reward is still computed, and the intrinsic value head is still trained on it,
as in the original code with `int_coeff=0`. In games with rare rewards the baseline's shared
layers therefore learn mostly from the intrinsic value loss. `--drop-int-value-loss` (only
with `--int-coef 0`, default off) leaves that loss out, for a baseline that learns from the
extrinsic reward only.

### Differences from the original code

From a line-by-line comparison with the original code (commit `f75c0f1`) and the paper's
Algorithm 1 and Appendix A. The measurements are in `experiment_log.md` (2026-12-06, audit).
"Flag" restores the original's behaviour; "none" means documented only.

| Item | Original code | Port (default) | Flag |
|---|---|---|---|
| Frame scored at an episode end | the first frame of the new episode (its vector env replaces the last observation with the reset observation) | the last frame of the finished episode | `--rnd-score-reset-frame` |
| Predictor training frames | the scored frames | the rollout observations. Together with the row above, an episode's last frame is then scored but never trained on (section 4, point 3) | `--rnd-train-on-scored` |
| Leaky-ReLU slope in the RND networks | 0.2 | 0.01. At initialisation the target's features vary 20% less between frames | `--rnd-leaky-slope 0.2` |
| Actor head | `hidden + relu(linear(hidden))`, init scale 0.1, then one linear layer, 0.01 | two layers, both 0.01, no skip connection. At initialisation the logits are about 140 times smaller, and so is the policy's gradient into the shared layers. Whether this changes how fast the agent learns is open: in one A/B on RoomChain (one seed per head) the port's head learned earlier (`experiment_log.md`, actor-head A/B) | `--original-actor-head` |
| Observation statistics | rollout observations; every scored frame enters them one rollout later | rollout observations. With the default scoring rule the last frames of episodes never enter them (DoorKey: the goal cell's pixels have variance 1e-6, so that patch always reaches RND clipped at ±5) | as the original with `--rnd-score-reset-frame` |
| PPO baseline | `int_coeff=0` keeps the intrinsic value loss | the same with `--int-coef 0` (see above) | none needed; `--drop-int-value-loss` is our addition |
| Third convolution of the policy | 4×4 | 3×3, as in Mnih et al. (2015), which the paper names as its encoder | none |
| Minibatches | 4 fixed groups of envs (whole trajectories), same order every epoch | all transitions shuffled anew every epoch; same size and number of steps | none |
| Grayscale | maximum of two RGB frames, then OpenCV grayscale | ALE grayscale per frame, then maximum. 0.01–0.5% of the pixels differ (most in Private Eye), on average by at most 0.024 gray levels | none |
| Intrinsic reward scale | mean of the squared errors | sum / 2, i.e. 256 times larger. Removed by the reward normalization; logged raw values are on this scale | none |
| Discounts, envs, predictor share | code defaults γ_ext = γ_int = 0.99, 32 envs, share 1.0 | the paper's values (Table 5): γ_ext 0.999, γ_int 0.99, 128 envs, share 0.25 | `--gamma`, `--int-gamma`, `--num-envs`, `--update-proportion` |
| Policy | recurrent (GRU) by default; the paper's Table 1 and Fig. 7 are recurrent, Fig. 9 is the CNN | CNN only. Compare our results with the paper's Fig. 9 | none |
| Start of training | all envs are reset after the random warm-up | no reset: see section 4, point 9 | none |
| Sticky actions | per emulator frame, previous action forgotten at a reset | Atari: the same (done by ALE). MiniGrid: per agent step, no repeat on the first step | none |

The same in both (checked): the intrinsic-reward normalization (`paper` mode), the returns
and advantages of both streams (intrinsic: no episode ends; extrinsic: cut at every episode
end, step cap included), the loss, the optimizer settings and the `paper` environment preset.

### Settings for small hardware

| Flag | Effect |
|---|---|
| `--num-envs 8` (or 16, 32) | fewer parallel games: less CPU, RAM and GPU memory |
| `--num-steps 128` | rollout length; keep it unless memory is really short |
| `--total-timesteps 1000000` | shorter run |
| `--device cpu` / `cuda` / `mps` | force a device (default `auto`: CUDA > MPS > CPU) |
| `--vector-mode sync` | run all games in the main process (slower, easier to debug, less RAM) |

GPU memory: the rollout stores `num_envs × num_steps` observations of 28 KB each (uint8), e.g.
128 × 128 → 0.46 GB, 32 × 128 → 0.12 GB. The networks are small. Note that `--num-envs` and
`--num-steps` change the batch size, which is a hyperparameter: results with fewer envs are
not directly comparable to the paper.

**RAM per env in `async` mode (known, not fixed).** Each env runs in its own process, started
with `spawn`. A spawned process re-imports the main script, so every env worker imports
`ppo_rnd.py` and with it torch: about 300-500 MB per worker instead of about 70 MB for the env
code alone (measured on Windows: importing `minigrid_env` alone 66 MB, `ppo_rnd` 528 MB).
32 async envs therefore need about 10 GB of RAM, 128 envs about 40-60 GB. When RAM runs out,
the system swaps and the run nearly stops (no error message). Workaround: `--vector-mode sync`
runs all envs in the main process (one process, about 0.6 GB). Measured on a laptop
(RTX 3050, DoorKey-8x8, RND): 32 envs sync 736 steps/s; 8 envs async 571; 8 envs sync 507.
This affects Atari in the same way (same `make_vector_env` design).

### Checkpoints and resuming

A checkpoint is saved every 50 iterations (`--checkpoint-every N`, 0 = only at the end) to
`checkpoints/<run_name>/latest.pt`. It contains the policy, the RND predictor **and** the
fixed RND target network, the optimizer, the observation/reward normalization statistics, the
step counters and the random-number generator states.

```bash
uv run python ppo_rnd.py --resume checkpoints/<run_name>              # continue a run
uv run python ppo_rnd.py --stop-after-iterations 500 ...              # save and stop (cluster time limits)
```

When resuming, all settings come from the checkpoint. Only `--device`, `--vector-mode` and the
checkpoint options can change. TensorBoard logging continues in the same `runs/<run_name>/`
directory, and with `--track` in the same W&B run.

**What a resume restores, and what it doesn't.** Restored exactly: the policy, the RND
predictor and target, the optimizer, the observation and reward statistics, the reward filter,
the random-number generators, the counters and the MiniGrid statistics. **Not restored: the
state of the games.** At a resume every env starts a new episode (with seeds derived from the
iteration, so the first episodes are not replayed), and there is no new warm-up. This means:

- A run of 2k iterations is not identical to k iterations plus a resumed k.
- Right after a resume all envs are at the start of an episode at the same time. For up to one
  episode (Atari: at most 4500 steps = 35 rollouts) the batches hold only early-game states.
- The episodes that were running at the checkpoint are lost: they are never logged.
- The intrinsic return is not cut: it has no episode ends, and the reward filter continues.

So resume as rarely as possible, and write down at which iteration a run was resumed.

Only load checkpoints you created yourself (`torch.load` with `weights_only=False`).

### Logging

```bash
uv run tensorboard --logdir runs        # then open http://localhost:6006
```

Weights & Biases: run `uv run wandb login` once, then add `--track`
(`--wandb-project-name`, `--wandb-entity`).

Logged scalars are CleanRL's, plus `charts/episode_rooms` (rooms visited in an episode) and
`charts/total_rooms` (rooms visited so far) for Montezuma's Revenge and Pitfall. The room
number is read from game RAM, as in the original code (address 3 for Montezuma, 1 for Pitfall).

#### Standard settings for grid-world runs

All MiniGrid runs use **32 envs in sync mode** (`--num-envs 32 --vector-mode sync`), so their
results stay comparable with each other, and `--update-proportion 1.0`. The latter follows the
RND paper's rule for the predictor's share of each batch, 32 / num_envs: with 128 envs it is
0.25 (the default), with 32 envs 1.0.

All grid-world runs for the report also use **`--original-code`** (see "Report
configuration"). Earlier grid-world runs fall into two groups, and neither counts as a result:

- without `--rnd-train-on-scored` (`sanity_rnd_det`, `sanity_ppo_det`): "before the fix", the
  last frame of an episode was scored but never trained on (section 4, point 3);
- with `--rnd-train-on-scored` only (`sanity_rnd_det_fix`, `pilot_chain_*`): the last frame of
  an episode is scored and trained on. The original code never shows RND that frame.

First runs with the report configuration (`pilot2_chain_n2_rnd`, `pilot2_chain_n2_ppo`,
RoomChain with 2 rooms, 3M steps, one seed): RND solves the task from about 1.1M steps on,
the PPO baseline never reaches the goal. They are pilots: one seed each. See
`experiment_log.md`.

Final runs, all with the report configuration (commands and details in `experiment_log.md`):

- **RoomChain with 3 rooms**, 5M steps, 5 seeds per method (`scale_n3_rnd`,
  `report_chain_n3_rnd`, `report_chain_n3_ppo`): RND solves the task in 5 of 5 seeds, between
  1.0M and 3.2M steps. The PPO baseline reaches the goal in 0 of its 208,160 episodes. Tables:
  `results/chain_results.md` (all RoomChain runs) and `results/chain_n3_reach.md`.
- **Montezuma's Revenge**, 20.48M steps (5,000 iterations, 32 envs), 3 seeds per method
  (`report_rnd`, `report_ppo`): mean return over the last 25% of the steps 2,385 for RND and
  245 for PPO; rooms found 11.7 and 4.7 (means of 3 seeds). These are short runs: about 4% of
  the 1.97 billion frames the paper uses for most experiments. They are not a reproduction of
  its final scores.
  Table: `results/montezuma_results.md`.
- **Plots:** `uv run python plot_poster.py` reads the run folders in `runs/` and writes the
  poster plots (`results/poster_montezuma_se.png`, `results/poster_chain_n3_se_5seeds.png`)
  and the two tables above. `runs/` is git-ignored, so the run folders must be copied there
  first.

Atari: the earlier runs on commit `8b26e1d` (32 envs) are pilots, before the fix. With all new flags
off, the code trains exactly as `8b26e1d`: `same_scalars.py` found all logged values identical
(last checked on commit `a96c4c7`, see `experiment_log.md`). Repeat the check after every
change to `ppo_rnd.py`, `rnd.py` or `atari_env.py`.

#### MiniGrid statistics (`minigrid/...`, MiniGrid env ids only; see `minigrid_logging.py`)

A *cell* is the agent's position (x, y). Each intrinsic reward is counted at the cell of the
frame RND scored, so n(s) counts scored frames. At an episode end that cell depends on the
scoring rule:

- default: the last cell of the finished episode (the goal, after a success);
- `--rnd-score-reset-frame` (also in `--original-code`): the start cell of the new episode. A
  cell that only ever ends an episode, like the goal, then has n = 0 and no bonus, because RND
  never sees its frame. It is left out of the bonus-vs-visits statistics.

Where the agent really went is tracked separately, so `cells_visited_share`, `rooms_visited`
and the per-episode values are the same under both rules. Only training steps count, not the
random steps of the observation-normalisation phase, so the visit counts add up to
`global_step`. Intrinsic rewards are *raw* (before the division by their running std). The
first logged episode of each env also contains its warm-up steps (section 4, point 9).

| Tag | Meaning |
|---|---|
| `episode_success`, `episode_length`, `episode_cells`, `episode_furthest_room` | per episode: goal reached (terminated on a goal cell), length, distinct cells visited, highest room number reached |
| `cells_visited_share`, `rooms_visited`, `first_success_step` | over training: share of reachable cells ever visited, rooms ever visited, global step of the first success |
| `bonus_count_spearman` | Spearman correlation between the mean intrinsic reward per cell **over the whole run** and 1/sqrt(n), n = cumulative visit count |
| `bonus_count_spearman_window` | the same with the mean intrinsic reward over the **last K iterations** only (`--mg-bonus-window K`, default 10), n still cumulative; cells not visited in the window are left out |
| `bonus_count_slope_window` | least-squares slope of log(windowed mean intrinsic reward) vs. log(n) |

**Sign convention.** Both Spearman curves: **positive = cells with fewer visits have a higher
bonus**; 0 = no relation. The slope has the **opposite sign** because it is taken against
log(n), not 1/sqrt(n): fewer visits / higher bonus gives a **negative** slope. A count-based
bonus 1/sqrt(n) has slope -0.5 (and Spearman +1).

Why two versions: early in training every frame gets a high bonus, so the whole-run mean also
depends on *when* a cell was visited; the windowed mean shows the bonus as it is now.

With each checkpoint, `checkpoints/<run_name>/minigrid_cells_<iteration>.npz` stores the
arrays (indexed `[x, y]`): `visits` (cumulative n), `reached` (cells an action led to),
`mean_int_reward` (whole run),
`window_visits` and `window_mean_int_reward` (last K iterations), `bonus_window` (K), and
`rooms` (room number per cell, 0 = wall). Unvisited cells have `nan` as mean reward.

---

## 3. Verification against the CleanRL reference

The reference script needs envpool, which only exists for Linux. On Windows use WSL2 (Ubuntu).
`reference/pyproject.toml` pins CleanRL's own versions (envpool 0.6.6, gym 0.23.1,
torch 2.4.1, Python 3.10).

**Reference (Linux or WSL2 terminal, in the repository's `reference/` folder):**

On Windows, open a WSL terminal first (type `wsl` in PowerShell) and go to the repository,
e.g. `cd /mnt/c/Users/<you>/.../RL-RND-project`. Don't send the commands through
`wsl -- ...` from PowerShell or Git Bash: the Windows shell then changes `$seed` and the paths.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh     # once, if uv is not installed
cd reference
# keep the Linux environment out of the Windows folder (faster, no clash with Windows):
export UV_PROJECT_ENVIRONMENT=$HOME/.venvs/cleanrl-reference
uv sync
for seed in 1 2 3; do
  uv run python ppo_rnd_envpool.py --env-id MontezumaRevenge-v5 --seed $seed \
      --num-envs 8 --total-timesteps 50000 --exp-name ref
done
```

**Port (any OS, repository root), identical settings and seeds.** Use the `cleanrl` environment
preset, CleanRL's intrinsic-reward normalization **and** all of CleanRL's training-loop
settings (second line):

```bash
for seed in 1 2 3; do
  uv run python ppo_rnd.py --env-preset cleanrl --int-reward-norm cleanrl \
      --anneal-lr --max-grad-norm 0.5 --norm-adv --clip-vloss --vf-coef 0.5 --adam-eps 1e-5 \
      --env-id MontezumaRevenge-v5 --seed $seed --num-envs 8 --total-timesteps 50000 --exp-name port
done
```

(PowerShell: `foreach ($seed in 1,2,3) { uv run python ppo_rnd.py --env-preset cleanrl --int-reward-norm cleanrl --anneal-lr --max-grad-norm 0.5 --norm-adv --clip-vloss --vf-coef 0.5 --adam-eps 1e-5 --env-id MontezumaRevenge-v5 --seed $seed --num-envs 8 --total-timesteps 50000 --exp-name port }`)

**Compare (repository root):**

```bash
uv run python compare_runs.py --a "reference/runs/*__ref__*" --b "runs/*__port__*" \
    --labels reference port --out compare.png
```

The two codes cannot produce identical numbers. The emulator versions and random-number
streams differ, so compare the curves over several seeds. The commands above are smoke tests.
For a meaningful comparison, use the full settings (`--num-envs 128`) on the cluster with
several seeds. Montezuma's Revenge needs many millions of steps before any score appears, so
also compare a game with faster feedback (e.g. `--env-id Breakout-v5`, about 10M steps).

Expected differences in the logged curves, caused by envpool and not by the algorithm:

- `episodic_length`: the reference counts one extra "reset" step per episode (and per lost life).
- The reference logs only episodes that end in game over. The port also logs episodes that
  hit the step cap.

---

## 4. Differences between the port and the reference script

The intended deviations are defaults that follow the paper / original code. Rule: follow the
original code wherever the port allows (its default of 32 envs per worker is also our scale).

- the environment preset (`paper` instead of envpool's settings)
- the intrinsic-reward normalization (`paper` instead of CleanRL's filter over the env axis,
  see above)
- a constant learning rate (`anneal_lr` defaults to False instead of True). CleanRL's linear
  decay is stretched over `--total-timesteps`, so in shortened runs it cuts learning off early
  and makes results depend on the planned run length. `--anneal-lr` restores CleanRL's decay.
- no gradient clipping (`max_grad_norm` 0 instead of 0.5)
- no advantage normalization (`norm_adv` False instead of True)
- unclipped extrinsic value loss (`clip_vloss` False instead of True)
- value-loss coefficient `vf_coef` 1.0 instead of 0.5 (0.5 · MSE per value head)
- Adam epsilon `adam_eps` 1e-8 instead of 1e-5

See the training-loop table in section 2 for the flags that restore CleanRL's values.

With `--env-preset cleanrl --int-reward-norm cleanrl --anneal-lr --max-grad-norm 0.5 --norm-adv
--clip-vloss --vf-coef 0.5 --adam-eps 1e-5`, the remaining differences are:

1. **Environments:** envpool is replaced by `atari_env.py`, which reimplements envpool's
   Atari preprocessing on ale-py's `ALEInterface` (same steps, same order). The emulator
   version (ale-py 0.12.1) and the random-number streams differ from envpool 0.6.6, so runs
   are not bit-identical.
2. **Episode boundaries:** envpool resets an environment on the step *after* an episode ends.
   That step ignores the action, returns reward 0 and moves from the last frame of the old
   episode to the first frame of the new one (envpool issue #194). We use gymnasium's
   **same-step autoreset**: the step that ends an episode already returns the new episode's
   first observation. This keeps CleanRL's `dones[t+1]` bookkeeping exactly right, and no
   transition crosses an episode boundary.
3. **Intrinsic reward at an episode end** is by default computed from the real last
   observation (`final_obs`), as the reference effectively does. *Deviation from the original
   RND code*, which uses the first observation of the new episode there;
   `--rnd-score-reset-frame` does the same.
   **Known side effect of the default (port bug):** the predictor trains on the rollout
   observations (`b_obs`). With same-step autoreset (point 2) the last frame of an episode is
   scored but is never a rollout observation, so the predictor never trains on it and its bonus
   never falls. This holds for terminated and truncated episodes, in MiniGrid and in Atari.
   It matters where the last frame looks like no other frame: in DoorKey the frame with the
   agent on the goal kept a mean bonus of 70–81 over 3,115 visits while other cells fell to
   about 0.1, and that bonus alone made the agent reach the goal (with the predictor trained on
   the last frames: 6 successes instead of 3,115, see experiment_log.md). In Atari the last
   frame at game over mostly repeats an earlier frame (random play, see experiment_log.md).
   The reference doesn't have this: envpool's extra reset step stores the last frame as a
   rollout observation. Two flags, both default off so that earlier runs (Atari on 8b26e1d
   included) are reproduced exactly:
   - `--rnd-train-on-scored` trains the predictor on the scored frames instead. It changes only
     the predictor's training frames; observation statistics still come from the rollout
     observations.
   - `--rnd-score-reset-frame` scores the new episode's first frame, so last frames are neither
     scored nor trained on, as in the original code.

   The report runs use both (`--original-code`).
4. **Logging:** returns are unclipped full-game scores logged at game over *or* step cap. The
   reference logs only at game over, and its return counter is not reset at the step cap.
   Lengths count agent steps only. Room scalars were added.
5. **Memory:** rollout observations are stored as uint8 and converted to float when fed to
   the networks (same values). The RND input normalization runs per minibatch instead of
   once for the whole batch (same statistics, same values).
6. **Numerics:** `RunningMeanStd` is our own copy of gym's (same float64 algorithm). On
   Apple MPS the RND input normalization runs in float32, because MPS has no float64.
7. New flags: `--adam-eps` (was hard-coded 1e-5); the flags that follow the original code,
   all default off (`--rnd-score-reset-frame`, `--rnd-train-on-scored`,
   `--original-actor-head`, `--rnd-leaky-slope`, and `--original-code` for all four);
   `--drop-int-value-loss`; the grid-world flags (`--mg-...`, no effect on Atari runs); and
   with no effect on training `--device`, env overrides, checkpoint flags and
   `--debug-dump-dir` (saves each rollout's frames for the tests). `--cuda` and
   `--capture-video` are kept for compatibility (`--capture-video` is unused, as in the
   original). The help texts of `--int-coef` and `--ext-coef` were swapped in the original and
   are fixed (the values are unchanged).
8. **Resume:** see "Checkpoints". After a resume the games restart, with seeds derived from
   the iteration.
9. **Stale first observation**, kept as in the reference (the original RND code instead
   resets all envs after the warm-up). The random-agent warm-up for the observation statistics
   steps the envs 128 × 50 times, but the first rollout starts from the observation that
   `reset()` returned before the warm-up. So the very first action of each env is chosen for
   an observation the env is no longer in: one wrong transition per env in the whole run.
   The envs also keep the episode they are in, so the first logged episode of each env
   includes warm-up steps (its length, and in MiniGrid its cells and furthest room). After a
   resume there is no warm-up and no stale observation.
10. **Code layout:** the RND parts (`RNDModel`, `ObsNormalizer`, `RunningMeanStd`,
    `RewardForwardFilter`, `update_int_reward_rms`, `layer_init` and helpers) are in `rnd.py`,
    unchanged. The intrinsic-reward computation and the predictor loss were inline in the
    training loop; they are the functions `intrinsic_reward` and `predictor_loss` in `rnd.py`,
    with the same operations. A short run gave bit-identical logged values and checkpoints
    before and after the move, and old checkpoints still load.
11. **Grid worlds:** the reference is Atari only. Grid-world env ids are built by
    `minigrid_env.py` and logged by `minigrid_logging.py` (section 2, "Grid worlds"). For
    Atari env ids this code is not used, and Atari training is unchanged (checked with
    `same_scalars.py`, see `experiment_log.md`).

Not changed with all flags off (apart from the defaults above): networks, initialization, loss terms, optimizer
type, PPO/RND update, GAE, observation normalization, all other hyperparameters.

### Differences to the original RND code

These are listed in section 2, "Differences from the original code", with the flag that
removes each one where there is a flag.

### Why not ale-py's built-in vector environment?

We evaluated `ale_py.AtariVectorEnv` (ale-py 0.12.1) and decided against it:

- It does not support envpool's life-loss episodes. Its autoreset always restarts the whole
  game, so `episodic_life=True` turns every life loss into a new game. `life_loss_info=True`
  only sets the flag and skips the noop/fire reset.
- Its reset order differs: FIRE comes before the noops.
- It was only 10-30% faster than gymnasium's `AsyncVectorEnv` in a random-action benchmark
  on Windows. Our wrapper reaches the same speed as ale-py's vector env.

It does support same-step autoreset and the `paper` episode definition.

---

## 5. Tests

```bash
uv run pytest -m "not slow"     # quick suite: no training runs (under 1 minute on a laptop)
uv run pytest                   # everything, including short training runs (about 2.5 minutes)
```

Tests of the whole training loop (marked `slow`): the bonus of a repeatedly scored frame
falls only if the predictor trains on it (`test_rnd_training_frames.py`); which frame is
scored at an episode end, which frames the predictor trains on and which cell the bonus is
counted at, for every combination of the flags (`test_rnd_scored_frames.py`); logging across
a resume (`test_minigrid_logging.py`). `test_networks.py` pins every layer of the policy and
the RND networks (sizes, initialization scales, leaky slope) for both actor heads, and checks
that the default networks start from the same weights as the reference layout.

The other tests check every setting that differs between the presets (episode end, step cap, noop
start, fire reset, frame-stack padding), the pixel processing, clipped vs. unclipped rewards,
room tracking and the same-step autoreset of the vector environment (also with
multiprocessing). They also check both intrinsic-reward normalization modes against values
computed by hand, `RunningMeanStd`, and the RND interface in `rnd.py` (observation
normalization, intrinsic reward, predictor loss and its random mask, no gradients into the
target network).

Grid worlds: `test_minigrid_env.py` checks the wrappers (fixed layout, pixels, goal reward,
sticky actions, episode statistics, autoreset); `test_room_chain.py` checks the RoomChain
layout, the one-way doors, the shortest path, the tile positions and how different the rooms
look after RND's normalisation; `test_minigrid_logging.py` checks the visit counts and the
bonus-vs-visits statistics under both scoring rules.

---

## Credits

- **CleanRL** ([vwxyzjn/cleanrl](https://github.com/vwxyzjn/cleanrl)), MIT license:
  `ppo_rnd.py` and `rnd.py` are a port of `ppo_rnd_envpool.py`; see `reference/LICENSE-cleanrl.txt`.
- **Burda, Edwards, Storkey, Klimov (2019)**, *Exploration by Random Network Distillation*,
  ICLR. The original code ([openai/random-network-distillation](https://github.com/openai/random-network-distillation))
  was used only as a reference for its settings; no code was copied from it.
- **envpool** ([sail-sg/envpool](https://github.com/sail-sg/envpool)), Apache-2.0: `atari_env.py`
  reimplements the behaviour of `envpool/atari/atari_env.h`.
- **Arcade Learning Environment / ale-py**, **Gymnasium** and **MiniGrid** (Farama Foundation).
