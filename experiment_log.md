# Experiment log

One entry per run or check: date, code version, command, result. Smoke tests only check that
the code runs; their numbers say nothing about how well an algorithm learns.

---

## 2026-12-05: Atari unchanged after adding MiniGrid (stage 1)

**Question:** does the Atari path still train exactly as at commit `8b26e1d` (the version the
Atari experiments use)?

**Code:** `8b26e1d` vs. branch `minigrid-env` at `0d319f4`.
**Machine:** Windows laptop, RTX 3050 (4 GB), CUDA.

**Method:** the old commit checked out with `git worktree add --detach <folder> 8b26e1d`; the
same command run in both versions:

```
uv run python ppo_rnd.py --env-id Breakout-v5 --seed 1 --num-envs 8 \
    --num-iterations-obs-norm-init 2 --total-timesteps 10240 --exp-name before|after
```

then `uv run python same_scalars.py <run_before> <run_after>`.

**Result:** identical. All 11 logged scalars match value by value (52 episodes: return, length,
curiosity reward; 10 iterations: all losses and the learning rate). `charts/SPS` is excluded
(depends on machine load).

**Note:** Breakout covers the same code path as Montezuma's Revenge except the room logging,
which the MiniGrid changes don't touch. The TensorBoard hyperparameter table of Atari runs now
has an extra row `mg_sticky_prob = None` (not used); the logged values are unaffected.

---

## 2026-12-05: MiniGrid DoorKey-8x8 smoke runs (stage 1)

**Question:** does PPO+RND train on MiniGrid through the normal training script, with and
without the intrinsic reward?

**Code:** branch `minigrid-env` at `0d319f4`.
**Machine:** Windows laptop, RTX 3050 (4 GB), CUDA.

**Commands** (20 iterations = 8 envs x 128 steps x 20):

```
uv run python ppo_rnd.py --env-id MiniGrid-DoorKey-8x8-v0 --num-envs 8 --total-timesteps 20480 --exp-name smoke_rnd
uv run python ppo_rnd.py --env-id MiniGrid-DoorKey-8x8-v0 --num-envs 8 --total-timesteps 20480 --int-coef 0 --exp-name smoke_ppo
```

Environment: full-map grayscale 84x84 frames, stack of 4, fixed layout (layout seed 0),
sticky actions p = 0.25, reward 1 at the goal, episode limit 640 steps (MiniGrid's default).

**Results:**

| run | `--int-coef` | episodes | successes | SPS | `losses/fwd_loss` first → last | entropy first → last |
|---|---|---|---|---|---|---|
| smoke_rnd | 1.0 (default) | 32 | 0 | 420 | 0.179 → 0.078 | 1.946 → 1.916 |
| smoke_ppo | 0.0 | 32 | 0 | 422 | 0.179 → 0.080 | 1.946 → 1.946 |

**Observations:**
- Both runs complete. Every episode ends at the 640-step limit; no success, as expected after
  only 20k steps.
- The RND predictor learns in both runs (`fwd_loss` halves). With `--int-coef 0` the intrinsic
  reward is still computed and logged, but does not affect the policy.
- Only the RND run moves the policy away from uniform (entropy 1.946 = ln 7 = uniform over the
  7 actions). Without a reward signal, PPO has nothing to learn from.
- The printed SPS is low because the timer includes the observation-normalisation phase
  (50 iterations of random actions = 51,200 steps that are not counted as training steps).
  For 20 iterations this phase takes longer than the training. Comparable speed numbers need
  longer runs. Breakout with the same settings: about 660 SPS.

---

## 2026-12-05: DoorKey-8x8 sanity runs, RND vs. PPO, sticky actions off (before the fix)

**Status:** before the fix of the training-frame bug (next two entries). These runs count only
as evidence for that bug and for the bonus-vs-visits check, not as results.

**Question:** does PPO+RND solve DoorKey-8x8 with the grid-world settings, and does the PPO
baseline (`--int-coef 0`) not?

**Code:** `14c7703` (the saved run arguments contain no later flags).
**Machine:** Windows laptop, RTX 3050 (4 GB), CUDA. Run by Kati.

**Commands** (from the arguments saved in the checkpoints; 488 iterations = 32 envs x 128 steps x 488):

```
uv run python ppo_rnd.py --env-id MiniGrid-DoorKey-8x8-v0 --num-envs 32 --vector-mode sync \
    --update-proportion 1.0 --mg-sticky-prob 0 --seed 1 --total-timesteps 2000000 --exp-name sanity_rnd_det
uv run python ppo_rnd.py --env-id MiniGrid-DoorKey-8x8-v0 --num-envs 32 --vector-mode sync \
    --update-proportion 1.0 --mg-sticky-prob 0 --seed 1 --total-timesteps 2000000 --int-coef 0 --exp-name sanity_ppo_det
```

**Results** (end of run; window = last 10 iterations):

| run | episodes | successes | success rate, last 10% of steps | first success (step) | episode length, last 10% | entropy | SPS |
|---|---|---|---|---|---|---|---|
| sanity_rnd_det | 5,844 | 3,115 | 0.994 | 179,040 | 70.8 | 0.685 | 680 |
| sanity_ppo_det | 3,110 | 18 | 0.009 | 30,528 | 638.4 | 1.940 | 658 |

Both runs visited every reachable cell (share 1.0, both rooms).

Bonus vs. visits (Spearman with 1/sqrt(n): positive = fewer visits, higher bonus; slope of
log bonus vs. log n: negative = the same, -0.5 for 1/sqrt(n)):

| run | cells | Spearman, whole run | Spearman, window | slope, window |
|---|---|---|---|---|
| sanity_rnd_det | all | 0.365 | 0.343 | -0.613 |
| sanity_rnd_det | without the goal cell | 0.300 | 0.270 | -0.046 |
| sanity_ppo_det | all | 0.887 | 0.875 | -0.478 |
| sanity_ppo_det | without the goal cell | 0.875 | 0.875 | -0.478 |

**Observations:**
- RND solves DoorKey-8x8 without sticky actions; the PPO baseline reaches the goal 18 times,
  almost only by chance, and its policy stays close to uniform (entropy ln 7 = 1.946).
- The goal cell keeps a high bonus in both runs (next entry). In the RND run this one cell
  decides the windowed slope (-0.61 with it, -0.05 without it), so the bonus-vs-visits numbers
  of this run are not usable. In the PPO run the bonus follows the visit counts closely
  (slope -0.48, close to the -0.5 of a count-based bonus).

---

## 2026-12-05: finding, the last frame of an episode is scored but never trained on

**Found by:** Kati, in the `.npz` files of `sanity_rnd_det`. Confirmed in the code.

**Data** (`minigrid_cells_*.npz`, raw intrinsic reward per cell):

| run, iteration | goal (6,6): visits | goal: mean bonus | other visited cells: median of the window mean | max |
|---|---|---|---|---|
| sanity_rnd_det, 400 | 21 | 73.3 | 2.44 | 21.7 |
| sanity_rnd_det, 488 | 3,115 | 79.6 (window: 80.9) | 0.39 | 3.2 |
| sanity_ppo_det, 488 | 18 | 84.7 | 1.01 | 11.1 |

The goal's bonus stays at 70-81 over 3,115 visits; every other cell falls.

**Cause:** the bonus of step t is computed on the real next frame; at an episode end that is
`final_obs`, the last frame of the episode. The predictor trains on the rollout observations
`obs[t]`. With same-step autoreset, the observation after an episode end is already the first
frame of the next episode, so the last frame is never a rollout observation and the predictor
never trains on it. The frame with the agent on the goal only occurs as a last frame, so its
bonus never falls.

**Scope:** terminated and truncated episodes, MiniGrid and Atari (same code path). It matters
where the last frame looks like no frame during an episode (DoorKey: agent on the goal; Atari:
possibly the game-over frame, not measured). The reference script doesn't have the bug:
envpool's extra reset step stores the last frame as a rollout observation. The bug came with
the port (same-step autoreset together with scoring `final_obs`).

---

## 2026-12-06: fix, `--rnd-train-on-scored`

**Change:** with `--rnd-train-on-scored` the predictor trains on the frames that were scored
(every step's real next frame, including the last frame of an episode), as in the paper's
Algorithm 1. Default off. Observation statistics are unchanged (still from the rollout
observations). From now on all grid-world runs, and the Atari runs for the report, use the flag.

**Code:** `b45a05e` (fix) plus the RoomChain test fix (uncommitted at the time of the checks).
**Machine:** Windows laptop, RTX 3050 (4 GB), CUDA.

**Test** (`tests/test_rnd_training_frames.py`): two short training runs of `ppo_rnd.py`, same
seed, on RoomChain-v0 with 1 room and a 1-step episode limit, so every scored frame is a last
frame. Mean bonus of the frame with the agent on (2,4), which only occurs as a last frame:

| | iteration 1 | iteration 20 (last 3 iterations) |
|---|---|---|
| `--rnd-train-on-scored` | 548 | 0.0024 |
| default | 548 | 366 |

Passed with the thresholds as written (fall below half of the start, and below half of the
default run). Full test suite: 98 passed.

**Atari unchanged with the flag off:** same method as the 2026-12-05 check (worktree at
`8b26e1d`, the same command in both versions):

```
uv run python ppo_rnd.py --env-id Breakout-v5 --seed 1 --num-envs 8 \
    --num-iterations-obs-norm-init 2 --total-timesteps 10240 --exp-name atari_before|atari_after
uv run python same_scalars.py <run_before> <run_after>
```

Result: identical, all 11 scalars (52 episodes, 10 iterations); `charts/SPS` excluded. The
Atari runs on `8b26e1d` stay as pilots (before the fix).

---

## 2026-12-06: RoomChain-v0 checks and smoke run (N = 2, with the fix)

**Question:** does RoomChain-v0 behave as designed, and does PPO+RND train on it through the
normal training script with the grid-world settings?

**Code:** `b45a05e` plus the RoomChain test fix (uncommitted at the time).
**Machine:** Windows laptop, RTX 3050 (4 GB), CUDA.

**Env checks** (`tests/test_room_chain.py`, 23 passed):
- Shortest path (breadth-first search, sticky actions off): 11 actions in every room with a
  door, 7 in the last room. N = 1: 7; N = 3: 11 + 11 + 7 = 29.
- Maximum N for 6 tiles per room with at most 2 shared: **23** (upper bound in theory: 56).
  Other settings: 4 tiles / 1 shared: 27; 5 / 2: 70; 6 / 0: 3.
- Rooms as RND sees them (N = 6; frames normalised and clipped with `rnd.ObsNormalizer`; for
  each pair of rooms the pose where they differ least): the closest pair differs in 1,110 px
  (early statistics), 1,118 px (frontier and uniform statistics); 1 cell = 144 px. A one-cell
  agent move changes at most 76-92 px. Brightness-only control (tiles 120 instead of 180):
  680 px differ in raw grayscale, 242 px after normalisation with early statistics.

**Command** (20 iterations = 32 envs x 128 steps x 20):

```
uv run python ppo_rnd.py --env-id RoomChain-v0 --mg-num-rooms 2 --num-envs 32 --vector-mode sync \
    --update-proportion 1.0 --rnd-train-on-scored --seed 1 --total-timesteps 81920 --exp-name smoke_roomchain_n2
```

Environment: num_rooms 2, steps_per_room 40 (episode limit 80), 6 tiles per room, at most 2
shared, sticky actions p = 0.25 (default).

**Results:** 1,024 episodes, all ending at the 80-step limit; 0 successes; 12 episodes
reached room 2. Visits: 81,704 in room 1, 216 in room 2 (sum = 81,920 = training steps).
Cells visited: 40 of 51. `losses/fwd_loss` 0.298 → 0.040; entropy 1.946 → 1.933. Windowed
Spearman 0.56 → 0.82, windowed slope -0.45 → -0.23. SPS at the end: 410 (timer includes the
50-iteration warm-up).

**Observations:** the run completes with the RoomChain flags and `--rnd-train-on-scored`; the
statistics are logged and the visit counts add up. After 82k steps the agent rarely gets
through the door, as expected this early. The numbers say nothing yet about learning.

---

## 2026-12-06: DoorKey-8x8 with the fix (`sanity_rnd_det_fix`)

**Question:** does PPO+RND still solve DoorKey-8x8 when the predictor also trains on the last
frame of every episode (`--rnd-train-on-scored`)?

**Code:** `8c1fb9e` (the run started one minute after that commit; the run itself records no
code version). The last frame of an episode is scored (the default; `--rnd-score-reset-frame`
did not exist yet).
**Machine:** Windows laptop, RTX 3050 (4 GB), CUDA. Run by Kati.

**Command** (from the arguments saved in the checkpoint; same as `sanity_rnd_det` plus the flag):

```
uv run python ppo_rnd.py --env-id MiniGrid-DoorKey-8x8-v0 --num-envs 32 --vector-mode sync     --update-proportion 1.0 --mg-sticky-prob 0 --rnd-train-on-scored --seed 1     --total-timesteps 4000000 --exp-name sanity_rnd_det_fix
```

Planned for 4M steps; stopped after iteration 507 (2,076,672 steps). The last checkpoint and
`.npz` are from iteration 500.

**Results** (TensorBoard, up to iteration 507; the two earlier runs for comparison):

| run | episodes | successes | success rate, last 10% of steps | first success (step) | episode length, last 10% | entropy | SPS |
|---|---|---|---|---|---|---|---|
| sanity_rnd_det_fix | 3,232 | 6 | 0.003 | 728,928 | 639.7 | 1.887 | 724 |
| sanity_rnd_det (before the fix) | 5,844 | 3,115 | 0.994 | 179,040 | 70.8 | 0.685 | 680 |
| sanity_ppo_det (`--int-coef 0`) | 3,110 | 18 | 0.009 | 30,528 | 638.4 | 1.940 | 658 |

The 6 successes are at steps 728,928, 856,768, 872,992, 1,474,368, 1,509,280 and 2,003,584.
Every reachable cell was visited (share 1.0, both rooms).

Goal cell (6,6) at iteration 500: 6 visits, mean bonus 56.5; no visit in the last 10
iterations. Other cells in that window: median 1.62, maximum 6.03.

Bonus vs. visits at iteration 500 (sign convention as above):

| cells | Spearman, whole run | Spearman, window | slope, window |
|---|---|---|---|
| all | 0.872 | 0.805 | -0.571 |
| without the goal cell | 0.859 | 0.805 | -0.571 |

**Observations:**
- With the fix, RND does not solve DoorKey-8x8 in 2M steps: 6 successes, about as many as the
  PPO baseline (18), and the policy stays close to uniform (entropy 1.887; ln 7 = 1.946).
- So the 3,115 successes of `sanity_rnd_det` came from the goal frame's bonus, which never fell
  because the predictor never trained on that frame. That run does not show that RND solves
  DoorKey.
- The bonus now follows the visit counts (windowed slope -0.57, close to the -0.5 of a
  count-based bonus), and the goal cell no longer decides the statistics.
- One seed per run. The goal's bonus over only 6 visits says nothing about how fast it falls.

---

## 2026-12-06: audit of the port against the original code, measurements

**Question:** which differences between the port and the original RND code
(openai/random-network-distillation, commit `f75c0f1`) can change what the agent learns?
The differences are listed in the README (section 2, "Differences from the original code").
This entry records the numbers quoted there.

**Code:** `8c1fb9e`. **Machine:** Windows laptop, CPU only. No training; random actions.

**Method and results:**

- *Grayscale order.* 3,000 agent steps of random play per game. For each step, the 84x84 frame
  made as in the port (ALE grayscale of the last two frames, then maximum) and as in the
  original (maximum of the two RGB frames, then OpenCV grayscale). A single frame converts
  identically in both ways (maximum difference 0 in all four games).

  | game | pixels that differ | mean difference (gray levels) | largest difference | frames with a pixel off by more than 10 |
  |---|---|---|---|---|
  | Montezuma's Revenge | 0.03% | 0.0016 | 38 | 241 of 2,995 |
  | Gravitar | 0.01% | 0.0004 | 28 | 111 of 2,995 |
  | Venture | 0.02% | 0.0011 | 22 | 395 of 2,999 |
  | Private Eye | 0.47% | 0.0243 | 30 | 2,629 of 2,999 |

- *Last frame of an episode at game over* (`paper` preset, random play, 6 games each).
  Montezuma's Revenge: in 6 of 6 games the last frame is identical to the frame before it (and
  to 3-4 earlier frames of the episode). Gravitar: identical in 3 of 6; in the other 3 it
  differs from the closest earlier frame of the episode in 28, 35 and 53 of 7,056 pixels.
- *Sticky actions at a reset.* With repeat probability 0.9, 300 frames of RIGHT before
  `reset_game()` and 20 frames of NOOP after it give the same screen as 300 frames of NOOP
  before it (8 seeds, Montezuma's Revenge and Breakout). Control: RIGHT instead of NOOP after
  the reset changes 192 and 96 pixels. So ALE forgets the previous action at a reset, as the
  original's wrapper does.
- *Leaky-ReLU slope in the RND networks, at initialisation* (same weights, 1,000 Montezuma
  frames from random play, normalised with statistics from 2,000 earlier frames):

  | slope | variance of the target features across frames | mean bonus |
  |---|---|---|
  | 0.01 (port default) | 0.206 | 144.6 |
  | 0.2 (original) | 0.256 | 161.9 |

- *Actor head at initialisation* (448 random non-negative inputs, 18 actions): standard
  deviation of the logits 5.1e-5 (port default) vs. 7.1e-3 (original head); gradient of one
  action's log-probability with respect to the head's input 1.1e-6 vs. 1.5e-4, about 140 times
  smaller.
- *Observation statistics on the goal cell (DoorKey).* In the checkpoints of `sanity_rnd_det`
  and `sanity_rnd_det_fix` the variance of the goal cell's pixels is 1e-6 (a floor cell:
  32-40), because the frame with the agent on the goal is never a rollout observation.

**Observations:** the measurements at initialisation don't show what the slope and the actor
head change during training; the last-frame numbers come from a random policy. Both need
training runs to settle (planned: a short A/B for the actor head).
