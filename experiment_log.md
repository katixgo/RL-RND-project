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

---

## 2026-12-06: full test suite and Atari check after adding `--original-code`

**Question:** do the tests of the whole training loop pass, and does the Atari path with all
new flags off still train exactly as at commit `8b26e1d`?

**Code:** `a96c4c7`, no uncommitted change.
**Machine:** Windows laptop, RTX 3050 (4 GB), CUDA.

**Test suite** (`uv run pytest`): 120 passed in 2 min 15 s, including the 7 tests marked
`slow` that start short training runs. `tests/test_rnd_scored_frames.py` ran for the first
time and passed unchanged in all 5 flag combinations (default, `--rnd-train-on-scored`,
`--rnd-score-reset-frame`, both, `--original-code`). It confirms through the training loop:
with `--rnd-score-reset-frame` the scored frame at an episode end is the new episode's first
frame and is counted at the start cell; with `--rnd-train-on-scored` the predictor trains on
exactly the scored frames; with `--original-code` both hold.

**Atari check:** same method as on 2026-12-05 (worktree at `8b26e1d`, the same command in
both versions):

```
uv run python ppo_rnd.py --env-id Breakout-v5 --seed 1 --num-envs 8     --num-iterations-obs-norm-init 2 --total-timesteps 10240 --exp-name flagsoff_before|flagsoff_after
uv run python same_scalars.py <run_before> <run_after>
```

Result: identical, all 11 scalars (52 episodes, 10 iterations); `charts/SPS` excluded. So
with all new flags off the Atari pilots on `8b26e1d` are still reproduced.

---

## 2026-12-06: RoomChain N = 2 with the report configuration, and the actor-head A/B

**Questions:**
1. Does PPO+RND solve the 2-room chain with the report configuration (`--original-code`)?
2. Does the actor head change how fast the policy leaves the uniform policy? Compared over the
   first 1M steps: the original head (run a) against the CleanRL head (run b), all else equal.

**Code:** `a96c4c7`. Run a started with no uncommitted change; when run b started, only
`experiment_log.md` was changed (no code).
**Machine:** Windows laptop, RTX 3050 (4 GB), CUDA. Started by Claude, one run after the other.

**Commands:**

```
# a: report configuration, 732 iterations = 2,998,272 steps (51 min)
uv run python ppo_rnd.py --env-id RoomChain-v0 --mg-num-rooms 2 --num-envs 32 --vector-mode sync \
    --update-proportion 1.0 --mg-sticky-prob 0 --seed 1 --original-code \
    --stop-after-iterations 732 --exp-name pilot2_chain_n2_rnd
# b: the same without the original actor head, 244 iterations = 999,424 steps (17 min)
uv run python ppo_rnd.py --env-id RoomChain-v0 --mg-num-rooms 2 --num-envs 32 --vector-mode sync \
    --update-proportion 1.0 --mg-sticky-prob 0 --seed 1 --rnd-score-reset-frame --rnd-train-on-scored \
    --rnd-leaky-slope 0.2 --stop-after-iterations 244 --exp-name ab_head_cleanrl_chain
```

The arguments saved in the checkpoints confirm the settings: a has the reset-frame rule,
training on the scored frames, the original actor head and slope 0.2; b differs only in the
actor head. Both exited with code 0. Environment: 2 rooms, episode limit 80, shortest path
11 + 7 = 18 actions, sticky actions off.

**Run a, whole run** (TensorBoard; `minigrid_cells_000732.npz`):

| steps | episodes | success rate | reached room 2 | mean entropy |
|---|---|---|---|---|
| 0 - 0.25M | 3,104 | 0.001 | 0.012 | 1.914 |
| 0.25M - 0.5M | 3,136 | 0.001 | 0.013 | 1.925 |
| 0.5M - 0.75M | 3,113 | 0.002 | 0.025 | 1.906 |
| 0.75M - 1M | 3,129 | 0.002 | 0.025 | 1.909 |
| 1M - 1.25M | 3,715 | 0.315 | 0.402 | 1.648 |
| 1.25M - 1.5M | 9,931 | 0.995 | 1.000 | 0.638 |
| 1.5M - 1.75M | 11,351 | 0.999 | 1.000 | 0.527 |
| 1.75M - 2M | 10,804 | 0.998 | 1.000 | 0.698 |
| 2M - 2.25M | 11,069 | 0.999 | 1.000 | 0.669 |
| 2.25M - 2.5M | 10,005 | 0.961 | 0.997 | 0.760 |
| 2.5M - 2.75M | 12,215 | 0.999 | 1.000 | 0.422 |
| 2.75M - 3M | 11,664 | 1.000 | 1.000 | 0.573 |

93,236 episodes, 77,723 successes; first success at step 71,648. Last 10% of steps: success
rate 1.000, mean episode length 21.2. Entropy stays below 1.896 from iteration 261
(step 1,069,056) to the end; last value 0.697, minimum 0.340. All 51 cells reached. Scored
frames: 2,292,932 in room 1, 705,340 in room 2 (sum = 2,998,272 = training steps).
`losses/fwd_loss` 0.332 → 2.3e-6. Bonus vs. visits at the end: Spearman 0.953 over the whole
run, 0.501 in the window, windowed slope -3.18. SPS at the end: 988.

**Comparison a vs. b, first 999,424 steps** (244 iterations each):

| | a: original head | b: CleanRL head |
|---|---|---|
| entropy, first iteration below ln 7 - 0.05 = 1.896 | iteration 20 (step 81,920) | iteration 86 (step 352,256) |
| iterations below 1.896 | 27 of 244, in 10 short dips | 118 of 244 |
| entropy below 1.896 until the end of the window from | not within the window (iteration 261, step 1,069,056) | iteration 184 (step 753,664) |
| lowest entropy | 1.839 | 0.698 |
| entropy at the end of the window | 1.919 | 0.732 |
| mean entropy, first 100k steps | 1.909 | 1.938 |
| episodes | 12,480 | 14,105 |
| successes | 16 (0.0013) | 2,880 (0.204) |
| first success (step) | 71,648 | 317,120 |
| success rate, last 10% of the window | 0.002 | 0.934 |
| episodes that reached room 2 | 235 (0.019) | 3,452 (0.245) |
| scored frames in room 2 | 0.5% (iteration 250) | 5.0% (iteration 244) |

Success rate per 100k steps:

| steps | a | b |
|---|---|---|
| 0 - 500k (each 100k window) | 0.001 - 0.002 | 0.000 - 0.002 |
| 500k - 600k | 0.001 | 0.002 |
| 600k - 700k | 0.002 | 0.004 |
| 700k - 800k | 0.001 | 0.019 |
| 800k - 900k | 0.002 | 0.185 |
| 900k - 1M | 0.002 | 0.935 |

**Observations:**
- Question 1: with the report configuration RND solves the 2-room chain. The success rate goes
  from 0.002 to 0.995 between 1M and 1.5M steps and stays there, with one dip to 0.961
  (2.25M - 2.5M). The PPO baseline for this is `pilot2_chain_n2_ppo` (next entry).
- Question 2: the two measures point in opposite directions. By the agreed measure (first
  iteration below 1.896) the original head is earlier (iteration 20 vs. 86), and its entropy is
  lower in the first 100k steps (1.909 vs. 1.938). This fits the larger gradient through the
  original head at initialisation (audit entry). But these are dips of 1 to 7 iterations, and
  the entropy goes back above 1.896 each time. The lasting drop and the successes come earlier
  with the CleanRL head: iteration 184 vs. 261, about 315k steps apart. Within the first 1M
  steps b solves the task and a does not yet.
- So "first iteration below 1.896" does not measure when learning starts here; "below until
  the end from" does.
- One seed per head. The runs don't show whether the 315k steps come from the head or from
  chance; that needs more seeds. They do show that the original head does not prevent
  learning, and that it does not speed it up in this run.
- In run a the windowed slope is -3.18 at the end, far from the -0.5 of a count-based bonus.
  Not examined. A guess: once the policy walks the same path every episode, the cells off
  the path get very few visits in a window.

---

## 2026-12-06: RoomChain N = 2, PPO baseline for the report configuration (`pilot2_chain_n2_ppo`)

**Question:** does PPO without the intrinsic reward solve the 2-room chain that RND solves in
`pilot2_chain_n2_rnd` (previous entry)?

**Code:** `a96c4c7`; uncommitted at the start: `experiment_log.md` only (no code).
**Machine:** Windows laptop, RTX 3050 (4 GB), CUDA. Started by Claude after runs a and b.

**Command** (732 iterations = 2,998,272 steps, 48 min, exit code 0):

```
uv run python ppo_rnd.py --env-id RoomChain-v0 --mg-num-rooms 2 --num-envs 32 --vector-mode sync \
    --update-proportion 1.0 --mg-sticky-prob 0 --seed 1 --original-code --int-coef 0 \
    --stop-after-iterations 732 --exp-name pilot2_chain_n2_ppo
```

Same as `pilot2_chain_n2_rnd` except `--int-coef 0`. The RND networks and the intrinsic value
head are still trained (no `--drop-int-value-loss`); the intrinsic advantage has weight 0.

**Results** (TensorBoard, whole run; `minigrid_cells_000732.npz`):

| | pilot2_chain_n2_ppo | pilot2_chain_n2_rnd |
|---|---|---|
| episodes | 37,472 | 93,236 |
| successes | 0 | 77,723 |
| success rate, last 10% of steps | 0.000 | 1.000 |
| episodes that reached room 2 | 223 (0.006) | 78,720 (0.844) |
| episodes that reached room 2, first 1M steps | 0.006 | 0.019 |
| mean episode length, last 10% of steps | 80.0 (the limit) | 21.2 |
| entropy: first, last, lowest | 1.9445, 1.9459, 1.9417 | 1.9439, 0.697, 0.340 |
| cells reached | 49 of 51 | 51 of 51 |
| scored frames in room 2 | 3,894 (0.13%) | 705,340 (23.5%) |
| SPS at the end | 1,039 | 988 |

In every 250k-step window the PPO run has a success rate of 0 and reaches room 2 in 0.45% to
0.77% of its episodes; the mean entropy is 1.9456 to 1.9459 (ln 7 = 1.9459).

**Observations:**
- PPO alone never reaches the goal in 3M steps, so it never sees a reward, and its policy
  stays uniform for the whole run. It is a random policy here: 0 of 37,472 episodes succeed.
- RND with the same settings solves the task from about 1.07M steps on. Before that it already
  reaches room 2 about three times as often as PPO (0.019 vs. 0.006 of the episodes in the
  first 1M steps) and has 16 successes.
- One seed per run. When RND starts to learn can differ between seeds (see the A/B above).
