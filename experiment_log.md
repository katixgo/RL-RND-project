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

---

## 2026-12-06: RoomChain with 1, 3 and 4 rooms and with sticky actions (`scale_*`)

Entry written on 2026-12-13 from the run files; the runs were not logged when they were made.

**Question** (inferred from the settings, not written down at the time): how does the report
configuration behave with more or fewer rooms than 2, and with sticky actions?

**Code:** not recorded in the run files. Inferred from the start times and the commit times:
`scale_s08_n2_rnd` and `scale_s25_n2_rnd` started at 14:31, when the last commit was `fc88db0`
(14:24); `198b4ba` was committed at 15:18, while they ran. `scale_n1_ppo` (15:44),
`scale_n3_rnd` (16:16) and `scale_n4_rnd` (18:18) started after `198b4ba`. The code is the same
in `a96c4c7`, `fc88db0` and `198b4ba` (they differ only in `README.md` and
`experiment_log.md`). Uncommitted changes at the start: not recorded.
**Machine:** not recorded in the run files; the run folders are on the Windows laptop
(RTX 3050). Run by Kati. The runs overlapped in time (see the table), so `charts/SPS` is not
comparable between them.

**Commands** (rebuilt from the hyperparameters stored in TensorBoard: every value that differs
from the default; the order of the flags is not recorded):

```
uv run python ppo_rnd.py --env-id RoomChain-v0 --mg-num-rooms <N> --num-envs 32 --vector-mode sync \
    --update-proportion 1.0 --mg-sticky-prob <p> --seed 1 --original-code \
    --stop-after-iterations 1220 --exp-name <name>
```

| `<name>` | `<N>` | `<p>` | further flag | started | last logged |
|---|---|---|---|---|---|
| `scale_s08_n2_rnd` | 2 | 0.08 | | 14:31 | 16:02 |
| `scale_s25_n2_rnd` | 2 | 0.25 | | 14:31 | 16:02 |
| `scale_n1_ppo` | 1 | 0 | `--int-coef 0` | 15:44 | 18:25 |
| `scale_n3_rnd` | 3 | 0 | | 16:16 | 18:18 |
| `scale_n4_rnd` | 4 | 0 | | 18:18 | 19:45 |

The stored environment settings are the same in all five apart from the rooms and the sticky
probability: 40 steps per room, 6 tiles per room, at most 2 shared.

**Not in the files:** the two sticky runs have `--stop-after-iterations 1220` stored but end
after 754 and 762 iterations; their last checkpoint and `.npz` are from iteration 750. Kati
stopped them by hand at about 3M steps. The files show only that they ended early, not why.

**Results** (TensorBoard, whole run; 1,220 iterations = 4,997,120 steps):

| run | method | rooms | sticky | steps (iterations) | success rate, last 10% of steps | furthest room reached | solved at | above 90% to the end from | entropy first | entropy last |
|---|---|---|---|---|---|---|---|---|---|---|
| `scale_n1_ppo` | PPO | 1 | 0 | 4,997,120 (1,220) | 1.000 | 1 of 1 | 0.1M | 2.0M | 1.937 | 0.178 |
| `scale_s08_n2_rnd` | RND | 2 | 0.08 | 3,088,384 (754) | 0.999 | 2 of 2 | 1.4M | 1.4M | 1.943 | 0.876 |
| `scale_s25_n2_rnd` | RND | 2 | 0.25 | 3,121,152 (762) | 0.997 | 2 of 2 | 1.6M | 1.6M | 1.942 | 0.705 |
| `scale_n3_rnd` | RND | 3 | 0 | 4,997,120 (1,220) | 0.982 | 3 of 3 | 1.0M | 4.6M | 1.943 | 0.843 |
| `scale_n4_rnd` | RND | 4 | 0 | 4,997,120 (1,220) | 0.965 | 4 of 4 | 1.3M | 4.6M | 1.940 | 0.740 |

"Solved at" is the start of the first window of 100,000 steps in which more than 90% of the
episodes reach the goal, so it is exact to 100,000 steps. "Above 90% to the end from" is the
start of the first window from which every later window is above 90%. ln 7 = 1.946 is the
entropy of a uniform policy.

| run | episodes | successes | first success (step) | mean episode length, last 10% (shortest path) | cells reached | scored frames per room (newest `.npz`) |
|---|---|---|---|---|---|---|
| `scale_n1_ppo` | 656,462 | 653,077 | 2,432 | 7.3 (7) | 25 of 25 | 100% |
| `scale_s08_n2_rnd` | 83,617 | 66,222 | 71,680 | 25.9 (18) | 51 of 51 | 77.2%, 22.8% (iteration 750) |
| `scale_s25_n2_rnd` | 66,899 | 47,836 | 73,888 | 31.7 (18) | 51 of 51 | 82.5%, 17.5% (iteration 750) |
| `scale_n3_rnd` | 95,757 | 82,173 | 789,344 | 40.4 (29) | 77 of 77 | 50.8%, 32.4%, 16.8% |
| `scale_n4_rnd` | 77,601 | 69,023 | 1,115,360 | 55.5 (40) | 103 of 103 | 38.0%, 27.1%, 22.7%, 12.2% |

**Unusual:**

- `scale_n3_rnd` loses the solution for about 0.8M steps and finds it again. Success rate and
  mean entropy per 100,000-step window:

  | window starts at | 3.7M | 3.8M | 3.9M | 4.0M | 4.1M | 4.2M | 4.3M | 4.4M | 4.5M | 4.6M |
  |---|---|---|---|---|---|---|---|---|---|---|
  | success rate | 1.00 | 0.82 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.89 | 1.00 |
  | entropy | 0.95 | 1.31 | 1.83 | 1.94 | 1.94 | 1.94 | 1.94 | 1.92 | 1.29 | 0.78 |

  The policy goes back to uniform. In the 10 iterations before iteration 1,000 (4.10M steps)
  99.6% of the scored frames are in room 1; before iteration 950 (3.89M) the shares were 32%,
  50% and 18% for rooms 1 to 3, and before iteration 1,150 (4.71M) they are 37%, 40% and 23%
  again. The cause is not examined.
- `scale_n4_rnd` has two shorter dips: 0.86 in the window from 2.3M and 0.65 in the window
  from 4.5M (mean entropy 1.01 and 1.42). Each lasts one window.
- `scale_n1_ppo` has one dip: 0.88 in the window from 1.9M. The lowest entropy of the run,
  0.018, is at step 1,929,216, inside that window.

**Observations:**
- PPO alone solves the 1-room task: the goal is 7 actions from the start, random actions find
  it (first success at step 2,432), and the success rate is above 90% from the second window
  on. So the baseline fails only once a door is in the way (2 rooms: `pilot2_chain_n2_ppo`).
- RND solves 3 and 4 rooms with seed 1, at 1.0M and 1.3M steps. That is about as early as
  with 2 rooms (1.2M, `pilot2_chain_n2_rnd`). One seed each, and for 3 rooms the seeds range from 1.0M to
  3.2M (entry of 2026-12-13), so these runs show no trend over the number of rooms.
- With sticky actions the 2-room task is solved at 1.4M (p = 0.08) and 1.6M (p = 0.25) steps,
  against 1.2M without. One seed each; the difference is smaller than the spread between
  seeds for 3 rooms.
- A solved task can be lost again. The success rate in the last 10% of steps does not show
  this; the "above 90% to the end from" column does.

---

## 2026-12-13: RoomChain N = 3, RND and PPO, seeds 1 to 3 (`report_chain_n3_*`)

**Question:** does the 3-room result hold over three seeds: RND solves the chain, PPO does not?
RND seed 1 is `scale_n3_rnd` (entry above), which has the same settings.

**Code:** not recorded in the run files. The last commit was `198b4ba` (2026-12-06; there is
no later commit). Uncommitted changes at the start: not recorded; the working tree was clean
when checked at 17:51.
**Machine:** not recorded in the run files; Windows laptop (RTX 3050). Run by Kati in two
terminals at the same time, RND in one and PPO in the other.

**Commands** (as stored in TensorBoard):

```
# RND, seeds 2 and 3
uv run python ppo_rnd.py --env-id RoomChain-v0 --mg-num-rooms 3 --num-envs 32 --vector-mode sync \
    --update-proportion 1.0 --mg-sticky-prob 0 --original-code --seed <s> \
    --stop-after-iterations 1220 --exp-name report_chain_n3_rnd
# PPO baseline, seeds 1, 2 and 3
uv run python ppo_rnd.py --env-id RoomChain-v0 --mg-num-rooms 3 --num-envs 32 --vector-mode sync \
    --update-proportion 1.0 --mg-sticky-prob 0 --original-code --int-coef 0 --seed <s> \
    --stop-after-iterations 1220 --exp-name report_chain_n3_ppo
```

**Results** (TensorBoard, whole run; all runs have ended; measures as defined in the entry above):

| run | seed | status | started, last logged | steps (iterations) | success rate, last 10% of steps | furthest room reached | solved at | above 90% to the end from | entropy first | entropy last |
|---|---|---|---|---|---|---|---|---|---|---|
| RND `scale_n3_rnd` | 1 | finished (6 Dec) | 16:16, 18:18 | 4,997,120 (1,220) | 0.982 | 3 of 3 | 1.0M | 4.6M | 1.943 | 0.843 |
| RND `report_chain_n3_rnd` | 2 | finished | 12:18, 14:35 | 4,997,120 (1,220) | 1.000 | 3 of 3 | 1.3M | 1.3M | 1.944 | 0.850 |
| RND `report_chain_n3_rnd` | 3 | finished | 14:35, 17:36 | 4,997,120 (1,220) | 0.999 | 3 of 3 | 3.2M | 3.2M | 1.941 | 0.649 |
| PPO `report_chain_n3_ppo` | 1 | finished | 12:18, 14:32 | 4,997,120 (1,220) | 0.000 | 2 of 3 | not solved | – | 1.946 | 1.946 |
| PPO `report_chain_n3_ppo` | 2 | finished | 14:33, 17:32 | 4,997,120 (1,220) | 0.000 | 2 of 3 | not solved | – | 1.946 | 1.946 |
| PPO `report_chain_n3_ppo` | 3 | finished | 17:32, 19:21 | 4,997,120 (1,220) | 0.000 | 3 of 3 | not solved | – | 1.945 | 1.946 |

| run | seed | episodes | successes | first success (step) | mean episode length, last 10% (shortest path 29) | cells reached | scored frames in rooms 1, 2, 3 |
|---|---|---|---|---|---|---|---|
| RND | 2 | 110,330 | 99,834 | 1,153,376 | 37.8 | 77 of 77 | 52.6%, 29.5%, 17.9% |
| RND | 3 | 71,043 | 44,677 | 2,612,800 | 37.4 | 77 of 77 | 71.7%, 19.5%, 8.8% |
| PPO | 1 | 41,632 | 0 | none | 120.0 (the limit) | 52 of 77 | 4,978,496; 18,624; 0 |
| PPO | 2 | 41,632 | 0 | none | 120.0 (the limit) | 51 of 77 | 4,979,501; 17,619; 0 |
| PPO | 3 | 41,632 | 0 | none | 120.0 (the limit) | 54 of 77 | 4,979,368; 17,728; 24 |

The PPO runs reach room 2 in 1.5% (seed 1), 1.4% (seed 2) and 1.5% (seed 3) of their episodes.
Seeds 1 and 2 never enter room 3. Seed 3 enters it in 1 of its 41,632 episodes (the episode
ending at step 686,080; 24 scored frames in room 3) and does not reach the goal.

**Unusual:** PPO seed 3 ran alone after 17:36 and took 1 h 49 min. From 17:53 to at least 18:04
it ran at about 20 s per iteration instead of about 5 s (seen while it ran: the laptop was on
battery, and the run files were being read for this log until 18:00). It was not stopped or
resumed: one TensorBoard file, `resume` = None, all 1,220 iterations logged.

**Also on this day, stopped runs (not results):** `report_chain_n2_rnd` and
`report_chain_n2_ppo`, seed 2, with the 2-room commands of `pilot2_chain_n2_*`
(`--stop-after-iterations 732`). Both ran from 12:11 to 12:16 and end after 36 iterations
(147,456 steps); there is no checkpoint and no `.npz`, only the TensorBoard folder. They were
stopped by hand when the plan changed to 3 rooms; the files show only that they ended early.
RND: 1 success in 1,883 episodes (step 86,432); PPO: 0 in 1,824. In the RND run the last
episode has a success value but no length and room value (the run ended between two writes).

**Observations:**
- RND solves the 3-room chain in 3 of 3 seeds, at 1.0M, 1.3M and 3.2M steps. Seed 3 has its
  first success only at 2.61M steps. The time until RND starts to learn differs by a factor of
  three between seeds, so the report should give the range, and a budget of 3M steps would
  have counted seed 3 as not solved.
- Seed 1 lost the solution between 3.8M and 4.6M steps (entry above); seeds 2 and 3 stay above
  90% once solved.
- PPO has no success in 3 of 3 seeds (124,896 episodes together) and a uniform policy from
  start to end (entropy 1.945 to 1.946; ln 7 = 1.946). Room 3 is entered once in these 124,896
  episodes (15M steps), and the goal never.

---

## 2026-12-13: Montezuma's Revenge, RND and PPO, seeds 1 to 3 (`report_rnd`, `report_ppo`)

Entry written on 2026-12-14 from the run files (folder `atari_report` next to the repo, copied
into `runs/` and `checkpoints/`). The runs were made on Renku and were not logged at the time.

**Question:** does the port with the report configuration behave on Montezuma's Revenge as the
paper describes: RND finds more rooms and more reward than the PPO baseline?

**Code:** not recorded in the run files. The stored arguments contain `--original-code`, which
exists from `a96c4c7` on (`a96c4c7`, `fc88db0` and `198b4ba` contain the same code). Which
commit the clone on Renku had, and whether it had uncommitted changes: not recorded.
**Machine:** a Renku session (Linux; the log files say `device: cuda`). GPU type and session
size: not recorded. The log files start with `nohup`. Per seed, the RND run and the PPO run
ran at the same time; the seeds ran one after another.

**Commands** (rebuilt from the hyperparameters stored in TensorBoard: every value that differs
from the default; the command line itself is not stored):

```
# RND, seeds 1, 2 and 3
uv run python ppo_rnd.py --env-id MontezumaRevenge-v5 --num-envs 32 --update-proportion 1.0 \
    --original-code --seed <s> --stop-after-iterations 5000 --exp-name report_rnd
# PPO baseline, seeds 1, 2 and 3
uv run python ppo_rnd.py --env-id MontezumaRevenge-v5 --num-envs 32 --update-proportion 1.0 \
    --original-code --int-coef 0 --seed <s> --stop-after-iterations 5000 --exp-name report_ppo
```

Environment as stored (`--env-preset paper`, `--vector-mode async`, both defaults):
`episodic_life=False, max_episode_steps=4500, noop_max=0, fire_reset=False, stack_padding=zeros,
frame_skip=4, stack_num=4, img_size=84, repeat_action_probability=0.25, full_action_space=False`.

**Length:** 5,000 iterations = 20,480,000 agent steps per run (81.9M frames with frame skip 4).
The paper runs most of its experiments for 1.97 billion frames (30,000 iterations with 128
envs), so these runs have about 4% of that length.

**Results** (TensorBoard, whole run; times on the laptop clock, CET; all six runs finished and
have one TensorBoard file and `resume` = None):

| run | seed | started, last logged | steps (iterations) | episodes | mean episodic return, last 25% of steps | highest return of one episode | rooms found | most rooms in one episode | entropy first | entropy last |
|---|---|---|---|---|---|---|---|---|---|---|
| RND `report_rnd` | 1 | 13 Dec 17:39, 20:09 | 20,480,000 (5,000) | 16,372 | 2,556 | 2,900 | 9 | 7 | 2.885 | 2.197 |
| RND `report_rnd` | 2 | 13 Dec 20:09, 22:37 | 20,480,000 (5,000) | 25,491 | 1,383 | 2,600 | 14 | 9 | 2.884 | 2.436 |
| RND `report_rnd` | 3 | 13 Dec 22:37, 14 Dec 01:00 | 20,480,000 (5,000) | 23,026 | 3,217 | 6,600 | 12 | 10 | 2.885 | 2.105 |
| PPO `report_ppo` | 1 | 13 Dec 17:39, 20:10 | 20,480,000 (5,000) | 33,870 | 346 | 500 | 5 | 4 | 2.888 | 2.819 |
| PPO `report_ppo` | 2 | 13 Dec 20:10, 22:42 | 20,480,000 (5,000) | 33,688 | 209 | 2,500 | 6 | 5 | 2.888 | 2.586 |
| PPO `report_ppo` | 3 | 13 Dec 22:42, 14 Dec 01:08 | 20,480,000 (5,000) | 38,698 | 178 | 400 | 3 | 2 | 2.888 | 2.497 |

- **Mean of 3 seeds:** return over the last 25% of steps 2,385 for RND and 245 for PPO; rooms
  found 11.7 for RND and 4.7 for PPO.
- "Last 25% of steps" = the episodes that ended after step 15,360,000. "Rooms found" = the last
  value of `charts/total_rooms`; it equals the number of rooms in the checkpoint's `all_rooms`.
- A uniform policy over the 18 actions has entropy ln 18 = 2.890.
- Speed: 2,210 to 2,280 steps per second on average, with two runs at a time; 2.4 to 2.5 hours
  per run.

Mean episodic return per quarter of the run (episodes that ended in steps 0 to 5.12M, to
10.24M, to 15.36M, to 20.48M):

| run | seed | quarter 1 | quarter 2 | quarter 3 | quarter 4 |
|---|---|---|---|---|---|
| RND | 1 | 36 | 1,125 | 2,390 | 2,556 |
| RND | 2 | 63 | 677 | 1,306 | 1,383 |
| RND | 3 | 0.5 | 299 | 508 | 3,217 |
| PPO | 1 | 0.2 | 0.1 | 1.0 | 346 |
| PPO | 2 | 0.2 | 0.3 | 0.7 | 209 |
| PPO | 3 | 0.2 | 0.4 | 0.4 | 178 |

**Not in the files:** the commit and any uncommitted change, the GPU and the session size, the
command line, and why 5,000 iterations were chosen.

**Unusual:**
- All three PPO runs have a return near 0 for the first three quarters and rise only in the
  last one. So the PPO result depends strongly on where the run ends.
- The highest return of PPO seed 2 is 2,500 (at step 19,730,496); the median return of its
  last quarter is 400. PPO seed 3 finds only 3 rooms, and the median return of its last
  quarter is 0.
- RND seed 3 is slow for three quarters (508 in quarter 3) and then jumps to 3,217; its best
  episode has 6,600. RND seed 2 finds the most rooms (14) but has the lowest RND return.

**Observations:**
- In return and in rooms found, every RND seed is above every PPO seed: the lowest RND return
  is 1,383 and the highest PPO return 346; RND finds 9 to 14 rooms, PPO 3 to 6.
- The seeds differ a lot (RND: 1,383 to 3,217), and there are three of them. The poster plot
  shows the mean and its standard error for this reason.
- The runs are short (about 4% of the paper's 1.97 billion frames). They show that the port
  behaves in the direction the paper describes; they do not reproduce the paper's final scores.
- Poster outputs, written by `plot_poster.py`: `results/poster_montezuma_se.png` and
  `results/montezuma_results.md`.

---

## 2026-12-14: RoomChain N = 3, seeds 4 and 5 (`report_chain_n3_*`), and the result over 5 seeds

**Question:** do two more seeds per method confirm the 3-seed result of 2026-12-13: RND solves
the 3-room chain, PPO does not?

**Code:** not recorded in the run files. The stored arguments are the same as in the runs of
2026-12-13 except for the seed. Which commit the clone on Renku had, and whether it had
uncommitted changes: not recorded.
**Machine:** a Renku session (Linux; the log files say `device: cuda`). GPU type and session
size: not recorded. Run folders: `chain_seeds45_rnd` and `chain_seeds45_ppo` next to the repo,
copied into `runs/` and `checkpoints/`. The two RND runs ran one after the other, the two PPO
runs at the same time.

**Commands** (rebuilt from the hyperparameters stored in TensorBoard; the same as on
2026-12-13):

```
# RND, seeds 4 and 5
uv run python ppo_rnd.py --env-id RoomChain-v0 --mg-num-rooms 3 --num-envs 32 --vector-mode sync \
    --update-proportion 1.0 --mg-sticky-prob 0 --original-code --seed <s> \
    --stop-after-iterations 1220 --exp-name report_chain_n3_rnd
# PPO baseline, seeds 4 and 5
uv run python ppo_rnd.py --env-id RoomChain-v0 --mg-num-rooms 3 --num-envs 32 --vector-mode sync \
    --update-proportion 1.0 --mg-sticky-prob 0 --original-code --int-coef 0 --seed <s> \
    --stop-after-iterations 1220 --exp-name report_chain_n3_ppo
```

**Results** (TensorBoard, whole run; times on the laptop clock, CET; measures as defined in the
entry of 2026-12-06 on the `scale_*` runs; all four runs finished and have one TensorBoard
file and `resume` = None):

| run | seed | started, last logged | steps (iterations) | success rate, last 10% of steps | furthest room reached | solved at | above 90% to the end from | entropy first | entropy last |
|---|---|---|---|---|---|---|---|---|---|
| RND `report_chain_n3_rnd` | 4 | 07:05, 08:02 | 4,997,120 (1,220) | 0.997 | 3 of 3 | 2.0M | 2.0M | 1.945 | 0.815 |
| RND `report_chain_n3_rnd` | 5 | 08:02, 08:56 | 4,997,120 (1,220) | 0.999 | 3 of 3 | 1.9M | 3.0M | 1.940 | 0.846 |
| PPO `report_chain_n3_ppo` | 4 | 10:46, 11:45 | 4,997,120 (1,220) | 0.000 | 2 of 3 | not solved | – | 1.946 | 1.946 |
| PPO `report_chain_n3_ppo` | 5 | 10:46, 11:45 | 4,997,120 (1,220) | 0.000 | 2 of 3 | not solved | – | 1.946 | 1.946 |

| run | seed | episodes | successes | first success (step) | mean episode length, last 10% (shortest path 29) | cells reached | scored frames in rooms 1, 2, 3 |
|---|---|---|---|---|---|---|---|
| RND | 4 | 95,944 | 79,378 | 1,315,456 | 37.9 | 77 of 77 | 54.0%, 30.9%, 15.1% |
| RND | 5 | 90,689 | 75,272 | 862,176 | 40.2 | 77 of 77 | 55.4%, 26.1%, 18.5% |
| PPO | 4 | 41,632 | 0 | none | 120.0 (the limit) | 52 of 77 | 4,980,425; 16,695; 0 |
| PPO | 5 | 41,632 | 0 | none | 120.0 (the limit) | 51 of 77 | 4,978,111; 19,009; 0 |

The PPO runs reach room 2 in 1.4% (seed 4) and 1.5% (seed 5) of their episodes and never enter
room 3. Speed at the end: 1,420 to 1,530 steps per second (laptop runs: 460 to 770).

**Unusual:** RND seed 5 has its first success at 0.86M steps but passes 90% only at 1.9M, and
it has one window below 90% afterwards (0.89 at 2.9M steps). Nothing else.

**All five seeds** (seeds 1 to 3: entries of 2026-12-06 and 2026-12-13; RND seed 1 is
`scale_n3_rnd`):

| | seed 1 | seed 2 | seed 3 | seed 4 | seed 5 |
|---|---|---|---|---|---|
| RND, solved at | 1.0M | 1.3M | 3.2M | 2.0M | 1.9M |
| RND, success rate in the last 10% of steps | 0.982 | 1.000 | 0.999 | 0.997 | 0.999 |
| PPO, successes | 0 | 0 | 0 | 0 | 0 |
| PPO, furthest room reached | 2 | 2 | 3 | 2 | 2 |

Share of episodes in the last 10% of steps, mean of 5 seeds (`results/chain_n3_reach.md`):

| | reached room 2 | reached room 3 | reached the goal |
|---|---|---|---|
| RND | 99.9% | 99.6% | 99.6% |
| PPO | 1.4% | 0.0% | 0.0% |

**Observations:**
- RND solves the 3-room chain in 5 of 5 seeds, between 1.0M and 3.2M steps. Seed 1 lost the
  solution from 3.8M to 4.6M steps and found it again (entry of 2026-12-06).
- PPO has no success in 5 of 5 seeds: 0 of 208,160 episodes. It reaches room 2 in about 1.4%
  of its episodes, and room 3 in one episode (seed 3). Its policy stays uniform.
- The two Renku seeds behave as the three laptop seeds do.

**Poster outputs** (2026-12-14), all written by `plot_poster.py` from the run folders in
`runs/`:
- `results/poster_montezuma_se.png` (3 seeds) and `results/poster_chain_n3_se_5seeds.png`
  (5 seeds): training is split into 40 equal step intervals; per seed, the values of all
  episodes that end in an interval are averaged; the line is the mean over the seeds and the
  band is the mean plus and minus the standard error (sample standard deviation with n − 1,
  divided by √n).
- `results/poster_chain_n3.png`: the same RoomChain runs with one thin line per seed
  (100,000-step windows).
- `results/montezuma_results.md`, `results/chain_n3_reach.md`; all RoomChain runs are in
  `results/chain_results.md`.
- Check against the numbers on the poster: Montezuma 2,385 and 245, rooms 11.7 and 4.7;
  RoomChain 99.9% / 99.6% / 99.6% and 1.4% / 0.0% / 0.0%; PPO 0 successes in 208,160 episodes.
  All agree. The two `_se` plots were compared with the poster's plots by eye only.
