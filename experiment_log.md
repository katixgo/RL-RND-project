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
