# Montezuma's Revenge: return and rooms found, mean of 3 seeds

`MontezumaRevenge-v5`, RND and the PPO baseline (`--int-coef 0`), both with `--original-code`, 32 envs, 20,480,000 agent steps
per run (5,000 iterations; with frame skip 4 that is 81.9M frames). These are short runs, not a reproduction
of the paper's final scores.

| Method | Seed | Episodes in the last 25% | Mean episodic return, last 25% of steps | Rooms found |
|---|---|---|---|---|
| **RND** | **mean of 3 seeds** | 9,521 (sum) | **2,385** | **11.7** |
| **PPO** | **mean of 3 seeds** | 22,576 (sum) | **245** | **4.7** |
| RND | 1 (`report_rnd`) | 2,700 | 2,556 | 9 |
| RND | 2 (`report_rnd`) | 2,144 | 1,383 | 14 |
| RND | 3 (`report_rnd`) | 4,677 | 3,217 | 12 |
| PPO | 1 (`report_ppo`) | 5,790 | 346 | 5 |
| PPO | 2 (`report_ppo`) | 6,133 | 209 | 6 |
| PPO | 3 (`report_ppo`) | 10,653 | 178 | 3 |

- **Mean episodic return, last 25% of steps:** mean of `charts/episodic_return` over the episodes that ended after step 15,360,000.
  An episode is a whole game (all lives).
- **Rooms found:** last value of `charts/total_rooms`, the number of different rooms the run's agents were in during training.
- **Mean of 3 seeds:** the mean of the three per-seed values (each seed counts the same).
- Values are read from the TensorBoard files in `runs/` by `plot_poster.py`. Run details: `experiment_log.md`.
