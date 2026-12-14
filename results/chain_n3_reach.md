# Share of episodes in the last 10% of training steps, mean of 5 seeds

RoomChain with 3 rooms: share of episodes that reached room 2, room 3 and the goal, over the episodes that ended in the
last 10% of the training steps (4.5M to 5.0M; exactly: after step 4,497,408 of 4,997,120). Five seeds per
method, all with `--original-code`; PPO is the baseline with `--int-coef 0`.

| Method | Seed | Episodes in the last 10% | Reached room 2 | Reached room 3 | Reached the goal |
|---|---|---|---|---|---|
| **PPO** | **mean of 5 seeds** | 20,800 (sum) | **1.4%** | **0.0%** | **0.0%** |
| **RND** | **mean of 5 seeds** | 64,627 (sum) | **99.9%** | **99.6%** | **99.6%** |
| PPO | 1 (`report_chain_n3_ppo`) | 4,160 | 1.2% | 0.0% | 0.0% |
| PPO | 2 (`report_chain_n3_ppo`) | 4,160 | 1.4% | 0.0% | 0.0% |
| PPO | 3 (`report_chain_n3_ppo`) | 4,160 | 1.4% | 0.0% | 0.0% |
| PPO | 4 (`report_chain_n3_ppo`) | 4,160 | 1.6% | 0.0% | 0.0% |
| PPO | 5 (`report_chain_n3_ppo`) | 4,160 | 1.5% | 0.0% | 0.0% |
| RND | 1 (`scale_n3_rnd`) | 12,412 | 99.5% | 98.5% | 98.2% |
| RND | 2 (`report_chain_n3_rnd`) | 13,222 | 100.0% | 100.0% | 100.0% |
| RND | 3 (`report_chain_n3_rnd`) | 13,373 | 100.0% | 99.9% | 99.9% |
| RND | 4 (`report_chain_n3_rnd`) | 13,187 | 100.0% | 99.8% | 99.7% |
| RND | 5 (`report_chain_n3_rnd`) | 12,433 | 100.0% | 100.0% | 99.9% |

- **Reached room 2 / room 3:** the furthest room of the episode is at least 2 / at least 3. The goal is in room 3, so every
  episode that reached the goal also reached room 3.
- **Mean of 5 seeds:** the mean of the five per-seed shares (each seed counts the same).
- An episode ends at the goal or after 120 steps. PPO never reaches the goal, so all its episodes last 120 steps and
  it has fewer episodes than RND in the same number of steps.
- **Whole runs:** PPO reaches the goal in 0 of its 208,160 episodes, RND in 381,334 of 463,763.
- Values are read from the TensorBoard files in `runs/` by `plot_poster.py`. Run details: `experiment_log.md`.
