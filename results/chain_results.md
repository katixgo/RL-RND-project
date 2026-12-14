# RoomChain runs: results

All RoomChain-v0 runs, state of 2026-12-14: the runs made on the laptop and the four runs of 14 Dec made on Renku (seeds 4 and 5,
copied into `runs/`). Every value is read from the run's own files: the settings from
the hyperparameters stored in TensorBoard, the results from the TensorBoard scalars. Details and commands are in
`experiment_log.md`. One seed per row; all runs use 32 envs, `--vector-mode sync` and `--update-proportion 1.0`.

| Run | Started | Method | Configuration | Rooms | Seed | Sticky prob. | Steps | Success, last 10% | Furthest room | Solved at | Above 90% to the end from | Entropy first | Entropy last | Code | Note |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `scale_n1_ppo` | 2026-12-06 | PPO | report (`--original-code`) | 1 | 1 | 0.0 | 4,997,120 | 1.000 | 1 of 1 | 0.1M | 2.0M | 1.937 | 0.178 | `198b4ba` (inferred) | one dip below 90%: 0.88 at 1.9M steps |
| `pilot2_chain_n2_rnd` | 2026-12-06 | RND | report (`--original-code`) | 2 | 1 | 0.0 | 2,998,272 | 1.000 | 2 of 2 | 1.2M | 2.5M | 1.944 | 0.697 | `a96c4c7` (logged) | one dip below 90%: 0.88 at 2.4M steps |
| `report_chain_n2_rnd` | 2026-12-13 | RND | report (`--original-code`) | 2 | 2 | 0.0 | 147,456 | 0.000 | 2 of 2 | not solved | – | 1.944 | 1.913 | `198b4ba` (inferred) | planned 732 iterations, ended after 36; no checkpoint (stopped by hand when the plan changed to 3 rooms: not in the files) |
| `scale_s08_n2_rnd` | 2026-12-06 | RND | report (`--original-code`) | 2 | 1 | 0.08 | 3,088,384 | 0.999 | 2 of 2 | 1.4M | 1.4M | 1.943 | 0.876 | `fc88db0` (inferred) | planned 1,220 iterations, ended after 754 (stopped by hand at about 3M steps: stated by Kati, not in the files) |
| `scale_s25_n2_rnd` | 2026-12-06 | RND | report (`--original-code`) | 2 | 1 | 0.25 | 3,121,152 | 0.997 | 2 of 2 | 1.6M | 1.6M | 1.942 | 0.705 | `fc88db0` (inferred) | planned 1,220 iterations, ended after 762 (stopped by hand at about 3M steps: stated by Kati, not in the files) |
| `pilot2_chain_n2_ppo` | 2026-12-06 | PPO | report (`--original-code`) | 2 | 1 | 0.0 | 2,998,272 | 0.000 | 2 of 2 | not solved | – | 1.944 | 1.946 | `a96c4c7` (logged) |  |
| `report_chain_n2_ppo` | 2026-12-13 | PPO | report (`--original-code`) | 2 | 2 | 0.0 | 147,456 | 0.000 | 2 of 2 | not solved | – | 1.946 | 1.946 | `198b4ba` (inferred) | planned 732 iterations, ended after 36; no checkpoint (stopped by hand when the plan changed to 3 rooms: not in the files) |
| `scale_n3_rnd` | 2026-12-06 | RND | report (`--original-code`) | 3 | 1 | 0.0 | 4,997,120 | 0.982 | 3 of 3 | 1.0M | 4.6M | 1.943 | 0.843 | `198b4ba` (inferred) | lost the solution from 3.8M to 4.6M steps (success 0.00 from 3.9M to 4.4M), then solved again |
| `report_chain_n3_rnd` | 2026-12-13 | RND | report (`--original-code`) | 3 | 2 | 0.0 | 4,997,120 | 1.000 | 3 of 3 | 1.3M | 1.3M | 1.944 | 0.850 | `198b4ba` (inferred) |  |
| `report_chain_n3_rnd` | 2026-12-13 | RND | report (`--original-code`) | 3 | 3 | 0.0 | 4,997,120 | 0.999 | 3 of 3 | 3.2M | 3.2M | 1.941 | 0.649 | `198b4ba` (inferred) | first success only at 2.61M steps |
| `report_chain_n3_rnd` | 2026-12-14 | RND | report (`--original-code`) | 3 | 4 | 0.0 | 4,997,120 | 0.997 | 3 of 3 | 2.0M | 2.0M | 1.945 | 0.815 | not recorded | run on Renku |
| `report_chain_n3_rnd` | 2026-12-14 | RND | report (`--original-code`) | 3 | 5 | 0.0 | 4,997,120 | 0.999 | 3 of 3 | 1.9M | 3.0M | 1.940 | 0.846 | not recorded | run on Renku; one dip below 90%: 0.89 at 2.9M steps |
| `report_chain_n3_ppo` | 2026-12-13 | PPO | report (`--original-code`) | 3 | 1 | 0.0 | 4,997,120 | 0.000 | 2 of 3 | not solved | – | 1.946 | 1.946 | `198b4ba` (inferred) | never entered room 3 |
| `report_chain_n3_ppo` | 2026-12-13 | PPO | report (`--original-code`) | 3 | 2 | 0.0 | 4,997,120 | 0.000 | 2 of 3 | not solved | – | 1.946 | 1.946 | `198b4ba` (inferred) | never entered room 3 |
| `report_chain_n3_ppo` | 2026-12-13 | PPO | report (`--original-code`) | 3 | 3 | 0.0 | 4,997,120 | 0.000 | 3 of 3 | not solved | – | 1.945 | 1.946 | `198b4ba` (inferred) | 1 of 41,632 episodes entered room 3 (step 686,080); no success |
| `report_chain_n3_ppo` | 2026-12-14 | PPO | report (`--original-code`) | 3 | 4 | 0.0 | 4,997,120 | 0.000 | 2 of 3 | not solved | – | 1.946 | 1.946 | not recorded | run on Renku; never entered room 3 |
| `report_chain_n3_ppo` | 2026-12-14 | PPO | report (`--original-code`) | 3 | 5 | 0.0 | 4,997,120 | 0.000 | 2 of 3 | not solved | – | 1.946 | 1.946 | not recorded | run on Renku; never entered room 3 |
| `scale_n4_rnd` | 2026-12-06 | RND | report (`--original-code`) | 4 | 1 | 0.0 | 4,997,120 | 0.965 | 4 of 4 | 1.3M | 4.6M | 1.940 | 0.740 | `198b4ba` (inferred) | two dips below 90%: 0.86 at 2.3M and 0.65 at 4.5M steps |
| `pilot_chain_n1_rnd` | 2026-12-06 | RND | `--rnd-train-on-scored` only | 1 | 1 | 0.0 | 102,400 | 0.532 | 1 of 1 | not solved | – | 1.946 | 1.139 | not recorded | planned 732 iterations, ended after 25; no checkpoint; why: not recorded |
| `pilot_chain_n2_rnd` | 2026-12-06 | RND | `--rnd-train-on-scored` only | 2 | 1 | 0.0 | 2,998,272 | 1.000 | 2 of 2 | 0.8M | 0.8M | 1.946 | 0.626 | not recorded |  |
| `ab_head_cleanrl_chain` | 2026-12-06 | RND | report without the original actor head | 2 | 1 | 0.0 | 999,424 | 0.934 | 2 of 2 | 0.9M | 0.9M | 1.946 | 0.732 | `a96c4c7` (logged) | 244 iterations by plan; above 90% only in the last window (900k to 999k steps) |
| `smoke_roomchain_n2` | 2026-12-06 | RND | `--rnd-train-on-scored` only | 2 | 1 | 0.25 | 81,920 | 0.000 | 2 of 2 | not solved | – | 1.946 | 1.933 | `b45a05e` plus a test fix (logged) | smoke test, 20 iterations |
| `pilot_chain_n2_ppo` | 2026-12-06 | PPO | `--rnd-train-on-scored` only | 2 | 1 | 0.0 | 2,998,272 | 0.000 | 2 of 2 | not solved | – | 1.946 | 1.946 | not recorded |  |

## How to read the columns

- **Method:** RND = intrinsic reward on (`--int-coef 1`, the default); PPO = the baseline with `--int-coef 0`.
- **Configuration:** "report" = `--original-code`. The other rows are earlier pilots and don't count as results.
- **Steps:** the last logged global step (agent steps, summed over the 32 envs). 1 iteration = 4,096 steps.
- **Success, last 10%:** share of the episodes that ended in the last 10% of the run's steps and reached the goal.
- **Furthest room:** the highest room any episode of the run reached.
- **Solved at:** start of the first window of 100,000 steps in which more than 90% of the episodes reach the goal. So it is
  exact to 100,000 steps. "not solved" = no such window.
- **Above 90% to the end from:** start of the first window from which every later window is above 90%. It equals "Solved at"
  unless the run fell below 90% again; the note says when.
- **Entropy:** `losses/entropy` at the first and at the last logged iteration. A uniform policy over the 7 actions has ln 7 = 1.946.
- **Started:** the date on the laptop clock (CET), from the time stamp in the run name.
- **Code:** "logged" = written down when the run was started. "inferred" = the run started after this commit and before the
  next one. The runs themselves don't record a commit. `a96c4c7`, `fc88db0` and `198b4ba` contain the same code (they differ
  only in `README.md` and `experiment_log.md`).

## Not in the files

- The commit and any uncommitted change a run started with (see "Code" above).
- Why a run ended before its planned number of iterations. The notes say where this is known from Kati.
- The machine. The runs were made on the Windows laptop (RTX 3050), except the four marked "run on Renku" (GPU not recorded).
