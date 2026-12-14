| Experiment | Setting | Run | Rooms | Useless rooms | Reward at | Max. reward | Success at end | Steps to 50% success | Reward at end |
|---|---|---|---|---|---|---|---|---|---|
| sparsity | every door | r4_every1 | 4 | 0 | every door + goal | 2.5 | 100% | 0.75M / 0.75M | 100% |
| sparsity | every 2nd | r4_every2 | 4 | 0 | every 2nd door + goal | 1.5 | 100% | 0.95M / 1.75M / 1.85M | 100% |
| sparsity | goal only | r4 | 4 | 0 | goal only | 1 | 64% | 1.75M / 3.50M / 1.90M | 64% |
| sequence | 2 | r2 | 2 | 0 | goal only | 1 | 100% | 1.25M / 1.00M | 100% |
| sequence | 3 | r3 | 3 | 0 | goal only | 1 | 100% | 0.90M / 1.80M / 1.50M | 100% |
| sequence | 4 | r4 | 4 | 0 | goal only | 1 | 64% | 1.75M / 3.50M / 1.90M | 64% |
| sequence | 8 | r8 | 8 | 0 | goal only | 1 | 0% | never / never | 0% |
| detour | 0 | r4 | 4 | 0 | goal only | 1 | 64% | 1.75M / 3.50M / 1.90M | 64% |
| detour | 4 | r4_det4x1 | 4 | 4 | goal only | 1 | 63% | 1.90M / never / 4.65M | 63% |
| detour | 12 | r4_det4x3 | 4 | 12 | goal only | 1 | 69% | 4.65M / 4.95M / 3.60M | 69% |

All runs: PPO + RND, 5M steps, 32 environments, no sticky actions, seeds 1, 2, 3. Success and reward at the end: mean over the last 10% of training and over the seeds; reward as a share of the maximum. Steps to 50% success: one value per seed.
