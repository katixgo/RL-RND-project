"""MiniGrid logging for the PPO+RND study; ppo_rnd.py uses it for MiniGrid env ids only.

Three kinds of statistics, written to TensorBoard under "minigrid/":
- per episode (from the env's info["episode"]): success, length, distinct cells visited,
  furthest room reached;
- over training: share of reachable cells ever visited, number of rooms ever visited, global
  step of the first success;
- intrinsic bonus vs. visit count, per cell: the cumulative visit count n(s) and the mean raw
  intrinsic reward, and the Spearman correlation between that mean and 1/sqrt(n(s)).

"Cell" means the agent's position (x, y), whatever its direction or what it carries. Each
intrinsic reward is counted at the cell of the frame RND scored (see scored_positions). Only
training steps count, not the random steps of the observation-normalisation phase.
"""

from __future__ import annotations

import os

import numpy as np

from minigrid_env import MiniGridConfig, make_env, room_map


def scored_positions(infos: dict) -> np.ndarray:
    """Agent cell (x, y) of each env's real next observation, the frame RND scores. Shape (num_envs, 2).

    Same rule as rnd.last_frames_for_rnd: with same-step autoreset, infos["agent_pos"] of a
    finished env is already the start of the next episode; the cell the action actually led to
    is in infos["final_info"]["agent_pos"]. The same mask ("_final_obs") selects the envs.
    """
    positions = infos["agent_pos"].copy()
    if "final_obs" in infos:
        for i in np.flatnonzero(infos["_final_obs"]):
            positions[i] = infos["final_info"]["agent_pos"][i]
    return positions


def average_ranks(values: np.ndarray) -> np.ndarray:
    """Ranks 1..n of the values; equal values get the mean of their ranks (as scipy's rankdata)."""
    order = np.argsort(values, kind="stable")
    ranks = np.empty(len(values))
    ranks[order] = np.arange(1, len(values) + 1)
    _, group, group_size = np.unique(values, return_inverse=True, return_counts=True)
    return (np.bincount(group, weights=ranks) / group_size)[group]


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman rank correlation of a and b; nan if fewer than 3 values or one side is constant."""
    if len(a) < 3:
        return float("nan")
    rank_a, rank_b = average_ranks(a), average_ranks(b)
    if rank_a.std() == 0 or rank_b.std() == 0:
        return float("nan")
    return float(np.corrcoef(rank_a, rank_b)[0, 1])


class MiniGridLogger:
    """Collects the MiniGrid statistics during training. All arrays are indexed [x, y]."""

    def __init__(self, env_id: str, config: MiniGridConfig):
        # The layout is the same in every episode and env, so one env shows it.
        env = make_env(env_id, config)
        env.reset(seed=0)
        self.rooms = room_map(env.unwrapped.grid)  # room number per cell, 0 = wall
        env.close()
        self.reachable = self.rooms > 0
        self.visits = np.zeros(self.rooms.shape, dtype=np.int64)  # n(s)
        self.int_reward_sum = np.zeros(self.rooms.shape, dtype=np.float64)
        self.rooms_visited: set[int] = set()
        self.first_success_step: int | None = None

    # ------------------------------------------------------------------ during the rollout
    def on_step(self, infos: dict, raw_int_rewards: np.ndarray, writer, global_step: int):
        """Call once per vector-env step with the raw (not normalised) intrinsic rewards."""
        pos = scored_positions(infos)
        x, y = pos[:, 0], pos[:, 1]
        np.add.at(self.visits, (x, y), 1)  # add.at counts a cell twice if two envs are on it
        np.add.at(self.int_reward_sum, (x, y), raw_int_rewards)
        self.rooms_visited.update(int(r) for r in self.rooms[x, y])

        final = infos.get("final_info")
        if not final or "episode" not in final:
            return
        ep = final["episode"]
        for i in np.flatnonzero(final["_episode"]):
            writer.add_scalar("minigrid/episode_success", ep["success"][i], global_step)
            writer.add_scalar("minigrid/episode_length", ep["l"][i], global_step)
            writer.add_scalar("minigrid/episode_cells", ep["cells"][i], global_step)
            writer.add_scalar("minigrid/episode_furthest_room", ep["furthest_room"][i], global_step)
            if ep["success"][i] and self.first_success_step is None:
                self.first_success_step = global_step
                writer.add_scalar("minigrid/first_success_step", global_step, global_step)

    # ------------------------------------------------------------------ once per iteration
    def visited_share(self) -> float:
        """Share of reachable cells visited at least once."""
        return float((self.visits[self.reachable] > 0).mean())

    def mean_int_reward(self) -> np.ndarray:
        """Mean raw intrinsic reward per cell; nan where the cell was never visited."""
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(self.visits > 0, self.int_reward_sum / self.visits, np.nan)

    def bonus_count_correlation(self) -> float:
        """Spearman correlation between the mean intrinsic reward and 1/sqrt(n(s)), visited cells only."""
        seen = self.visits > 0
        return spearman(self.mean_int_reward()[seen], 1.0 / np.sqrt(self.visits[seen]))

    def log_iteration(self, writer, global_step: int):
        writer.add_scalar("minigrid/cells_visited_share", self.visited_share(), global_step)
        writer.add_scalar("minigrid/rooms_visited", len(self.rooms_visited), global_step)
        writer.add_scalar("minigrid/bonus_count_spearman", self.bonus_count_correlation(), global_step)

    # ------------------------------------------------------------------ checkpoints
    def save_arrays(self, directory: str, update: int):
        """Save n(s) and the mean intrinsic reward per cell (plus the room map) for this iteration."""
        os.makedirs(directory, exist_ok=True)
        np.savez(
            os.path.join(directory, f"minigrid_cells_{update:06d}.npz"),
            visits=self.visits,
            mean_int_reward=self.mean_int_reward(),
            rooms=self.rooms,
        )

    def state(self) -> dict:
        """Everything needed to continue after a resume (stored in the checkpoint)."""
        return {
            "visits": self.visits,
            "int_reward_sum": self.int_reward_sum,
            "rooms_visited": sorted(self.rooms_visited),
            "first_success_step": self.first_success_step,
        }

    def load_state(self, state: dict):
        self.visits = state["visits"]
        self.int_reward_sum = state["int_reward_sum"]
        self.rooms_visited = set(state["rooms_visited"])
        self.first_success_step = state["first_success_step"]