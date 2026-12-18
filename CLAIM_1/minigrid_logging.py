"""MiniGrid logging for the PPO+RND study; ppo_rnd.py uses it for MiniGrid env ids only.

Three kinds of statistics, written to TensorBoard under "minigrid/":
- per episode (from the env's info["episode"]): success, length, distinct cells visited,
  furthest room reached; RoomChain with detours: share of the steps spent in detour rooms;
- over training: share of reachable cells ever visited, number of rooms ever visited, global
  step of the first success;
- intrinsic bonus vs. visit count, per cell: the cumulative visit count n(s) and the mean raw
  intrinsic reward, in two versions:
    whole run: mean over all training steps so far;
    windowed:  mean over the last K iterations only (--mg-bonus-window), compared with the
               cumulative n(s) at that time. Early in training every frame gets a high bonus,
               so the whole-run mean also reflects *when* a cell was visited; the windowed
               mean shows the current bonus.
  For both: the Spearman correlation between the mean bonus and 1/sqrt(n(s)). Sign convention:
  positive = cells with fewer visits have a higher bonus. For the windowed version also the
  least-squares slope of log(mean bonus) vs. log(n(s)); there, fewer visits / higher bonus gives
  a NEGATIVE slope (a count-based bonus 1/sqrt(n) has slope -0.5).

"Cell" means the agent's position (x, y), whatever its direction or what it carries. Each
intrinsic reward is counted at the cell of the frame RND scored (see scored_positions). Only
training steps count, not the random steps of the observation-normalisation phase.

Which frame RND scores at an episode end depends on --rnd-score-reset-frame, and the logger
follows it:
- off (default): the last frame of the episode; the bonus is counted at the last cell.
- on (as the original code): the first frame of the new episode; the bonus is counted at the
  start cell. A cell that only ever ends an episode (the goal) then has n(s) = 0 and no bonus,
  because RND never sees its frame.
Either way n(s) counts the frames RND scored, one per agent step. Where the agent really went
is kept separately in `reached` (and in the rooms), so the visited share and the rooms are the
same under both rules.
"""

from __future__ import annotations

import os
from collections import deque

import numpy as np

from minigrid_env import MiniGridConfig, make_env, room_numbers

DEFAULT_BONUS_WINDOW = 10


def last_positions(infos: dict) -> np.ndarray:
    """Agent cell (x, y) each env's action really led to. Shape (num_envs, 2).

    Same rule as rnd.last_frames_for_rnd: with same-step autoreset, infos["agent_pos"] of a
    finished env is already the start of the next episode; the cell the action actually led to
    is in infos["final_info"]["agent_pos"]. The same mask ("_final_obs") selects the envs.
    """
    positions = infos["agent_pos"].copy()
    if "final_obs" in infos:
        for i in np.flatnonzero(infos["_final_obs"]):
            positions[i] = infos["final_info"]["agent_pos"][i]
    return positions


def scored_positions(infos: dict, score_reset_frame: bool = False) -> np.ndarray:
    """Agent cell (x, y) in the frame RND scores for each env. Shape (num_envs, 2).

    Same rule as rnd.frames_for_rnd. At an episode end: the last cell of the finished episode
    (default), or with score_reset_frame the start cell of the new episode, which is
    infos["agent_pos"] under same-step autoreset.
    """
    if score_reset_frame:
        return infos["agent_pos"].copy()
    return last_positions(infos)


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


def log_log_slope(bonus: np.ndarray, visits: np.ndarray) -> float:
    """Least-squares slope of log(bonus) vs. log(visits); nan if fewer than 2 distinct visit counts.

    Cells with a bonus of 0 are left out (log 0 is undefined).
    """
    keep = bonus > 0
    if len(np.unique(visits[keep])) < 2:
        return float("nan")
    slope, _ = np.polyfit(np.log(visits[keep]), np.log(bonus[keep]), 1)
    return float(slope)


class MiniGridLogger:
    """Collects the MiniGrid statistics during training. All arrays are indexed [x, y]."""

    def __init__(self, env_id: str, config: MiniGridConfig, bonus_window: int | None = None,
                 score_reset_frame: bool = False):
        self.score_reset_frame = score_reset_frame  # which frame RND scores at an episode end
        # The layout is the same in every episode and env, so one env shows it.
        env = make_env(env_id, config)
        env.reset(seed=0)
        self.rooms = room_numbers(env)  # room number per cell, 0 = wall
        env.close()
        self.reachable = self.rooms > 0
        self.visits = np.zeros(self.rooms.shape, dtype=np.int64)  # n(s): frames RND scored per cell
        self.reached = np.zeros(self.rooms.shape, dtype=bool)  # cells an action really led to
        self.int_reward_sum = np.zeros(self.rooms.shape, dtype=np.float64)
        self.rooms_visited: set[int] = set()
        self.first_success_step: int | None = None
        # Windowed statistics: visits and reward sums of the current iteration, and of the last
        # K finished iterations (the deque drops the oldest one when a new one is added).
        self.bonus_window = DEFAULT_BONUS_WINDOW if bonus_window is None else bonus_window
        if self.bonus_window < 1:
            raise ValueError(f"bonus window must be at least 1 iteration, got {self.bonus_window}")
        self.iter_visits = np.zeros(self.rooms.shape, dtype=np.int64)
        self.iter_int_reward_sum = np.zeros(self.rooms.shape, dtype=np.float64)
        self.window: deque[tuple[np.ndarray, np.ndarray]] = deque(maxlen=self.bonus_window)

    # ------------------------------------------------------------------ during the rollout
    def on_step(self, infos: dict, raw_int_rewards: np.ndarray, writer, global_step: int):
        """Call once per vector-env step with the raw (not normalised) intrinsic rewards.

        Returns the cells the rewards were counted at, shape (num_envs, 2).
        """
        pos = scored_positions(infos, self.score_reset_frame)
        x, y = pos[:, 0], pos[:, 1]
        np.add.at(self.visits, (x, y), 1)  # add.at counts a cell twice if two envs are on it
        np.add.at(self.int_reward_sum, (x, y), raw_int_rewards)
        np.add.at(self.iter_visits, (x, y), 1)
        np.add.at(self.iter_int_reward_sum, (x, y), raw_int_rewards)
        # Where the agent really went: the same cells as `pos`, except at an episode end with
        # score_reset_frame, where `pos` is the new start cell.
        last = last_positions(infos)
        self.reached[last[:, 0], last[:, 1]] = True
        self.rooms_visited.update(int(r) for r in self.rooms[last[:, 0], last[:, 1]])

        final = infos.get("final_info")
        if not final or "episode" not in final:
            return pos
        ep = final["episode"]
        for i in np.flatnonzero(final["_episode"]):
            writer.add_scalar("minigrid/episode_success", ep["success"][i], global_step)
            writer.add_scalar("minigrid/episode_length", ep["l"][i], global_step)
            writer.add_scalar("minigrid/episode_cells", ep["cells"][i], global_step)
            writer.add_scalar("minigrid/episode_furthest_room", ep["furthest_room"][i], global_step)
            if "detour_steps" in ep:
                share = ep["detour_steps"][i] / ep["l"][i]
                writer.add_scalar("minigrid/episode_detour_share", share, global_step)
            if ep["success"][i] and self.first_success_step is None:
                self.first_success_step = global_step
                writer.add_scalar("minigrid/first_success_step", global_step, global_step)
        return pos

    # ------------------------------------------------------------------ once per iteration
    def visited_share(self) -> float:
        """Share of reachable cells the agent reached at least once."""
        return float(self.reached[self.reachable].mean())

    def mean_int_reward(self) -> np.ndarray:
        """Mean raw intrinsic reward per cell over the whole run; nan where never visited."""
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(self.visits > 0, self.int_reward_sum / self.visits, np.nan)

    def bonus_count_correlation(self) -> float:
        """Spearman correlation between the whole-run mean bonus and 1/sqrt(n(s)), visited cells only."""
        seen = self.visits > 0
        return spearman(self.mean_int_reward()[seen], 1.0 / np.sqrt(self.visits[seen]))

    def window_visits(self) -> np.ndarray:
        """Visits per cell in the last K finished iterations."""
        return sum((v for v, _ in self.window), np.zeros(self.rooms.shape, dtype=np.int64))

    def window_mean_int_reward(self) -> np.ndarray:
        """Mean raw intrinsic reward per cell over the last K finished iterations; nan if not visited then."""
        visits = self.window_visits()
        reward_sum = sum((r for _, r in self.window), np.zeros(self.rooms.shape, dtype=np.float64))
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(visits > 0, reward_sum / visits, np.nan)

    def window_bonus_count(self) -> tuple[float, float]:
        """Spearman(windowed mean bonus, 1/sqrt(n)) and slope of log(windowed mean bonus) vs. log(n).

        n is the cumulative visit count; only cells visited in the window are used.
        """
        seen = self.window_visits() > 0
        bonus, visits = self.window_mean_int_reward()[seen], self.visits[seen]
        return spearman(bonus, 1.0 / np.sqrt(visits)), log_log_slope(bonus, visits)

    def log_iteration(self, writer, global_step: int):
        """Call once at the end of every iteration: closes the iteration and writes the curves."""
        self.window.append((self.iter_visits, self.iter_int_reward_sum))
        self.iter_visits = np.zeros_like(self.iter_visits)
        self.iter_int_reward_sum = np.zeros_like(self.iter_int_reward_sum)
        writer.add_scalar("minigrid/cells_visited_share", self.visited_share(), global_step)
        writer.add_scalar("minigrid/rooms_visited", len(self.rooms_visited), global_step)
        writer.add_scalar("minigrid/bonus_count_spearman", self.bonus_count_correlation(), global_step)
        window_spearman, window_slope = self.window_bonus_count()
        writer.add_scalar("minigrid/bonus_count_spearman_window", window_spearman, global_step)
        writer.add_scalar("minigrid/bonus_count_slope_window", window_slope, global_step)

    # ------------------------------------------------------------------ checkpoints
    def save_arrays(self, directory: str, update: int):
        """Save n(s), the reached cells and the mean intrinsic reward per cell (whole run and
        windowed), plus the room map."""
        os.makedirs(directory, exist_ok=True)
        np.savez(
            os.path.join(directory, f"minigrid_cells_{update:06d}.npz"),
            visits=self.visits,
            reached=self.reached,
            mean_int_reward=self.mean_int_reward(),
            window_visits=self.window_visits(),
            window_mean_int_reward=self.window_mean_int_reward(),
            bonus_window=self.bonus_window,
            rooms=self.rooms,
        )

    def state(self) -> dict:
        """Everything needed to continue after a resume (stored in the checkpoint)."""
        return {
            "visits": self.visits,
            "reached": self.reached,
            "int_reward_sum": self.int_reward_sum,
            "rooms_visited": sorted(self.rooms_visited),
            "first_success_step": self.first_success_step,
            "iter_visits": self.iter_visits,
            "iter_int_reward_sum": self.iter_int_reward_sum,
            "window": list(self.window),
        }

    def load_state(self, state: dict):
        self.visits = state["visits"]
        # checkpoints from before `reached` existed scored the last frame, where the two agree
        self.reached = state["reached"] if "reached" in state else state["visits"] > 0
        self.int_reward_sum = state["int_reward_sum"]
        self.rooms_visited = set(state["rooms_visited"])
        self.first_success_step = state["first_success_step"]
        if "window" in state:  # checkpoints from before the windowed statistics have none
            self.iter_visits = state["iter_visits"]
            self.iter_int_reward_sum = state["iter_int_reward_sum"]
            self.window = deque(state["window"], maxlen=self.bonus_window)
