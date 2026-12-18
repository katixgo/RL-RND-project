"""Through the whole training loop: which frame RND scores, which frames the predictor trains
on, and which cell the MiniGrid logger counts the bonus at.

Each case is a very short ppo_rnd.py run with --debug-dump-dir, which saves every rollout's
observations, dones, scored frames, predictor training frames and logged cells.

Setup: RoomChain-v0 with one room and an episode limit of 3 steps, 2 envs, 8 steps per
rollout, 2 iterations, no sticky actions. So an episode ends every third step, and the first
frame of an episode (agent on the start cell, facing right) follows each end.

Properties checked:
- one scored frame per agent step;
- away from episode ends the scored frame is the next observation's newest frame;
- at an episode end: with --rnd-score-reset-frame it still is (the new episode's first frame,
  counted at the start cell); by default it is the old episode's last frame;
- with --rnd-train-on-scored the predictor trains on exactly the scored frames; without it, on
  the rollout observations; with --rnd-score-reset-frame every scored frame but the rollout's
  last one is a rollout observation of the same rollout either way;
- the logged cell is the cell of the scored frame: one frame never comes with two cells;
- --original-code behaves as the two flags together.
"""

import glob
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from room_chain import start_pos

NUM_ENVS, NUM_STEPS, ITERATIONS, EPISODE_LIMIT = 2, 8, 2, 3


def run(tmp_path: Path, *flags) -> list:
    """Run ppo_rnd.py with the flags; return the dumped rollouts, one dict of arrays per iteration."""
    script = Path(__file__).resolve().parents[1] / "ppo_rnd.py"
    cmd = [sys.executable, str(script), "--env-id", "RoomChain-v0", "--mg-num-rooms", "1",
           "--mg-steps-per-room", str(EPISODE_LIMIT), "--mg-sticky-prob", "0",
           "--num-envs", str(NUM_ENVS), "--num-steps", str(NUM_STEPS),
           "--total-timesteps", str(ITERATIONS * NUM_ENVS * NUM_STEPS), "--num-iterations-obs-norm-init", "1",
           "--update-proportion", "1.0", "--vector-mode", "sync", "--device", "cpu", "--seed", "1",
           "--checkpoint-dir", str(tmp_path / "ck"), "--debug-dump-dir", str(tmp_path / "dump"), *flags]
    out = subprocess.run(cmd, cwd=tmp_path, capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr
    files = sorted(glob.glob(str(tmp_path / "dump" / "rollout_*.npz")))
    assert len(files) == ITERATIONS
    return [dict(np.load(f)) for f in files]


def next_frames_and_ends(rollout: dict):
    """For every step (t, env): the newest frame of the next observation, and whether the step
    ended an episode (dones[t + 1] marks an observation that starts a new episode)."""
    nxt = np.concatenate([rollout["obs_newest"][1:], rollout["next_obs_newest"][None]])
    ends = np.concatenate([rollout["dones"][1:], rollout["next_done"][None]]).astype(bool)
    return nxt, ends


@pytest.mark.slow
@pytest.mark.parametrize("flags, reset_rule, train_on_scored", [
    ((), False, False),
    (("--rnd-train-on-scored",), False, True),
    (("--rnd-score-reset-frame",), True, False),
    (("--rnd-score-reset-frame", "--rnd-train-on-scored"), True, True),
    (("--original-code",), True, True),
])
def test_scored_and_trained_frames_through_the_loop(tmp_path, flags, reset_rule, train_on_scored):
    rollouts = run(tmp_path, *flags)
    frame_cells = {}  # scored frame -> the cells it was logged with (must be exactly one)
    last_frame_differed = 0
    for rollout in rollouts:
        scored, trained, cells = rollout["scored"], rollout["trained"], rollout["scored_cells"]
        nxt, ends = next_frames_and_ends(rollout)
        assert scored.shape == trained.shape == (NUM_STEPS, NUM_ENVS, 84, 84)  # one frame per agent step
        assert ends.sum() >= NUM_ENVS * (NUM_STEPS // EPISODE_LIMIT - 1)  # the run really has episode ends

        # which frame is scored
        assert np.array_equal(scored[~ends], nxt[~ends])  # away from episode ends: the next frame
        if reset_rule:
            assert np.array_equal(scored[ends], nxt[ends])  # the new episode's first frame
            assert (cells[ends] == np.array(start_pos())).all()  # counted at the start cell
        else:
            last_frame_differed += int((scored[ends] != nxt[ends]).any(axis=(1, 2)).sum())

        # which frames the predictor trains on
        if train_on_scored:
            assert np.array_equal(trained, scored)
        else:
            assert np.array_equal(trained, rollout["obs_newest"])
        if reset_rule:
            # scored = the rollout observations shifted by one step, so all but the last scored
            # frame are trained on in the same iteration even without --rnd-train-on-scored
            assert np.array_equal(scored[:-1], rollout["obs_newest"][1:])

        for frame, cell in zip(scored.reshape(-1, 84 * 84), cells.reshape(-1, 2)):
            frame_cells.setdefault(frame.tobytes(), set()).add(tuple(int(c) for c in cell))

    # the logged cell belongs to the scored frame: in a single room the frame shows where the
    # agent is, so one frame can never come with two different cells
    assert all(len(cell_set) == 1 for cell_set in frame_cells.values())
    assert len(frame_cells) > 1  # the agent did move or turn
    if not reset_rule:
        assert last_frame_differed > 0  # at some episode end the last frame is not the reset frame
