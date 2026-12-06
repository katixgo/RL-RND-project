"""A frame that RND scores again and again must see its bonus fall (--rnd-train-on-scored).

Setup: RoomChain-v0 with one room and an episode limit of 1 step, so every step ends an
episode. With same-step autoreset every rollout observation is then the reset frame (agent on
(1, 4) facing right), and every scored frame is an episode's last frame. "forward" moves the
agent to (2, 4); that frame is scored often but is never a rollout observation, so without
the flag the predictor never trains on it. The logger's per-cell bonus at (2, 4) tracks it.

Both runs use the same seed, so their first rollout (before any training) is identical.
"""

import glob
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ITERATIONS = 20
CELL = (2, 4)  # reached only by the last (scored) frame of an episode


def run(tmp_path: Path, *extra) -> str:
    tmp_path.mkdir(parents=True, exist_ok=True)
    script = Path(__file__).resolve().parents[1] / "ppo_rnd.py"
    cmd =[sys.executable, str(script), "--env-id", "RoomChain-v0", "--mg-num-rooms", "1",
           "--mg-steps-per-room", "1", "--num-envs", "4", "--num-steps", "32",
           "--total-timesteps", str(ITERATIONS * 4 * 32), "--num-iterations-obs-norm-init", "1",
           "--update-proportion", "1.0", "--learning-rate", "1e-3", "--vector-mode", "sync",
           "--checkpoint-every", "1", "--checkpoint-dir", str(tmp_path / "ck"), "--mg-bonus-window", "3",
           "--seed", "1", *extra]
    out = subprocess.run(cmd, cwd=tmp_path, capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stderr
    (run_dir,) = glob.glob(str(tmp_path / "ck" / "*"))
    return run_dir


def cell_bonus(run_dir: str, iteration: int) -> float:
    """Mean raw intrinsic reward at CELL over the window ending at `iteration`."""
    arrays = np.load(f"{run_dir}/minigrid_cells_{iteration:06d}.npz")
    assert arrays["window_visits"][CELL] > 0, "cell not visited in the window"
    return float(arrays["window_mean_int_reward"][CELL])


@pytest.mark.slow
def test_repeatedly_scored_frame_bonus_falls_only_when_trained_on(tmp_path):
    on_dir = run(tmp_path / "on", "--rnd-train-on-scored")
    off_dir = run(tmp_path / "off")
    start_on, end_on = cell_bonus(on_dir, 1), cell_bonus(on_dir, ITERATIONS)
    start_off, end_off = cell_bonus(off_dir, 1), cell_bonus(off_dir, ITERATIONS)
    print(f"\nbonus at {CELL}: trained on scored frames {start_on:.3g} -> {end_on:.3g}; "
          f"default {start_off:.3g} -> {end_off:.3g}")
    assert start_on == pytest.approx(start_off, rel=1e-4)  # nothing differs before the first update
    assert end_on < 0.5 * start_on  # scored repeatedly and trained on: the bonus falls
    assert end_on < 0.5 * end_off  # without the flag the frame is never trained on: it stays higher
