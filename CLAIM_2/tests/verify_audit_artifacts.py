"""Verify saved 10k validation artifacts. Run with PYTHONPATH=. from project root."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from common import checkpoint
from common.config import Config
from common.evaluation import evaluate
from common.rnd import RND
from common.utils import choose_device, derived_seed, seed_everything
from train import AGENTS


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def verify(folder):
    meta = json.loads((folder / "metadata.json").read_text())
    report = json.loads((folder / "summary.json").read_text())
    cfg = Config(**yaml.safe_load((folder / "config.yaml").read_text()))
    assert meta["status"] == report["status"] == "completed"
    assert report["transitions"] == cfg.total_timesteps == 10_000
    expected_updates = {"ppo": 610, "dqn": 297, "discrete_sac": 891}[cfg.algo]
    assert report["rl_updates"] == expected_updates
    assert report["rnd_updates"] == 38 * cfg.rnd and report["rnd_samples"] == 2432 * cfg.rnd
    assert report["stream_transitions"] == [2500] * 4
    assert len(set(meta["stream_seeds"])) == 4 and len(meta["source_sha256"]) == 64
    assert set(meta["stream_seeds"]).isdisjoint(meta["evaluation_seeds"])
    metrics = rows(folder / "metrics.jsonl")
    episodes = rows(folder / "episodes.jsonl")
    evaluations = rows(folder / "evaluations.jsonl")
    assert [r["step"] for r in evaluations] == [5000, 10_000]
    assert len(episodes) == report["episodes"] and all(r["length"] > 0 for r in episodes)
    assert report["evaluation_transitions"] == sum(r["transitions"] for r in evaluations)
    assert sum(r["emulator_frames"] for r in evaluations) >= report["evaluation_transitions"]
    steps = [r["step"] for r in metrics]
    assert steps == sorted(set(steps)) and steps[0] == 0 and steps[-1] == 10_000
    assert metrics[-1]["emulator_frames"] == report["emulator_frames"]
    assert all(r["critic_loss/e"] >= 0 for r in metrics if "critic_loss/e" in r)
    assert ("critic_loss/i" in metrics[-1]) == cfg.rnd
    assert ("rnd_predictor_loss" in metrics[-1]) == cfg.rnd
    assert all(not k.startswith("bonus_") for r in metrics for k in r) == (not cfg.rnd)
    if cfg.algo == "dqn":
        for previous, row in zip(metrics, metrics[1:]):
            used = np.arange(max(previous["step"], cfg.warmup), row["step"], cfg.num_envs) - cfg.warmup
            progress = np.minimum(1, used / (cfg.epsilon_fraction * (cfg.total_timesteps - cfg.warmup)))
            expected = np.where(used < cfg.learning_starts, 1.,
                                cfg.epsilon_start + progress * (cfg.epsilon_end - cfg.epsilon_start))
            assert np.isclose(row["epsilon"], expected.mean())
    tb = EventAccumulator(str(folder / "tensorboard"), size_guidance={"scalars": 0}).Reload()
    assert [e.step for e in tb.Scalars("evaluation/raw_return")] == [5000, 10_000]
    if episodes:
        assert len(tb.Scalars("episodes/raw_return")) == len(episodes)
    else:
        assert "episodes/raw_return" not in tb.Tags()["scalars"]
    for key, value in metrics[-1].items():
        if key != "step" and type(value) in (float, int):
            last = tb.Scalars(key)[-1]
            assert last.step == 10_000 and np.isclose(last.value, value)
    latest, policy = (checkpoint.load(folder / f"checkpoints/{name}.pt")
                      for name in ("latest", "policy"))
    assert latest["step"] == policy["step"] == 10_000
    expected_snapshot_eval = 5000 if latest.get("pending_final_eval") else 10_000
    assert latest["last_evaluation_step"] == expected_snapshot_eval
    assert (latest["rnd"] is not None) == cfg.rnd
    assert latest["replay"] is None and policy["kind"] == "policy"
    assert all(torch.equal(value, policy["agent"][key]) for key, value in latest["agent"].items())
    device = choose_device(meta["device"])
    seed_everything(cfg.seed, cfg.cpu_threads, cfg.deterministic)
    learner = AGENTS[cfg.algo](policy["actions"], cfg, device)
    trained = [key for key, value in learner.state_dict().items()
               if not torch.equal(value.cpu(), policy["agent"][key])]
    for group in {"ppo": ("actor.", "ext."), "dqn": ("online.", "target."),
                  "discrete_sac": ("actor.", "q1.", "q2.", "target1.", "target2.", "log_alpha")}[cfg.algo]:
        assert any(k.startswith(group) for k in trained), group
    if cfg.rnd:
        rnd = RND(cfg, "cpu", derived_seed(cfg.seed, 2), derived_seed(cfg.seed, 3))
        assert all(torch.equal(value, latest["rnd"]["target"][key])
                   for key, value in rnd.target.state_dict().items())
        assert any(not torch.equal(value, latest["rnd"]["predictor"][key])
                   for key, value in rnd.predictor.state_dict().items())
        assert latest["rnd"]["obs"]["count"] == cfg.warmup
        assert latest["rnd"]["reward"]["count"] == cfg.total_timesteps - cfg.warmup
    learner.load_state_dict(policy["agent"])
    assert evaluate(learner, cfg) == [{k: v for k, v in evaluations[-1].items() if k != "step"}]
    stats = {k: report[k] for k in ("algorithm", "rnd", "transitions", "emulator_frames", "episodes",
                                   "rl_updates", "rnd_updates", "rnd_samples", "evaluation_transitions",
                                   "unique_rooms", "first_positive_reward", "first_new_room",
                                   "coverage_auc", "wall_seconds", "sps", "peak_process_rss_bytes")}
    stats.update(run=str(folder), evaluations=[e["raw_return"] for e in evaluations],
                 latest_bytes=(folder / "checkpoints" / "latest.pt").stat().st_size,
                 policy_bytes=(folder / "checkpoints" / "policy.pt").stat().st_size)
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    folders = sorted(f.parent for f in args.root.rglob("summary.json"))
    assert len(folders) == 6, folders
    for folder in folders:
        print(json.dumps(verify(folder)), flush=True)
