import json
import os
import signal
import subprocess
import sys
from dataclasses import asdict, replace
from pathlib import Path
from threading import Event
from time import monotonic

import pandas as pd
import pytest
import yaml
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from common import checkpoint
from common.config import load_config
from common.metrics import Coverage, coverage_auc
from common.utils import choose_device
from scripts.aggregate_results import aggregate
from train import train


def test_coverage_auc_start_duplicates_and_final_event():
    c = Coverage([1, 1, None])
    assert not c.observe(2, 1)
    assert c.observe(3, 5, 5)
    assert c.observe(7, 9)
    assert c.first_new_room == 3
    assert c.events == [(0, 1), (3, 2), (7, 3)]
    assert coverage_auc(c.events, 7) == pytest.approx((3 + 4 * 2) / 7)
    assert coverage_auc(c.events, 2) == 1


def test_config_errors():
    with pytest.raises(ValueError):
        load_config("dqn", overrides={"total_timesteps": 2})
    with pytest.raises(ValueError):
        load_config("discrete_sac", overrides={"w_e": 0.})
    with pytest.raises(ValueError):
        load_config("ppo", overrides={"eval_interval": -5})
    with pytest.raises(ValueError, match="post-prefill optimizer"):
        load_config("dqn", overrides={"smoke": True, "total_timesteps": 200,
                                      "learning_starts": 69})
    assert load_config("ppo").intrinsic_weight == 0
    assert choose_device("cpu").type == "cpu"


def test_real_ale_checkpoint_resume_and_small_partial_budget(tmp_path):
    cfg = load_config("dqn", overrides=dict(
        smoke=True, device="cpu", rnd=True, num_envs=3, warmup=5,
        total_timesteps=23, learning_starts=3, train_frequency=2,
        target_frequency=4, batch_size=4, rnd_interval=6, rnd_batch_size=3,
        replay_capacity=24, episode_cap=16, output_dir=str(tmp_path), log_interval=7))
    out, summary = train(cfg)
    assert summary["transitions"] == 23 and summary["emulator_frames"] == 92
    assert summary["stream_transitions"] == [8, 8, 7]
    assert summary["rnd_updates"] == 3 and summary["rnd_samples"] == 3
    assert summary["rl_updates"] > 0 and summary["rl_parameters_changed"]
    assert summary["episodes"] == 5 and summary["evaluation_transitions"] == 4
    saved = out / "checkpoints" / "latest.pt"
    snap = checkpoint.load(saved)
    policy_path = out / "checkpoints" / "policy.pt"
    policy = checkpoint.load(policy_path)
    assert policy["kind"] == "policy" and policy["step"] == 23 and "replay" not in policy
    with pytest.raises(ValueError, match="evaluation weights only"):
        train(replace(cfg, total_timesteps=36), policy_path)
    assert snap["replay"]["size"] == 18 and snap["step"] == 23
    assert snap["rnd"]["obs"]["count"] == 5
    assert snap["rnd"]["reward"]["count"] == 18
    reset_transitions = snap["replay"]["arrays"]["truncated"]
    assert reset_transitions.any()
    assert (snap["replay"]["arrays"]["mask_i"][reset_transitions] == 1).all()
    assert (snap["replay"]["arrays"]["mask_e"][reset_transitions] == 0).all()

    next_dir, next_summary = train(replace(cfg, total_timesteps=36), saved)
    assert next_summary["transitions"] == 36 and next_summary["emulator_frames"] == 144
    assert next_summary["stream_transitions"] == [12, 12, 12]
    assert next_summary["rnd_updates"] == 5
    counter = checkpoint.load(next_dir / "checkpoints" / "latest.pt")
    assert counter["replay"]["size"] == 24 and counter["segment"] == 1
    assert counter["rnd"]["reward"]["count"] == 31
    steps = [json.loads(row)["step"] for row in (next_dir / "metrics.jsonl").read_text().splitlines()]
    assert steps == sorted(set(steps))
    assert len((next_dir / "segments.jsonl").read_text().splitlines()) == 2
    assert list((next_dir / "tensorboard").glob("events.out.tfevents.*"))


@pytest.mark.parametrize("algo", ["ppo", "discrete_sac"])
def test_real_ale_rnd_evaluation_step_does_not_cut_training_rollout(tmp_path, algo):
    cfg = load_config(algo, overrides=dict(
        smoke=True, device="cpu", rnd=True, num_envs=2, warmup=5,
        total_timesteps=23, learning_starts=3, train_frequency=2,
        batch_size=4, rnd_interval=6, rollout_steps=5, eval_interval=7,
        replay_capacity=24, episode_cap=16, output_dir=str(tmp_path), log_interval=7))
    out, summary = train(cfg)
    assert summary["rnd_updates"] == 3 and summary["rl_updates"] > 0
    evals = [json.loads(row) for row in (out / "evaluations.jsonl").read_text().splitlines()]
    assert [row["step"] for row in evals] == [7, 14, 21, 23]
    assert summary["evaluation_transitions"] == 16 and summary["transitions"] == 23
    if algo == "ppo":
        assert summary["learner_updates"] == 2  # 10 and 8 collected transitions
        assert summary["rl_updates"] == 5       # three and two minibatches


def test_off_policy_resume_without_replay_refills_and_keeps_budget(tmp_path):
    cfg = load_config("dqn", overrides=dict(
        smoke=True, device="cpu", num_envs=2, warmup=4, total_timesteps=16,
        learning_starts=4, train_frequency=2, batch_size=4, replay_capacity=24,
        episode_cap=16, log_interval=4, checkpoint_replay=False, output_dir=str(tmp_path)))
    out, summary = train(cfg)
    saved = out / "checkpoints" / "latest.pt"
    assert checkpoint.load(saved)["replay"] is None
    with pytest.raises(ValueError, match="cannot refill replay"):
        train(replace(cfg, total_timesteps=19), saved)
    _, recovered = train(replace(cfg, total_timesteps=24), saved)
    assert recovered["transitions"] == 24 and recovered["rl_updates"] == summary["rl_updates"] + 3


def fake_run(root, algo, rnd, seed, events, n=10, status="completed", resumed=False,
             planned=10, device="cpu"):
    path = root / f"{algo}_{rnd}_{seed}"
    path.mkdir()
    cfg = asdict(load_config(algo, overrides={"rnd": rnd, "seed": seed}))
    cfg.update(total_timesteps=planned, warmup=1, eval_episodes=1, device=device)
    (path / "config.yaml").write_text(yaml.safe_dump(cfg))
    (path / "metadata.json").write_text(json.dumps(
        {"algorithm": algo, "seed": seed, "rnd": rnd, "status": status, "device": device,
         "resume_checkpoint": "latest.pt" if resumed else None}))
    (path / "summary.json").write_text(json.dumps(
        dict(status=status, transitions=n, planned_transitions=planned, algorithm=algo,
             rnd=rnd, seed=seed, device=device, unique_rooms=events[-1][1], episodes=0,
             coverage_events=events, wall_seconds=10, sps=1, first_positive_reward=None,
             first_new_room=None)))
    (path / "metrics.jsonl").write_text(f'{{"step": 0}}\n{{"step": {n}}}\n')
    (path / "segments.jsonl").write_text('{"step": 0}\n')
    (path / "episodes.jsonl").touch()
    (path / "evaluations.jsonl").write_text(json.dumps(
        {"step": n, "eval_seed": cfg["eval_seed"], "raw_return": 0.}) + "\n")
    return path


def test_aggregation_pairs_by_seed_and_uses_common_horizon(tmp_path):
    for algo, step in (("ppo", 2), ("dqn", 4)):
        fake_run(tmp_path, algo, False, 42, [(0, 1)])
        fake_run(tmp_path, algo, True, 42, [(0, 1), (step, 2), (9, 3)])
    fake_run(tmp_path, "ppo", True, 123, [(0, 1)], n=3, status="failed")
    fake_run(tmp_path, "ppo", False, 123, [(0, 1)], resumed=True)
    out = tmp_path / "aggregate"
    aggregate(tmp_path, out, budget=8, seeds=[42, 123])
    result = pd.read_csv(out / "paired.csv").set_index("algo")
    assert result.loc["ppo", "delta_auc"] == .75 and result.loc["dqn", "delta_auc"] == .5
    assert pd.read_csv(out / "contrasts.csv").iloc[0].delta_auc == -.25
    inv = pd.read_csv(out / "inventory.csv")
    assert "failed" in set(inv.status) and "missing" in set(inv.status)
    assert "approximate continuation" in " ".join(inv.reason.dropna())
    assert pd.read_csv(out / "coverage.csv").step.max() == 8


@pytest.mark.parametrize("difference", ["budget", "backend"])
def test_common_horizon_does_not_make_different_protocols_comparable(tmp_path, difference):
    fake_run(tmp_path, "ppo", False, 42, [(0, 1)])
    kwargs = {"n": 12, "planned": 12} if difference == "budget" else {"device": "mps"}
    fake_run(tmp_path, "ppo", True, 42, [(0, 1), (3, 2)], **kwargs)
    out = tmp_path / "aggregate"
    with pytest.raises(ValueError, match="No eligible"):
        aggregate(tmp_path, out, budget=8)
    inv = pd.read_csv(out / "inventory.csv")
    assert inv.reason.str.contains("incompatible research protocols").sum() == 2
    with pytest.raises(FileExistsError):
        aggregate(tmp_path, out, budget=8)


def test_corrupt_missing_and_mislabeled_artifacts_do_not_pollute_valid_pair(tmp_path):
    fake_run(tmp_path, "ppo", False, 42, [(0, 1)])
    fake_run(tmp_path, "ppo", True, 42, [(0, 1), (3, 2)])
    broken = fake_run(tmp_path, "dqn", False, 42, [(0, 1)])
    (broken / "metadata.json").write_text("{")
    missing = fake_run(tmp_path, "dqn", True, 42, [(0, 1)])
    (missing / "episodes.jsonl").unlink()
    unsorted = fake_run(tmp_path, "discrete_sac", False, 42, [(0, 1), (7, 2), (3, 3)])
    mislabeled = fake_run(tmp_path, "discrete_sac", True, 42, [(0, 1)])
    cfg_path = mislabeled / "config.yaml"
    cfg = yaml.safe_load(cfg_path.read_text())
    cfg_path.write_text(yaml.safe_dump(cfg | {"seed": 123}))
    out = tmp_path / "aggregate"
    aggregate(tmp_path, out, grid_points=2)
    inventory = pd.read_csv(out / "inventory.csv").set_index("run")
    for path, error in ((broken, "invalid run artifacts"), (missing, "episodes.jsonl"),
                        (unsorted, "out-of-order"), (mislabeled, "disagree")):
        assert error in inventory.loc[str(path), "reason"]
    assert pd.read_csv(out / "paired.csv").delta_auc.tolist() == pytest.approx([.7])
    assert set(pd.read_csv(out / "coverage.csv").step) == {0, 3, 10}


def test_aggregation_inventory_checks_recorded_seeds_and_both_statuses(tmp_path):
    fake_run(tmp_path, "ppo", False, 42, [(0, 1)])
    fake_run(tmp_path, "ppo", True, 42, [(0, 1)])
    bad = fake_run(tmp_path, "dqn", True, 42, [(0, 1)])
    p = bad / "metadata.json"
    p.write_text(json.dumps(json.loads(p.read_text()) | {"stream_seeds": [7]}))
    failed = fake_run(tmp_path, "dqn", False, 42, [(0, 1)], status="failed")
    p = failed / "metadata.json"
    p.write_text(json.dumps(json.loads(p.read_text()) | {"status": "running"}))
    out = tmp_path / "aggregate"
    aggregate(tmp_path, out)
    inv = pd.read_csv(out / "inventory.csv").set_index("run")
    assert "stream seeds disagree" in inv.loc[str(bad), "reason"]
    assert inv.loc[str(failed), "status"] == "running"
    assert inv.loc[str(failed), "summary_status"] == "failed"


def test_atomic_checkpoint_and_manifest_preserve_previous_artifact(tmp_path, monkeypatch):
    from common.logging import json_write

    saved = tmp_path / "latest.pt"
    checkpoint.atomic_save({"version": 1, "step": 1}, saved)

    def broken_save(_payload, file):
        file.write(b"incomplete")
        raise OSError("simulated full volume")

    monkeypatch.setattr(checkpoint.torch, "save", broken_save)
    with pytest.raises(OSError, match="full volume"):
        checkpoint.atomic_save({"version": 1, "step": 2}, saved)
    assert checkpoint.load(saved)["step"] == 1
    assert list(tmp_path.iterdir()) == [saved]
    manifest = tmp_path / "metadata.json"
    json_write(manifest, {"status": "running"})
    with pytest.raises(ValueError):
        json_write(manifest, {"status": float("nan")})
    assert json.loads(manifest.read_text()) == {"status": "running"}


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX signals")
def test_sigterm_then_resume_preserves_checkpoint_history(tmp_path):
    root = Path(__file__).resolve().parents[1]
    p = tmp_path / "interrupt.yaml"
    cfg = dict(algo="ppo", device="cpu", rnd=True, total_timesteps=256, warmup=8, num_envs=2,
               episode_cap=16, rollout_steps=8, ppo_epochs=1, batch_size=8,
               eval_interval=8, eval_episodes=1, log_interval=7, checkpoint_interval=0,
               rnd_interval=16, rnd_batch_size=4, output_dir=str(tmp_path))
    p.write_text(yaml.safe_dump(cfg))
    cmd = [sys.executable, str(root / "train.py")]
    with (tmp_path / "interrupt.out").open("w") as log:
        run = subprocess.Popen([*cmd, "--config", str(p)], stdout=log, stderr=log)
        try:
            timeout = monotonic() + 30
            ready = Event()
            while monotonic() < timeout and run.poll() is None:
                manifests = list(tmp_path.rglob("evaluations.jsonl"))
                if manifests and manifests[0].stat().st_size:
                    run.send_signal(signal.SIGTERM)
                    break
                ready.wait(.01)
            assert run.wait(timeout=30) == 128 + signal.SIGTERM
        finally:
            if run.poll() is None:
                run.kill()
                run.wait()
    parent, = (p.parent for p in tmp_path.rglob("summary.json"))
    summary = json.loads((parent / "summary.json").read_text())
    saved = parent / "checkpoints" / "latest.pt"
    snapshot = checkpoint.load(saved)
    assert summary["status"] == "interrupted" and 8 <= snapshot["step"] < 256
    assert snapshot["step"] == summary["transitions"]
    before = {name: (parent / name).read_bytes() for name in
              ("episodes.jsonl", "metrics.jsonl", "segments.jsonl", "evaluations.jsonl")}
    subprocess.run([*cmd, "--resume", str(saved)], check=True, capture_output=True, timeout=60)
    child, = (p.parent for p in tmp_path.rglob("summary.json") if p.parent != parent)
    for name, old in before.items():
        assert (parent / name).read_bytes() == old
        assert (child / name).read_bytes().startswith(old)
    rows = [json.loads(row) for row in (child / "metrics.jsonl").read_text().splitlines()]
    steps = [e["step"] for e in rows]
    assert steps == sorted(set(steps)) and steps[-1] == 256
    events = EventAccumulator(str(child / "tensorboard")).Reload().Scalars("evaluation/raw_return")
    assert [e.step for e in events] == list(range(8, 257, 8))
    assert json.loads((child / "summary.json").read_text())["status"] == "completed"


def test_final_eval_retry_uses_the_completed_model_without_training(tmp_path, monkeypatch):
    import train as training

    cfg = load_config("ppo", overrides=dict(device="cpu", rnd=True, warmup=4,
                     total_timesteps=16, num_envs=2, rollout_steps=8, ppo_epochs=1,
                     batch_size=8, episode_cap=16, eval_interval=8, eval_episodes=1,
                     checkpoint_interval=0, log_interval=7, rnd_interval=6,
                     output_dir=str(tmp_path)))
    evaluate = training.evaluate

    def fail_final(agent, config, **kwargs):
        if "stop_requested" in kwargs:
            raise RuntimeError("final evaluator failed")
        return evaluate(agent, config)

    monkeypatch.setattr(training, "evaluate", fail_final)
    with pytest.raises(RuntimeError, match="final evaluator failed"):
        train(cfg)
    parent, = (p.parent for p in tmp_path.rglob("summary.json"))
    assert json.loads((parent / "summary.json").read_text())["status"] == "failed"
    saved = parent / "checkpoints" / "latest.pt"
    snapshot = checkpoint.load(saved)
    assert snapshot["step"] == 16 and snapshot["pending_final_eval"]
    assert snapshot["last_evaluation_step"] == 8
    metadata = parent / "metadata.json"
    original = metadata.read_text()
    metadata.write_text(json.dumps(json.loads(original) | {"run_id": "unrelated"}))
    with pytest.raises(ValueError, match="does not belong"):
        train(cfg, saved)
    metadata.write_text(original)

    monkeypatch.setattr(training, "evaluate", evaluate)
    child, result = train(cfg, saved)
    assert result["status"] == "completed" and result["last_evaluation_step"] == 16
    assert result["rl_updates"] == snapshot["counters"]["rl_updates"]
    assert result["emulator_frames"] == 64 and result["last_committed_checkpoint_step"] == 16
    ev_steps = [json.loads(row)["step"] for row in (child / "evaluations.jsonl").read_text().splitlines()]
    assert ev_steps == [8, 16]
    metrics = [json.loads(row) for row in (child / "metrics.jsonl").read_text().splitlines()]
    assert metrics[-1]["step"] == 16 and "critic_loss/i" in metrics[-1]
    assert json.loads((child / "metadata.json").read_text())["resume_mode"] == "final_evaluation"
    assert (child / "segments.jsonl").read_bytes() == (parent / "segments.jsonl").read_bytes()


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX signals")
def test_sequential_launcher_forwards_sigterm_without_starting_another_cell(tmp_path):
    cmd = [sys.executable, "-m", "scripts.run_experiments", "--algorithms", "ppo",
           "--seeds", "42", "--smoke", "--total-timesteps", "200000",
           "--device", "cpu", "--output-dir", str(tmp_path)]
    with (tmp_path / "runner.out").open("w") as log:
        launcher = subprocess.Popen(cmd, stdout=log, stderr=log, start_new_session=True)
        try:
            timeout = monotonic() + 30
            ready = Event()
            while monotonic() < timeout and launcher.poll() is None:
                manifests = list(tmp_path.rglob("metrics.jsonl"))
                if manifests and manifests[0].stat().st_size:
                    launcher.send_signal(signal.SIGTERM)
                    break
                ready.wait(.01)
            assert launcher.wait(timeout=30) == 128 + signal.SIGTERM
        finally:
            if launcher.poll() is None:
                os.killpg(launcher.pid, signal.SIGKILL)
                launcher.wait()
    summary, = tmp_path.rglob("summary.json")
    data = json.loads(summary.read_text())
    assert data["status"] == "interrupted" and data["checkpoint_exists"]
    assert data["last_committed_checkpoint_step"] == data["transitions"]
