"""Montezuma's Revenge training: one decision per transition, including warm-up."""
import argparse
import resource
import signal
import sys
from collections import defaultdict
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import yaml

from algorithms.discrete_sac import DiscreteSAC
from algorithms.dqn import DQN
from algorithms.ppo import PPO
from common import checkpoint
from common.atari_env import make_atari, room_id
from common.collector import Collector
from common.config import ALGORITHMS, Config, load_config
from common.evaluation import EvaluationStopped, evaluate
from common.logging import RunLog, json_write
from common.metrics import Diagnostics, TrainingMetrics, coverage_auc
from common.normalization import Moments
from common.replay_buffer import ReplayBuffer
from common.rnd import RND
from common.utils import choose_device, derived_seed, fingerprint, seed_everything

AGENTS = {"ppo": PPO, "dqn": DQN, "discrete_sac": DiscreteSAC}
RESUME_OVERRIDES = {"device", "output_dir", "checkpoint_interval", "checkpoint_replay",
                    "eval_interval", "log_interval", "total_timesteps"}


def train(cfg, resume=None, *, resume_overrides=None, show_config=False, stop_requested=lambda: False):
    wall_origin = perf_counter()
    state = checkpoint.load(resume) if resume else None
    if state and state.get("kind") == "policy":
        raise ValueError("Resume needs latest.pt; policy.pt contains evaluation weights only")
    if cfg is None:
        if state is None:
            raise ValueError("Supply a configuration or resume checkpoint")
        cfg = replace(Config(**state["config"]), **(resume_overrides or {}))
    cfg.validate()
    if show_config:
        print(yaml.safe_dump(asdict(cfg), sort_keys=True), flush=True)
    device = choose_device(cfg.device)
    seed_everything(cfg.seed, cfg.cpu_threads, cfg.deterministic)
    step = state["step"] if state else 0
    finalizing = bool(state and step == cfg.total_timesteps and state.get("pending_final_eval"))
    if state:
        mismatch = [k for k, v in state["config"].items()
                    if k not in RESUME_OVERRIDES and getattr(cfg, k) != v]
        if (mismatch or (not finalizing and step >= cfg.total_timesteps) or step < cfg.warmup
                or (finalizing and state["device"] != str(device))):
            raise ValueError(f"Incompatible resume (step={step}, differing settings={mismatch})")
    parent = RunLog.parent_manifest(resume, state["run_id"]) if state and "run_id" in state else None
    finalized_history = (parent.get("final_checkpoint_history") if parent and state.get("pending_final_eval")
                         and not finalizing and parent.get("status") == "completed" else None)
    if finalized_history and finalized_history["step"] != step:
        raise ValueError("Final evaluation history does not match checkpoint step")
    segment = state["segment"] + int(not finalizing) if state else 0
    log = RunLog(cfg, device, resume)
    metrics = TrainingMetrics([], cfg.num_envs)
    summary = {}
    c = None
    counters = dict(rl_updates=0, learner_updates=0, evaluation_transitions=0,
                    eval_seconds=0., checkpoint_seconds=0., wall_seconds=0., vector_calls=0)
    if state:
        counters.update(state["counters"])
    if finalized_history:
        counters.update(finalized_history["counters"])
    previous_wall = counters["wall_seconds"]
    rngs = {key: np.random.default_rng(derived_seed(cfg.seed, index))
            for index, key in enumerate(("warmup", "behavior", "optimize"), start=10)}
    diagnostics = Diagnostics()
    novelty = defaultdict(Moments)
    last_loss = state.get("last_loss") if state else None
    r = replay = agent = None
    saved_replay_info = state.get("replay_info", {}) if finalizing else {}
    check_path = log.path / "checkpoints" / "latest.pt"
    policy_path = log.path / "checkpoints" / "policy.pt"
    last_eval = state.get("last_evaluation_step") if state else None
    if finalized_history:
        last_eval = step
    last_logged = None
    committed_step = step if state else None
    status = "failed"
    error = None

    def elapsed():
        return previous_wall + perf_counter() - wall_origin

    def log_metrics():
        nonlocal last_logged
        current_time = elapsed()
        train_time = max(1e-9, current_time - counters["eval_seconds"] - counters["checkpoint_seconds"])
        row = dict(step=step, learning_transitions=max(0, step - cfg.warmup),
                   warmup_transitions=min(step, cfg.warmup), **metrics.summary(),
                   **(counters | {"wall_seconds": current_time}), training_seconds=train_time,
                   sps=step / train_time, fps=metrics.frames / train_time,
                   rl_updates_per_transition=counters["rl_updates"] / max(1, step),
                   rnd_updates=r.updates if r else 0, rnd_samples=r.samples if r else 0,
                   rnd_samples_per_transition=r.samples / max(1, step) if r else 0.)
        if replay is not None:
            row.update(replay_size=len(replay), replay_allocated_bytes=replay.allocated_bytes)
        else:
            row.update({k: v for k, v in saved_replay_info.items() if k != "replay_capacity"})
        if r and r.last_loss is not None:
            row.update(rnd_predictor_loss=r.last_loss, intrinsic_scale=r.reward.scale)
        for key, moments in novelty.items():
            row[key + "_mean"] = float(moments.mean)
            row[key + "_std"] = float(np.sqrt(moments.variance))
        novelty.clear()
        log.row("metrics", row | diagnostics.flush())
        last_logged = step

    def save_policy():
        checkpoint.atomic_save({"version": 1, "step": step, "config": asdict(cfg),
                                "actions": c.actions, "agent": agent.state_dict(),
                                "kind": "policy"}, policy_path)

    def save(pending_final_eval=False):
        nonlocal committed_step
        begin = perf_counter()
        log.flush()
        counters["wall_seconds"] = elapsed()
        payload = {
            "version": 1, "step": step, "segment": segment, "config": asdict(cfg),
            "actions": c.actions, "agent": agent.state_dict(),
            "optimizers": {k: v.state_dict() for k, v in agent.optimizers.items()},
            "rnd": r.state_dict() if r else None,
            "replay": replay.state_dict() if replay is not None and cfg.checkpoint_replay else None,
            "metrics": metrics.state_dict(), "counters": counters,
            "rng": checkpoint.rng_state(device, rngs), "last_loss": last_loss,
            "prefill_until": prefill_until, "collector_cursor": c.cursor,
            "last_evaluation_step": last_eval,
            "history_bytes": log.history_bytes(),
            "run_id": log.meta["run_id"], "device": str(device),
            "action_meanings": log.meta["action_meanings"],
            "source_sha256": log.meta["source_sha256"],
        }
        if pending_final_eval:
            payload.update(pending_final_eval=True, interval_diagnostics=vars(diagnostics),
                           interval_novelty={k: v.state_dict() for k, v in novelty.items()},
                           smoke_initial=(initial_agent, initial_rnd, initial_target),
                           replay_info=(dict(replay_size=len(replay), replay_capacity=replay.capacity,
                                             replay_allocated_bytes=replay.allocated_bytes)
                                        if replay is not None else {}))
        checkpoint.atomic_save(payload, check_path)
        committed_step = step
        save_policy()
        counters["checkpoint_seconds"] += perf_counter() - begin

    def run_evaluation(stoppable=False):
        begin = perf_counter()
        before = None
        if cfg.smoke:
            before = (fingerprint(agent), fingerprint(r.predictor) if r else None,
                      r.reward.moments.count if r else None,
                      len(replay) if replay is not None else None, agent.training)
        try:
            episodes = evaluate(agent, cfg, stop_requested=stop_requested) if stoppable else evaluate(agent, cfg)
        finally:
            counters["eval_seconds"] += perf_counter() - begin
        if cfg.smoke:
            after = (fingerprint(agent), fingerprint(r.predictor) if r else None,
                     r.reward.moments.count if r else None,
                     len(replay) if replay is not None else None, agent.training)
            if before != after:
                raise RuntimeError("Evaluation changed training state")
        counters["evaluation_transitions"] += sum(ep["transitions"] for ep in episodes)
        for ep in episodes:
            log.row("evaluations", dict(step=step, **ep))
        log.evaluation_scalar(step, [e["raw_return"] for e in episodes])
        return step

    def next_due(period):
        return (step // period + 1) * period if period else float("inf")

    try:
        eval_seeds = set(log.meta["evaluation_seeds"])
        seeds = [derived_seed(cfg.seed, 1, segment, stream) for stream in range(cfg.num_envs)]
        if len(set(seeds)) != len(seeds) or not eval_seeds.isdisjoint(seeds):
            raise ValueError("Derived training stream seeds collide with other streams or evaluation seeds")
        factory = lambda: make_atari(cfg.env_id, cfg.episode_cap)
        c = Collector(factory, seeds, cfg.episode_cap, room_id)
        log.meta.update(action_count=c.actions, action_meanings=c.envs[0].unwrapped.get_action_meanings(),
                        stream_seeds=seeds)
        json_write(log.path / "metadata.json", log.meta)
        metrics = TrainingMetrics(c.initial_rooms, cfg.num_envs)
        agent = AGENTS[cfg.algo](c.actions, cfg, device)
        if cfg.rnd:
            r = RND(cfg, device, derived_seed(cfg.seed, 2), derived_seed(cfg.seed, 3))
        if cfg.algo != "ppo" and not finalizing:
            replay = ReplayBuffer(cfg.replay_capacity, c.obs[0].shape)
        prefill_until = cfg.learning_starts
        if state:
            if (c.actions != state["actions"] or
                    state.get("action_meanings", log.meta["action_meanings"]) != log.meta["action_meanings"]):
                raise ValueError("Checkpoint action space mismatch")
            agent.load_state_dict(state["agent"])
            for key, optimizer in agent.optimizers.items():
                optimizer.load_state_dict(state["optimizers"][key])
            if r:
                r.load_state_dict(state["rnd"], new_segment=not finalizing)
            if replay is not None:
                if state["replay"] is not None:
                    replay.load_state_dict(state["replay"])
                    prefill_until = state["prefill_until"]
                else:
                    learned = step - cfg.warmup
                    prefill_until = learned + cfg.learning_starts
                    eligible = max(prefill_until, learned + cfg.batch_size)
                    freq = cfg.train_frequency
                    if (eligible + freq - 1) // freq * freq > cfg.total_timesteps - cfg.warmup:
                        raise ValueError("Remaining budget cannot refill replay and perform an update; "
                                         "restore a replay checkpoint or extend the budget explicitly")
            checkpoint.restore_rng(state["rng"], device, rngs)
            metrics.load_state_dict(state["metrics"])
            c.cursor = state["collector_cursor"]
            if not finalizing:
                metrics.coverage.observe(step, *c.initial_rooms)
            history = finalized_history["history_bytes"] if finalized_history else state.get("history_bytes")
            missing = (list(log.files) if "run_id" in state and parent is None
                       else log.copy_history(resume, step, history))
            log.meta.update(resume_mode="final_evaluation" if finalizing else "approximate_training",
                            resume_parent_run_id=state.get("run_id"), resume_parent_step=step,
                            resume_parent_device=state.get("device"),
                            resume_parent_source_sha256=state.get("source_sha256"),
                            resume_overrides={k: getattr(cfg, k) for k in sorted(RESUME_OVERRIDES)
                                              if getattr(cfg, k) != state["config"][k]},
                            resume_missing_history=missing)
            json_write(log.path / "metadata.json", log.meta)
        initial_agent = fingerprint(agent, trainable_only=True) if cfg.smoke else None
        initial_rnd = fingerprint(r.predictor) if cfg.smoke and r else None
        initial_target = fingerprint(r.target) if cfg.smoke and r else None
        if finalizing:
            initial_agent, initial_rnd, initial_target = state["smoke_initial"]
            vars(diagnostics).update(state["interval_diagnostics"])
            for label, saved in state["interval_novelty"].items():
                novelty[label].load_state_dict(saved)
        else:
            log.row("segments", dict(step=step, segment=segment, replay_restored=bool(
                state and state["replay"] is not None), prefill_until_learning_step=prefill_until))
        del state  # release any CPU replay arrays loaded from the checkpoint
        log_due, eval_due, save_due = (
            next_due(cfg.log_interval), next_due(cfg.eval_interval), next_due(cfg.checkpoint_interval))
        if step == 0:
            log_metrics()
        rollout, old_logp, rnd_rollout = [], [], []
        while step < cfg.total_timesteps:
            warm = step < cfg.warmup
            learned = max(0, step - cfg.warmup)
            n = min(cfg.num_envs, cfg.total_timesteps - step)
            if warm:
                n = min(n, cfg.warmup - step)
            elif replay is None:
                n = min(n, cfg.rollout_steps * cfg.num_envs - len(rollout))
            elif replay is not None:
                # Each optimizer event sees exactly the data available at its scheduled step.
                ends = [cfg.train_frequency - learned % cfg.train_frequency,
                        cfg.target_frequency - learned % cfg.target_frequency]
                if learned < prefill_until:
                    ends.append(prefill_until - learned)
                n = min(n, *ends)
            if cfg.eval_interval:
                n = min(n, int(eval_due - step))
            obs = np.stack([c.obs[stream] for stream in c.active(n)])
            random_policy = warm or (replay is not None and learned < prefill_until)
            if random_policy:
                rng = rngs["warmup" if warm else "behavior"]
                actions, logp = rng.integers(c.actions, size=n), None
            else:
                actions, logp = agent.act(obs, step=learned, rng=rngs["behavior"])
            if not warm and isinstance(agent, DQN):
                diagnostics.add({"epsilon": 1. if random_policy else agent.epsilon(learned)}, n)
            transitions = c.step(actions)
            counters["vector_calls"] += 1
            for t in transitions:
                step += 1
                episode = metrics.observe(step, t, warm)
                if episode:
                    log.row("episodes", episode)
                if replay is not None and not warm:
                    replay.add(t, step)
            bonuses = None
            if r:
                fresh = np.stack([t.next_obs[-1] for t in transitions])
                if warm:
                    r.warmup(fresh)
                    if step == cfg.warmup:
                        r.freeze()
                else:
                    raw, bonuses = r.collect(fresh, [t.stream for t in transitions])
                    novelty["bonus_collection_raw"].update(raw)
                    novelty["bonus_collection_normalized"].update(bonuses)
                    boundary = np.array([not t.mask_e for t in transitions])
                    for label, selection in (("boundary", boundary), ("ordinary", ~boundary)):
                        if selection.any():
                            novelty[f"bonus_{label}_normalized"].update(bonuses[selection])
            updated = False
            if not warm and replay is None:
                rollout.extend(transitions)
                old_logp.extend(logp)
                if bonuses is not None:
                    rnd_rollout.extend(bonuses)
                if len(rollout) >= cfg.rollout_steps * cfg.num_envs or step == cfg.total_timesteps:
                    before = step - cfg.warmup - len(rollout)
                    stats, updates = agent.optimize(rollout, old_logp, rnd_rollout,
                                                    before, rngs["optimize"])
                    rollout.clear()
                    old_logp.clear()
                    rnd_rollout.clear()
                    updated = True
            elif not warm:
                learned = step - cfg.warmup
                if (learned >= prefill_until and learned % cfg.train_frequency == 0 and
                        len(replay) >= cfg.batch_size):
                    batch = replay.sample(cfg.batch_size, rngs["optimize"], device)
                    bonus = r.replay_bonus(batch.next_obs) if r else None
                    stats, updates = agent.optimize(batch, bonus)
                    diagnostics.add({"replay_age": (step - batch.step).float().mean().item()})
                    if r:
                        values = bonus.cpu().numpy()
                        novelty["bonus_replay_normalized"].update(values)
                        novelty["bonus_replay_raw"].update(values * r.reward.scale)
                    updated = True
                if learned % cfg.target_frequency == 0:
                    agent.sync()
            if updated:
                counters["rl_updates"] += updates
                counters["learner_updates"] += 1
                last_loss = stats["loss"]
                diagnostics.add(stats)
            # Evaluation has no learner side effects and can use the current
            # policy at an exact budget, even during a pending PPO rollout.
            safe = not rollout and step >= cfg.warmup
            if step == cfg.total_timesteps:
                # Secure the finished training state before a possibly long
                # held-out evaluation. A restart can retry reporting alone.
                save(pending_final_eval=True)
                break
            if step >= eval_due:
                last_eval = run_evaluation()
                eval_due = next_due(cfg.eval_interval)
            stopping = safe and stop_requested()
            saving = safe and (step >= save_due or stopping)
            if (step >= log_due or saving) and last_logged != step:
                log_metrics()
                log_due = next_due(cfg.log_interval)
            if saving:
                save()
                save_due = next_due(cfg.checkpoint_interval)
            if stopping:
                status = "interrupted"
                error = "Stop requested; checkpointed at a safe collection/update boundary"
                break

        if step == cfg.total_timesteps:
            try:
                if stop_requested():
                    raise EvaluationStopped()
                last_eval = run_evaluation(stoppable=True)
            except EvaluationStopped:
                status = "interrupted"
                error = "Final evaluation interrupted; resume the committed checkpoint to retry reporting"
            else:
                log_metrics()
                if finalizing:
                    save_policy()
        if status != "interrupted" and cfg.smoke:
            summary["rl_parameters_changed"] = initial_agent != fingerprint(agent, trainable_only=True)
            if r:
                summary.update(rnd_predictor_changed=initial_rnd != fingerprint(r.predictor),
                               rnd_target_unchanged=initial_target == fingerprint(r.target))
            if (not summary["rl_parameters_changed"] or
                (r and not (summary["rnd_predictor_changed"] and summary["rnd_target_unchanged"]))):
                raise RuntimeError("Smoke run did not update the expected parameters")
        if status != "interrupted":
            status = "completed"
            if not finalizing:
                log.meta["final_checkpoint_history"] = {
                    "step": step, "history_bytes": log.history_bytes(),
                    "counters": counters | {"wall_seconds": elapsed()},
                }
    except BaseException as exc:
        status = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
        error = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        wall = elapsed()
        training = max(1e-9, wall - counters["eval_seconds"] - counters["checkpoint_seconds"])
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        summary.update(
            algorithm=cfg.algo, rnd=cfg.rnd, seed=cfg.seed, device=str(device),
            transitions=step, planned_transitions=cfg.total_timesteps,
            warmup_transitions=min(cfg.warmup, step), learning_transitions=max(0, step - cfg.warmup),
            **metrics.summary(), **(counters | {"wall_seconds": wall}), training_seconds=training,
            sps=step / training, fps=metrics.frames / training,
            rl_updates_per_transition=counters["rl_updates"] / max(1, step),
            coverage_auc=coverage_auc(metrics.coverage.events, step) if step else None,
            coverage_events=metrics.coverage.events, emulator_frame_source="ale_episode_frame_delta",
            rnd_updates=r.updates if r else 0, rnd_samples=r.samples if r else 0,
            rnd_samples_per_transition=r.samples / max(1, step) if r else 0.,
            last_loss=last_loss, last_evaluation_step=last_eval,
            replay_capacity=replay.capacity if replay is not None else saved_replay_info.get("replay_capacity", 0),
            replay_allocated_bytes=(replay.allocated_bytes if replay is not None else
                                    saved_replay_info.get("replay_allocated_bytes", 0)),
            checkpoint_exists=check_path.is_file(), policy_checkpoint_exists=policy_path.is_file(),
            last_committed_checkpoint_step=committed_step,
            error=error,
            peak_process_rss_bytes=rss * (1 if sys.platform == "darwin" else 1024),
        )
        try:
            if c is not None:
                c.close()
        finally:
            log.finish(status, summary)
    return log.path, summary | {"status": status}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--algo", choices=ALGORITHMS)
    for key in ("rnd", "smoke", "checkpoint_replay"):
        parser.add_argument("--" + key.replace("_", "-"), action=argparse.BooleanOptionalAction)
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"])
    for key in ("seed", "total_timesteps", "num_envs", "replay_capacity", "learning_starts",
                "eval_interval", "checkpoint_interval"):
        parser.add_argument("--" + key.replace("_", "-"), type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--env-id")
    parser.add_argument("--output-dir")
    args = vars(parser.parse_args(argv))
    path, resume, algo = (args.pop(k) for k in ("config", "resume", "algo"))
    overrides = {k: v for k, v in args.items() if v is not None}
    if resume and not path:
        cfg = None
        if algo is not None:
            overrides["algo"] = algo
    else:
        if not algo and path:
            with path.open() as file:
                contents = yaml.safe_load(file)
            if not isinstance(contents, dict):
                parser.error("--config must contain a YAML mapping")
            algo = contents.get("algo")
        cfg = load_config(algo or "ppo", path, args)
    if (cfg.algo if cfg else algo) == "ppo" and any(args[key] is not None
                                 for key in ("replay_capacity", "learning_starts", "checkpoint_replay")):
        parser.error("Replay CLI options are only available for DQN and Discrete SAC")
    requested = None

    def request_stop(signum, _frame):
        nonlocal requested
        requested = signum

    handlers = {sig: signal.signal(sig, request_stop) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        output, summary = train(cfg, resume, resume_overrides=overrides, show_config=True,
                                stop_requested=lambda: requested is not None)
    finally:
        for sig, previous in handlers.items():
            signal.signal(sig, previous)
    print(f"{summary['status'].capitalize()}: {output}", flush=True)
    return 128 + requested if requested is not None and summary["status"] == "interrupted" else 0


if __name__ == "__main__":
    raise SystemExit(main())
