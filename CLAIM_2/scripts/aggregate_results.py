"""Aggregate observed data; never treat episodes as independent training seeds."""
import argparse
import json
from itertools import product
from math import isfinite
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from common.metrics import coverage_auc
from common.utils import derived_seed

ALGORITHMS = ("ppo", "dqn", "discrete_sac")
SHARED = ("env_id", "episode_cap", "num_envs", "warmup", "gamma_e", "gamma_i", "w_e", "w_i",
          "rnd_lr", "rnd_interval", "rnd_batch_size", "rnd_sample_fraction", "rnd_obs_floor",
          "rnd_reward_floor", "eval_seed", "eval_episodes", "eval_interval", "smoke",
          "total_timesteps", "cpu_threads", "deterministic")
NON_METHOD = {"rnd", "seed", "device", "output_dir",
              "checkpoint_replay", "checkpoint_interval", "log_interval"}
EXECUTION = ("device", "cpu", "gpu", "platform", "torch", "torch_cuda", "python",
             "packages", "git_commit", "git_dirty_tracked", "source_sha256")


def reject_nonfinite(value):
    raise ValueError(f"non-finite JSON value: {value}")


def read_rows(path):
    with path.open() as file:
        return [json.loads(line, parse_constant=reject_nonfinite) for line in file]


def finite_number(x):
    return type(x) in (float, int) and isfinite(x)


def validated_logs(folder, cfg, run):
    """Completed status does not establish that the exported observations are intact."""
    horizon = run["transitions"]
    events = run["coverage_events"]
    previous_step, previous_count = -1, -1
    if not isinstance(events, list) or not events or events[0][0] != 0:
        raise ValueError("coverage must start at step zero")
    for step, count in events:
        if (type(step) is not int or type(count) is not int
                or not previous_step < step <= horizon or not previous_count < count <= 256):
            raise ValueError("invalid or out-of-order coverage event")
        previous_step, previous_count = step, count
    if run["unique_rooms"] != previous_count:
        raise ValueError("coverage events and final room count disagree")
    for key in ("first_new_room", "first_positive_reward"):
        step = run[key]
        if step is not None and (type(step) is not int or not 1 <= step <= horizon):
            raise ValueError(f"invalid {key}")
    if not all(finite_number(run[key]) and run[key] > 0 for key in ("wall_seconds", "sps")):
        raise ValueError("missing or invalid runtime")

    tables = {}
    for table in ("episodes", "metrics", "evaluations", "segments"):
        rows = tables[table] = read_rows(folder / f"{table}.jsonl")
        steps = [e["step"] for e in rows]
        if (any(type(t) is not int or not 0 <= t <= horizon for t in steps)
                or steps != sorted(steps)):
            raise ValueError(f"invalid row steps in {table}.jsonl")
        if table in ("episodes", "evaluations") and any(not finite_number(e["raw_return"]) for e in rows):
            raise ValueError(f"invalid raw return in {table}.jsonl")
    steps = [e["step"] for e in tables["metrics"]]
    if not steps or steps[0] != 0 or steps[-1] != horizon or len(set(steps)) != len(steps):
        raise ValueError("initial/final metrics missing or duplicate")
    if not tables["segments"] or tables["segments"][0]["step"] != 0:
        raise ValueError("initial segment missing")
    if len(tables["episodes"]) != run["episodes"]:
        raise ValueError("episode log and summary count disagree")
    ev = tables["evaluations"]
    expected_seeds = set(range(cfg["eval_seed"], cfg["eval_seed"] + cfg["eval_episodes"]))
    expected_steps = set(range(cfg["eval_interval"], horizon, cfg["eval_interval"])) if cfg["eval_interval"] else set()
    expected_steps.add(horizon)
    seen = {(e["step"], e["eval_seed"]) for e in ev}
    if len(seen) != len(ev):
        raise ValueError("duplicate evaluation observation")
    return tables, expected_seeds, expected_steps, seen


def aggregate(root, output, budget=None, seeds=None, grid_points=201,
              include_smoke=False, include_resumed=False):
    if grid_points < 2 or (budget is not None and budget <= 0):
        raise ValueError("grid_points must be at least 2 and budget must be positive")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    inventory, candidates = [], {}
    root = Path(root)
    folders = {path.parent for name in ("config.yaml", "metadata.json", "summary.json")
               for path in root.glob("MontezumaRevenge/*/*/seed_*/*/" + name)}
    folders.update(path.parent for path in root.rglob("metadata.json"))
    for folder in sorted(folders):
        configuration = folder / "config.yaml"
        row = dict(run=str(folder), status="unreadable", reason="")
        try:
            cfg = yaml.safe_load(configuration.read_text())
            if cfg.get("smoke", False) and not include_smoke:
                continue
            meta = json.loads((folder / "metadata.json").read_text(), parse_constant=reject_nonfinite)
            key = (meta["algorithm"], meta["rnd"], meta["seed"])
            if key[0] not in ALGORITHMS or type(key[1]) is not bool or type(key[2]) is not int:
                raise ValueError("invalid manifest algorithm, RND flag, or seed")
            if seeds is not None and key[2] not in seeds:
                continue
            row.update(algo=key[0], rnd=key[1], seed=key[2], status=meta["status"],
                       device=meta.get("device"), resumed=meta.get("resume_checkpoint") is not None)
            if key != (cfg["algo"], cfg["rnd"], cfg["seed"]):
                raise ValueError("config and manifest disagree on algorithm, RND flag, or seed")
            training_seeds = [derived_seed(key[2], 1, 0, stream) for stream in range(cfg["num_envs"])]
            evaluation_seeds = list(range(cfg["eval_seed"], cfg["eval_seed"] + cfg["eval_episodes"]))
            if not row["resumed"] and "stream_seeds" in meta and meta["stream_seeds"] != training_seeds:
                raise ValueError("training stream seeds disagree with the resolved run seed")
            if "evaluation_seeds" in meta and meta["evaluation_seeds"] != evaluation_seeds:
                raise ValueError("evaluation seeds disagree with the resolved config")
            summary_path = folder / "summary.json"
            if not summary_path.exists():
                row["reason"] = "missing summary / incomplete"
                continue
            run = json.loads(summary_path.read_text(), parse_constant=reject_nonfinite)
            row.update(observed_transitions=run["transitions"], detail=run.get("error"),
                       summary_status=run["status"])
            if (row["status"] != "completed" or run["status"] != "completed"
                    or run["transitions"] != run["planned_transitions"]):
                row["reason"] = "not a completed run"
                continue
            if row["resumed"] and not include_resumed:
                row["reason"] = "approximate continuation; excluded from uninterrupted cohort"
                continue
            if budget is not None and run["transitions"] < budget:
                row["reason"] = "completed below requested horizon"
                continue
            if (type(run["transitions"]) is not int or run["transitions"] <= 0
                    or run["planned_transitions"] != cfg["total_timesteps"]
                    or key != (run["algorithm"], run["rnd"], run["seed"])
                    or run["device"] != meta["device"]):
                raise ValueError("completed summary disagrees with config or manifest")
            tables, held_out, eval_steps, seen = validated_logs(folder, cfg, run)
            if not row["resumed"] and seen != set(product(eval_steps, held_out)):
                raise ValueError("evaluation log is missing a scheduled episode or contains an unexpected one")
            candidates.setdefault(key, []).append((row, cfg, run, tables, meta))
        except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError, yaml.YAMLError) as exc:
            row["reason"] = f"invalid run artifacts: {exc}"
        finally:
            if row["reason"] or "algo" in row:
                inventory.append(row)
    for records in candidates.values():
        if len(records) > 1:
            for row, *_ in records:
                row["reason"] = "duplicate completed cell/seed; select one cohort explicitly"
    chosen = [records[0] for records in candidates.values() if len(records) == 1]
    wanted = seeds if seeds is not None else sorted({row["seed"] for row in inventory if "seed" in row})
    for algo, rnd, seed in product(ALGORITHMS, (False, True), wanted):
        if not any((x.get("algo"), x.get("rnd"), x.get("seed")) == (algo, rnd, seed) for x in inventory):
            inventory.append(dict(algo=algo, rnd=rnd, seed=seed, status="missing",
                                  reason="no run directory", run=None))
    if chosen:
        first = chosen[0][1]
        first_meta = chosen[0][4]
        protocol_mismatch = any(any(cfg.get(key) != first.get(key) for key in SHARED)
                                or any(meta.get(key) != first_meta.get(key) for key in EXECUTION)
                                for _, cfg, _, _, meta in chosen)
        per_algo = {}
        for row, cfg, _, _, _ in chosen:
            settings = {k: v for k, v in cfg.items() if k not in NON_METHOD}
            old = per_algo.setdefault(row["algo"], settings)
            protocol_mismatch |= settings != old
        if protocol_mismatch:
            for row, *_ in chosen:
                row["reason"] = "incompatible research protocols; select a homogeneous cohort"
            chosen = []
    pd.DataFrame(inventory, columns=list(dict.fromkeys(
        ["algo", "rnd", "seed", "status", "reason", "run"] + [k for row in inventory for k in row]
    ))).to_csv(output / "inventory.csv", index=False)
    if not chosen:
        raise ValueError(f"No eligible runs. See {output / 'inventory.csv'}")
    horizon = budget if budget is not None else min(run["transitions"] for _, _, run, _, _ in chosen)
    grid = np.unique(np.linspace(0, horizon, grid_points, dtype=np.int64))
    exact_grid = np.union1d(grid, [t for _, _, run, _, _ in chosen for t, _ in run["coverage_events"]
                                  if t <= horizon]).astype(np.int64)
    bin_steps = set(grid)
    runs, curves, returns, diagnostics, evaluations = [], [], [], [], []
    for row, cfg, run, tables, _ in chosen:
        key = {k: row[k] for k in ("algo", "rnd", "seed")}
        events = np.asarray(run["coverage_events"], dtype=np.int64)
        values = events[np.searchsorted(events[:, 0], exact_grid, side="right") - 1, 1]
        curves.extend(dict(key, step=int(t), rooms=int(v), is_bin=t in bin_steps)
                      for t, v in zip(exact_grid, values))
        first_reward = run["first_positive_reward"]
        first_room = run["first_new_room"]
        first_reward = first_reward if first_reward is not None and first_reward <= horizon else None
        first_room = first_room if first_room is not None and first_room <= horizon else None
        runs.append(dict(key, horizon=horizon, coverage_auc=coverage_auc(events, horizon),
                         final_rooms=int(values[-1]), wall_seconds=run["wall_seconds"], sps=run["sps"],
                         observed_transitions=run["transitions"], device=row["device"],
                         resumed=row["resumed"], first_positive_reward=first_reward,
                         first_positive_reward_censored=first_reward is None,
                         first_new_room=first_room, first_new_room_censored=first_room is None))
        # Bin episodes within each run first. Empty bins remain absent, not zero.
        bins = {}
        for event in tables["episodes"]:
            if event["step"] <= horizon:
                end = int(grid[np.searchsorted(grid, event["step"])])
                bins.setdefault(end, []).append(event["raw_return"])
        returns.extend(dict(key, step=end, raw_return=float(np.mean(scores)), episodes=len(scores))
                       for end, scores in sorted(bins.items()))
        diagnostics.extend(dict(key, **entry) for entry in tables["metrics"]
                           if entry["step"] <= horizon)
        evaluations.extend(dict(key, **entry) for entry in tables["evaluations"]
                           if entry["step"] <= horizon)

    def save(name, records, cols=None):
        df = pd.DataFrame(records, columns=cols)
        df.to_csv(output / (name + ".csv"), index=False)
        return df

    df = save("runs", runs)
    save("coverage", curves)
    save("returns", returns, ["algo", "rnd", "seed", "step", "raw_return", "episodes"])
    save("diagnostics", diagnostics, None if diagnostics else ["algo", "rnd", "seed", "step"])
    save("evaluations", evaluations, None if evaluations else ["algo", "rnd", "seed", "step"])
    on = df[df.rnd].set_index(["algo", "seed"])["coverage_auc"]
    off = df[~df.rnd].set_index(["algo", "seed"])["coverage_auc"]
    paired = (on - off).rename("delta_auc").dropna().reset_index()
    paired.to_csv(output / "paired.csv", index=False)
    pivot = paired.pivot(index="seed", columns="algo", values="delta_auc")
    contrasts = []
    for algo in ("dqn", "discrete_sac"):
        if algo in pivot and "ppo" in pivot:
            for seed, diff in (pivot[algo] - pivot["ppo"]).dropna().items():
                contrasts.append(dict(contrast=f"{algo}-ppo", seed=seed, delta_auc=diff))
    contrast_df = save("contrasts", contrasts, ["contrast", "seed", "delta_auc"])
    for name, table, column in (("paired_summary", paired, "algo"),
                                ("contrast_summary", contrast_df, "contrast")):
        table.groupby(column)["delta_auc"].agg(["mean", "std", "count"]).rename(
            columns={"count": "n"}).to_csv(output / (name + ".csv"))
    print(f"{len(chosen)} eligible runs at common horizon {horizon}; "
          f"{len(paired)} within-algorithm pairs. Inventory: {output / 'inventory.csv'}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--budget", type=int)
    p.add_argument("--seeds", type=int, nargs="+")
    p.add_argument("--grid-points", type=int, default=201)
    p.add_argument("--include-smoke", action="store_true")
    p.add_argument("--include-resumed", action="store_true")
    args = p.parse_args(argv)
    if args.budget is not None and args.budget <= 0:
        p.error("--budget must be positive")
    aggregate(args.root, args.output, args.budget, args.seeds, args.grid_points,
              args.include_smoke, args.include_resumed)


if __name__ == "__main__":
    main()
