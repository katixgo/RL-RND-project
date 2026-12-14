"""The RoomChain experiments: how RND's performance changes when one feature of the environment changes.

    uv run python experiments.py list                     # every run and its command, starts nothing
    uv run python experiments.py run --suite sequence     # run one experiment, one run after the other
    uv run python experiments.py run --index 0            # only run number 0 of the list
    uv run python experiments.py report                   # results so far: table, CSV and one plot per experiment

Each experiment (suite) is a ladder: one feature goes from easy to hard, everything else stays fixed.
  sparsity         4 rooms; reward at every door / every 2nd door / at the goal only
  sequence         2, 3, 4, 8 rooms; reward at the goal only
  detour           4 rooms; 0, 4, 12 useless rooms beside the chain; reward at the goal only
  detour_rewarded  (optional) as detour, with a reward at every door
  keys             (optional) 4 rooms with locked doors; rewards for doors and keys / doors / goal only
A configuration that is part of several ladders (4 rooms, goal only) is run once.

`run` skips finished runs and resumes interrupted ones, so the same command can be repeated. Don't
start the same run twice at the same time. --parallel N trains N runs at once on one GPU (a single
run leaves most of it idle; each needs about one CPU core and 3 GB of memory). --data DIR puts
runs/, checkpoints/ and logs/ in DIR, e.g. storage that outlives a cluster job. Options after `--` go to ppo_rnd.py (e.g. -- --device cpu).
"""

import argparse
import csv
import glob
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

from minigrid_env import ROOMCHAIN_ID, make_config, make_env

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = ROOT  # where runs/, checkpoints/ and logs/ are (--data)


def detour_ladder(**fixed):
    sizes = [(0, 1), (4, 1), (4, 3)]  # (dead ends, rooms per dead end)
    return [(str(d * depth), dict(num_rooms=4, detours=d, detour_depth=depth, **fixed)) for d, depth in sizes]


# Suite -> (x axis of the plot, [(level, RoomChain settings = minigrid_env.MiniGridConfig fields)]), easy to hard
SUITES = {
    "sparsity": ("Extrinsic reward at", [
        ("every door", dict(num_rooms=4, reward_every=1)),
        ("every 2nd", dict(num_rooms=4, reward_every=2)),
        ("goal only", dict(num_rooms=4)),
    ]),
    "sequence": ("Number of rooms", [(str(n), dict(num_rooms=n)) for n in (2, 3, 4, 8)]),
    "detour": ("Useless rooms", detour_ladder()),
    "detour_rewarded": ("Useless rooms (reward at every door)", detour_ladder(reward_every=1)),
    "keys": ("Extrinsic reward at (locked doors)", [
        ("doors + keys", dict(num_rooms=4, keys=True, reward_every=1, key_rewards=True)),
        ("doors", dict(num_rooms=4, keys=True, reward_every=1)),
        ("goal only", dict(num_rooms=4, keys=True)),
    ]),
}
DEFAULT_SUITES = ["sparsity", "sequence", "detour"]

# The README's "Standard settings for grid-world runs", no sticky actions (as in the pilots)
COMMON = ["--env-id", ROOMCHAIN_ID, "--num-envs", "32", "--vector-mode", "sync",
          "--update-proportion", "1.0", "--original-code", "--mg-sticky-prob", "0"]
ALGOS = {"rnd": [], "ppo": ["--int-coef", "0"]}  # ppo: the baseline without intrinsic reward


def config_name(settings: dict) -> str:
    """Short unique name; equal environments get equal names, so shared configurations run once."""
    name = f"r{settings['num_rooms']}"
    if settings.get("reward_every"):
        name += f"_every{settings['reward_every']}"
    if settings.get("detours"):
        name += f"_det{settings['detours']}x{settings['detour_depth']}"
    if settings.get("keys"):
        name += "_keysfound" if settings.get("key_rewards") else "_keys"
    return name


CONFIGS = {config_name(s): s for _, levels in SUITES.values() for _, s in levels}


def config_flags(settings: dict) -> list[str]:
    flags = []
    for key, value in settings.items():
        flags += ["--mg-" + key.replace("_", "-"), str(value)]
    return flags


def exp_name(config: str, algo: str, steps: int) -> str:
    return f"exp_{config}_{algo}_{steps}"  # with the step count, so runs of different length stay apart


def make_jobs(suites, algos, seeds) -> list[tuple[str, str, int]]:
    """(configuration, algorithm, seed) of every run, without duplicates."""
    configs = dict.fromkeys(config_name(s) for suite in suites for _, s in SUITES[suite][1])
    # seed first, so a batch that is cut short still has every configuration once
    return [(c, a, s) for s in seeds for c in configs for a in algos]


def command(config: str, algo: str, seed: int, steps: int) -> list[str]:
    return ["ppo_rnd.py", *COMMON, *config_flags(CONFIGS[config]), *ALGOS[algo], "--seed", str(seed),
            "--total-timesteps", str(steps), "--exp-name", exp_name(config, algo, steps)]


def run_dirs(parent: str, config: str, algo: str, seed: int, steps: int) -> list[str]:
    """Directories of this run in runs/ or checkpoints/, oldest first (names end in the start time)."""
    pattern = f"{ROOMCHAIN_ID}__{exp_name(config, algo, steps)}__{seed}__*"
    return sorted(glob.glob(os.path.join(glob.escape(DATA), parent, pattern)))


# ---------------------------------------------------------------- running
def saved_checkpoint(config, algo, seed, steps) -> tuple[str | None, bool]:
    """(newest checkpoint of this run or None, whether the run is finished)."""
    import torch

    for directory in reversed(run_dirs("checkpoints", config, algo, seed, steps)):
        path = os.path.join(directory, "latest.pt")
        if os.path.exists(path):
            state = torch.load(path, map_location="cpu", weights_only=False)
            return path, state["update"] >= state["args"]["num_iterations"]
    return None, False


def run_one(label, job, steps, extra, env) -> bool:
    """One run from start to end in its own process; True if it finished without an error."""
    checkpoint, finished = saved_checkpoint(*job, steps)
    if finished:
        print(f"{label}: already finished, skipped", flush=True)
        return True
    args = ["--resume", checkpoint, "--vector-mode", "sync"] if checkpoint else command(*job, steps)[1:]
    config, algo, seed = job
    log = os.path.join(DATA, "logs", f"{exp_name(config, algo, steps)}__{seed}.log")
    print(f"{label}: {'resuming' if checkpoint else 'starting'}, output in {log}", flush=True)
    script = os.path.join(ROOT, "ppo_rnd.py")  # it writes runs/ and checkpoints/ into its working directory
    with open(log, "a", encoding="utf-8") as out:
        code = subprocess.run([sys.executable, script, *args, *extra], cwd=DATA, env=env,
                              stdout=out, stderr=out).returncode
    if code != 0:  # go on with the others; report at the end
        print(f"{label}: FAILED (exit code {code}), see the log", flush=True)
    return code == 0


def run(jobs, steps, index, extra, parallel):
    if index is not None:
        jobs = [jobs[index]]
    os.makedirs(os.path.join(DATA, "logs"), exist_ok=True)
    env = dict(os.environ, PYTHONUNBUFFERED="1")  # so the logs show progress while a run is going
    if parallel > 1:
        env["OMP_NUM_THREADS"] = "1"  # otherwise every run starts a thread per core
    labels = [f"[{i}/{len(jobs)}] {c} {a} seed {s}" for i, (c, a, s) in enumerate(jobs, start=1)]
    with ThreadPoolExecutor(parallel) as pool:
        ok = list(pool.map(lambda label, job: run_one(label, job, steps, extra, env), labels, jobs))
    failed = [label for label, fine in zip(labels, ok) if not fine]
    if failed:
        raise SystemExit(f"{len(failed)} of {len(jobs)} runs failed:\n" + "\n".join(failed))


# ---------------------------------------------------------------- results
COLUMNS = {  # column -> meaning ("late" = over the last 10% of the training steps)
    "config": "configuration", "algo": "rnd or ppo", "seed": "seed",
    "steps_done": "training steps so far", "finished": "whether the run is complete",
    "success": "late: share of episodes that reach the goal",
    "learning_speed": "success rate averaged over the whole training (1 = solved from the start, 0 = never)",
    "steps_to_half": "training steps until the success rate first reaches 0.5",
    "progress": "late: how far along the chain episodes get (0 = first room, 1 = last room)",
    "score": "late: return / highest possible return",
    "explored": "late: distinct cells visited per episode / cells of the chain (detours can push it above 1)",
    "score_per_explored": "score / explored",
    "detour_share": "late: share of the steps spent in useless rooms",
}


def summarize(config: str, algo: str, seed: int, steps: int) -> dict | None:
    """Results of one run; None if it has no data yet."""
    import numpy as np
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    directories = run_dirs("runs", config, algo, seed, steps)
    if not directories:
        return None
    events = EventAccumulator(directories[-1], size_guidance={"scalars": 0})
    events.Reload()
    tags = set(events.Tags()["scalars"])
    if "minigrid/episode_success" not in tags:
        return None
    done = max(e.step for e in events.Scalars("charts/learning_rate" if "charts/learning_rate" in tags
                                              else "minigrid/episode_success"))

    def curve(tag):
        scalars = events.Scalars(tag) if tag in tags else []
        return np.array([e.step for e in scalars]), np.array([e.value for e in scalars])

    def late(tag):
        at, values = curve(tag)
        values = values[at >= 0.9 * done] if len(values) else values
        return float(values.mean()) if len(values) else float("nan")

    # success rate in 100 equal pieces of the training, so that the many short episodes of a
    # solved phase don't outweigh the few long ones before it
    at, success = curve("minigrid/episode_success")
    edges = np.linspace(0, done, 101)
    pieces = [success[(at > a) & (at <= b)] for a, b in zip(edges, edges[1:])]
    rates = [(b, p.mean()) for b, p in zip(edges[1:], pieces) if len(p)]
    half = next((int(b) for b, rate in rates if rate >= 0.5), None)

    settings = CONFIGS[config]
    env = make_env(ROOMCHAIN_ID, make_config(ROOMCHAIN_ID, sticky_prob=0.0, **settings))
    rooms = settings["num_rooms"]
    chain_cells = 25 * rooms + rooms - 1  # 5 x 5 per room, plus the doors
    score = late("charts/episodic_return") / env.unwrapped.max_return()
    # reward over training, as a share of the maximum, averaged in 500 equal pieces of the training
    at_r, returns = curve("charts/episodic_return")
    fine = np.linspace(0, done, 501)
    reward_curve = [(b / 1e6, float(returns[(at_r > a) & (at_r <= b)].mean()) / env.unwrapped.max_return())
                    for a, b in zip(fine, fine[1:]) if ((at_r > a) & (at_r <= b)).any()]
    explored = late("minigrid/episode_cells") / chain_cells
    return {
        "config": config, "algo": algo, "seed": seed, "steps_done": done,
        "finished": done >= steps // 4096 * 4096,
        "success": late("minigrid/episode_success"),
        "learning_speed": float(np.mean([rate for _, rate in rates])),
        "steps_to_half": half,
        "progress": (late("minigrid/episode_furthest_room") - 1) / (rooms - 1),
        "score": score,
        "explored": explored,
        "score_per_explored": score / explored,
        "detour_share": late("minigrid/episode_detour_share") if settings.get("detours") else 0.0,
        "_reward_curve": reward_curve,  # for the reward plot only, not written to the CSV
    }


COLORS = {"rnd": "#2a78d6", "ppo": "#eb6834"}  # colour-blind safe pair
LABELS = {"rnd": "PPO + RND", "ppo": "PPO without RND"}
PANELS = {
    "success": "Success rate at the end",
    "learning_speed": "Learning speed\n(mean success rate over training)",
    "progress": "Progress along the chain\n(0 = first room, 1 = last room)",
    "score": "Reward at the end\n(share of the maximum)",
    "detour_share": "Share of steps in useless rooms",
    "score_per_explored": "Score / exploration",
    "steps_to_half": "Steps until 50% success\n(millions; lower = faster; top = never)",
}


def plot(suite: str, results: list[dict], path: str):
    """One panel per measure; x = the ladder from easy to hard; dots = seeds, line = their mean."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    xlabel, levels = SUITES[suite]
    # The same three measures, in the same order and on the same y-axes, for every experiment,
    # so the figures can be compared side by side.
    measures = ["steps_to_half", "learning_speed", "success"]
    fig, axes = plt.subplots(1, len(measures), figsize=(4.2 * len(measures), 4), squeeze=False)
    for ax, measure in zip(axes[0], measures):
        for algo, shift in (("rnd", -0.05), ("ppo", 0.05)):  # shifted so equal values stay visible
            xs, means = [], []
            for x, (_, settings) in enumerate(levels):
                rows = [r for r in results if r["config"] == config_name(settings) and r["algo"] == algo]
                if measure == "steps_to_half":  # never reached 50%: counted as the whole training
                    values = [(r[measure] if r[measure] is not None else r["steps_done"]) / 1e6 for r in rows]
                else:  # NaN is left out
                    values = [r[measure] for r in rows if r[measure] == r[measure]]
                if values:
                    ax.scatter([x + shift] * len(values), values, s=36, color=COLORS[algo], alpha=0.5,
                               linewidths=0, clip_on=False, zorder=3)
                    xs.append(x + shift)
                    means.append(sum(values) / len(values))
            if xs:
                ax.plot(xs, means, color=COLORS[algo], linewidth=2, label=LABELS[algo], clip_on=False)
        ax.set_title(PANELS[measure], fontsize=10, color="#191919")
        ax.set_xticks(range(len(levels)), [level for level, _ in levels], fontsize=8)
        ax.set_xlim(-0.3, len(levels) - 0.7)
        ax.set_xlabel(xlabel, color="#666666")
        if measure == "score_per_explored":
            ax.set_ylim(bottom=0)
        elif measure == "steps_to_half":  # fixed, not from the data, so all figures share it
            ax.set_ylim(0, 5)
        else:
            ax.set_ylim(0, 1)
        ax.grid(axis="y", color="#e7e7e7", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(colors="#666666", length=0)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", ncols=2, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(path, dpi=150)
    plt.close(fig)


SMOOTHING = 0.8  # same formula as TensorBoard's "Smoothing" slider
SEED_STYLES = ["-", "--", ":", "-."]  # seed 1, 2, 3, 4


def smooth(values, weight=SMOOTHING):
    """TensorBoard's smoothing: an exponential moving average, corrected at the start."""
    out, last = [], 0.0
    for n, value in enumerate(values, 1):
        last = last * weight + (1 - weight) * value
        out.append(last / (1 - weight**n))
    return out


def plot_reward(suite: str, results: list[dict], path: str):
    """Reward over training: one small panel per setting of the suite (RND, mean over seeds),
    raw values faint and the smoothed curve on top, as in TensorBoard."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    xlabel, levels = SUITES[suite]
    fig, axes = plt.subplots(1, len(levels), figsize=(3.4 * len(levels), 3.4), sharey=True, squeeze=False)
    end = max(r["steps_done"] for r in results) / 1e6
    for ax, (level, settings) in zip(axes[0], levels):
        runs = sorted((r for r in results if r["config"] == config_name(settings) and r["algo"] == "rnd"),
                      key=lambda r: r["seed"])
        for r, style in zip(runs, SEED_STYLES):  # one line per seed: an average would hide a run that failed
            if r["_reward_curve"]:
                steps, values = zip(*r["_reward_curve"])
                ax.plot(steps, values, color="#257de0", alpha=0.2, linewidth=1, linestyle=style)
                ax.plot(steps, smooth(values), color="#257de0", linewidth=2, linestyle=style, label=f"seed {r['seed']}")
        ax.set_title(f"{xlabel}: {level}", fontsize=10, color="#191919")
        ax.set_xlabel("Training steps (millions)", color="#666666", fontsize=9)
        ax.set_ylim(0, 1.02)
        ax.set_xlim(0, end)
        ax.grid(axis="y", color="#e7e7e7", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(colors="#666666", length=0)
    axes[0][0].set_ylabel("Reward (share of the maximum)", color="#666666", fontsize=9)
    fig.suptitle("Reward during training (PPO + RND). Faint: raw; bold: smoothed as in TensorBoard",
                 fontsize=10, color="#191919", x=0.01, ha="left")
    handles, labels = axes[0][0].get_legend_handles_labels()
    if len(handles) > 1:
        fig.legend(handles, labels, loc="upper right", ncols=len(handles), frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def write_tables(suites, results, steps, out):
    """configurations.md and configurations.tex: one row per setting of each experiment, with its results."""
    header = ["Experiment", "Setting", "Run", "Rooms", "Useless rooms", "Reward at", "Max. reward",
              "Success at end", "Steps to 50% success", "Reward at end"]
    rows = []
    for suite in suites:
        for level, settings in SUITES[suite][1]:
            name = config_name(settings)
            env = make_env(ROOMCHAIN_ID, make_config(ROOMCHAIN_ID, sticky_prob=0.0, **settings))
            every = settings.get("reward_every")
            reward_at = {1: "every door + goal", 2: "every 2nd door + goal"}.get(every, "goal only")
            if settings.get("keys"):
                reward_at += " (locked doors" + (", key rewards)" if settings.get("key_rewards") else ")")
            done = [r for r in results if r["config"] == name and r["algo"] == "rnd" and r["finished"]]
            mean = lambda key: sum(r[key] for r in done) / len(done) if done else None  # noqa: E731
            half = [r["steps_to_half"] for r in done]
            rows.append([
                suite, level, name, str(settings["num_rooms"]),
                str(settings.get("detours", 0) * settings.get("detour_depth", 1)), reward_at,
                f"{env.unwrapped.max_return():g}",
                "-" if mean("success") is None else f"{mean('success'):.0%}",
                "-" if not half else " / ".join("never" if h is None else f"{h / 1e6:.2f}M" for h in half),
                "-" if mean("score") is None else f"{mean('score'):.0%}",
            ])
    seeds = sorted({r["seed"] for r in results})
    note = (f"All runs: PPO + RND, {steps / 1e6:g}M steps, 32 environments, no sticky actions, "
            f"seed{'s' if len(seeds) > 1 else ''} {', '.join(map(str, seeds))}. "
            "Success and reward at the end: mean over the last 10% of training and over the seeds; "
            "reward as a share of the maximum. Steps to 50% success: one value per seed.")
    with open(os.path.join(out, "configurations.md"), "w", encoding="utf-8") as f:
        f.write("| " + " | ".join(header) + " |\n|" + "---|" * len(header) + "\n")
        f.writelines("| " + " | ".join(row) + " |\n" for row in rows)
        f.write(f"\n{note}\n")
    tex = lambda s: s.replace("%", r"\%").replace("_", r"\_")  # noqa: E731
    with open(os.path.join(out, "configurations.tex"), "w", encoding="utf-8") as f:
        f.write("% needs \\usepackage{booktabs}\n\\begin{table}[ht]\n\\centering\\small\n")
        f.write("\\begin{tabular}{" + "l" * 3 + "r" * 2 + "l" + "r" * 4 + "}\n\\toprule\n")
        f.write(" & ".join(map(tex, header)) + " \\\\\n\\midrule\n")
        for i, row in enumerate(rows):
            if i and row[0] != rows[i - 1][0]:
                f.write("\\midrule\n")
            f.write(" & ".join(map(tex, row)) + " \\\\\n")
        f.write(f"\\bottomrule\n\\end{{tabular}}\n\\caption{{{tex(note)}}}\n\\label{{tab:configurations}}\n\\end{{table}}\n")


def report(suites, jobs, steps, out):
    results = [r for job in jobs if (r := summarize(*job, steps))]
    if not results:
        raise SystemExit("no results yet (runs/ has no run of these experiments with this --steps)")
    out = os.path.join(ROOT, out)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "experiments.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, list(COLUMNS), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)

    def show(value):
        if value is None or value != value:
            return "-"
        return f"{value:.3f}" if isinstance(value, float) else str(value)

    print("".join(f"{c:>19s}" for c in COLUMNS))
    for r in results:
        print("".join(f"{show(r[c]):>19s}" for c in COLUMNS))
    finished = [r for r in results if r["finished"]]
    print(f"\n{len(finished)} of {len(jobs)} runs finished, {len(results) - len(finished)} unfinished (not plotted)")
    for suite in suites:
        wanted = {config_name(s) for _, s in SUITES[suite][1]}
        rows = [r for r in finished if r["config"] in wanted]
        if rows:
            plot(suite, rows, os.path.join(out, f"{suite}.png"))
            print(f"saved {os.path.join(out, suite + '.png')}")
            plot_reward(suite, rows, os.path.join(out, f"{suite}_reward.png"))
            print(f"saved {os.path.join(out, suite + '_reward.png')}")
    print(f"saved {os.path.join(out, 'experiments.csv')}")
    write_tables(suites, results, steps, out)
    print(f"saved {os.path.join(out, 'configurations.md')} and configurations.tex")


def main():
    argv, extra = sys.argv[1:], []
    if "--" in argv:
        split = argv.index("--")
        argv, extra = argv[:split], argv[split + 1 :]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=["list", "run", "report"])
    parser.add_argument("--suite", nargs="+", choices=list(SUITES), default=DEFAULT_SUITES)
    parser.add_argument("--algos", nargs="+", choices=list(ALGOS), default=["rnd"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[1])
    parser.add_argument("--steps", type=int, default=5_000_000,
                        help="training steps per run; keep it the same for all runs you compare")
    parser.add_argument("--index", type=int, help="run: only this number of the list (e.g. for a cluster job array)")
    parser.add_argument("--parallel", type=int, default=1, help="run: number of runs at the same time")
    parser.add_argument("--data", default=ROOT, help="folder for runs/, checkpoints/ and logs/")
    parser.add_argument("--out", default="results/experiments", help="report: folder for the CSV and the plots")
    args = parser.parse_args(argv)
    if args.parallel < 1:
        parser.error("--parallel must be at least 1")
    global DATA
    DATA = os.path.abspath(args.data)
    jobs = make_jobs(args.suite, args.algos, args.seeds)
    if args.action == "list":
        for i, job in enumerate(jobs):
            print(f"{i:3d}  uv run python {' '.join(command(*job, args.steps))}")
        hours = len(jobs) * args.steps / 1000 / 3600
        print(f"\n{len(jobs)} runs of {args.steps:,} steps: about {hours:.0f} hours at 1000 steps/s")
    elif args.action == "run":
        run(jobs, args.steps, args.index, extra, args.parallel)
    else:
        report(args.suite, jobs, args.steps, args.out)


if __name__ == "__main__":
    main()
