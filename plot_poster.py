"""Poster plots and tables of the final runs (Montezuma's Revenge and the 3-room RoomChain).

Reads the TensorBoard files in runs/ (nothing is changed there) and writes to results/:
  poster_montezuma_se.png        Montezuma: mean episodic return over agent steps, RND and PPO, 3 seeds
  poster_chain_n3_se_5seeds.png  RoomChain, 3 rooms: success rate over agent steps, RND and PPO, 5 seeds
  poster_chain_n3.png            the same RoomChain runs with one thin line per seed
  montezuma_results.md           Montezuma: mean return in the last 25% of the steps and rooms found
  chain_n3_reach.md              RoomChain: share of episodes that reach room 2, room 3 and the goal

How the two "_se" plots are calculated: training is split into 40 equal step intervals. Per seed, the
values of all episodes that end in an interval are averaged. The line is the mean over the seeds; the
band is the mean plus and minus the standard error (sample standard deviation with n - 1, divided by
the square root of n, where n is the number of seeds).

The run folders must be in runs/ (it is git-ignored, so copy them there first). Run it with:
    uv run python plot_poster.py
Reading the 16 runs takes a few minutes.
"""

import glob
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator  # noqa: E402

RUNS_DIR = "runs"
OUT_DIR = "results"
INTERVALS = 40  # step intervals of the "_se" plots
WINDOW = 100_000  # agent steps per point of the per-seed plot

# method -> (experiment name, seed) of its runs. RoomChain RND seed 1 is scale_n3_rnd (same settings).
MONTEZUMA = {
    "PPO": [("report_ppo", seed) for seed in (1, 2, 3)],
    "RND": [("report_rnd", seed) for seed in (1, 2, 3)],
}
CHAIN = {
    "PPO": [("report_chain_n3_ppo", seed) for seed in (1, 2, 3, 4, 5)],
    "RND": [("scale_n3_rnd", 1)] + [("report_chain_n3_rnd", seed) for seed in (2, 3, 4, 5)],
}
COLOR = {"RND": "#257de0", "PPO": "#f47230"}  # blue, orange
INK, INK_SOFT, GRID, AXIS, SHADE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#efefef"
FONT_SIZE = 18


# ---------------------------------------------------------------------------------------------------
# Reading the runs
# ---------------------------------------------------------------------------------------------------


def load(env_id: str, exp: str, seed: int, tags: list[str]) -> dict:
    """One run: its last logged step and, per tag, the steps and values of all logged points."""
    found = glob.glob(os.path.join(RUNS_DIR, f"{env_id}__{exp}__{seed}__*"))
    assert len(found) == 1, f"expected one run folder for {env_id} {exp} seed {seed} in {RUNS_DIR}/, found {found}"
    acc = EventAccumulator(found[0], size_guidance={"scalars": 0})
    acc.Reload()
    run = {"exp": exp, "seed": seed, "last_step": acc.Scalars("losses/entropy")[-1].step}
    for tag in tags:
        events = acc.Scalars(tag)
        run[tag] = (np.array([e.step for e in events]), np.array([e.value for e in events]))
    print(f"read {os.path.basename(found[0])}", flush=True)
    return run


def load_group(env_id: str, group: dict, tags: list[str]) -> dict:
    data = {method: [load(env_id, exp, seed, tags) for exp, seed in runs] for method, runs in group.items()}
    last = {run["last_step"] for runs in data.values() for run in runs}
    assert len(last) == 1, f"the runs of {env_id} differ in length: {sorted(last)}"
    return data


def total_steps(data: dict) -> int:
    return next(iter(data.values()))[0]["last_step"]


# ---------------------------------------------------------------------------------------------------
# Calculations
# ---------------------------------------------------------------------------------------------------


def interval_means(steps: np.ndarray, values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Mean of the values of the episodes that end in each interval (edges[i], edges[i + 1]]; NaN if none."""
    out = np.full(len(edges) - 1, np.nan)
    for i in range(len(edges) - 1):
        inside = (steps > edges[i]) & (steps <= edges[i + 1])
        if inside.any():
            out[i] = values[inside].mean()
    return out


def mean_and_se(per_seed: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean over the seeds and its standard error, per interval. per_seed has one row per seed.

    A seed without an episode in an interval (NaN) is left out of that interval."""
    n = (~np.isnan(per_seed)).sum(axis=0)
    mean = np.nanmean(per_seed, axis=0)
    se = np.full(per_seed.shape[1], np.nan)
    enough = n > 1
    se[enough] = np.nanstd(per_seed[:, enough], axis=0, ddof=1) / np.sqrt(n[enough])
    return mean, se


def last_share(run: dict, tag: str, share: float) -> tuple[np.ndarray, np.ndarray]:
    """Mask of the episodes that end in the last `share` of the run's steps, and their values."""
    steps, values = run[tag]
    late = steps > (1 - share) * run["last_step"]
    return late, values[late]


# ---------------------------------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------------------------------


def new_axes():
    plt.rcParams.update({"font.size": FONT_SIZE, "font.family": "sans-serif"})
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.grid(axis="y", color=GRID, lw=1)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK_SOFT, color=AXIS)
    ax.set_xlabel("Agent steps (millions)", color=INK)
    return fig, ax


def legend_above(ax, handles, compact: bool = False) -> None:
    """Legend in one row above the plot. compact: smaller gaps and font size 16, for three entries."""
    spacing = {"handlelength": 1.1, "columnspacing": 1.0, "handletextpad": 0.5, "fontsize": 16} if compact else {"handlelength": 1.6, "columnspacing": 1.8}
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=len(handles), frameon=False, labelcolor=INK, **spacing)


def method_handle(method: str, label: str | None = None) -> Line2D:
    return Line2D([], [], color=COLOR[method], lw=4, solid_capstyle="round", label=label or method)


def plot_se(data: dict, tag: str, ylabel: str, path: str, ylim: tuple, yticks: list, thousands: bool = False) -> None:
    """Mean over the seeds with a band of plus and minus one standard error, per step interval."""
    edges = np.linspace(0, total_steps(data), INTERVALS + 1)
    x = (edges[:-1] + edges[1:]) / 2 / 1e6
    fig, ax = new_axes()
    for method in ("PPO", "RND"):  # RND is drawn last, so it stays visible where both are at 0
        per_seed = np.array([interval_means(*run[tag], edges) for run in data[method]])
        mean, se = mean_and_se(per_seed)
        ax.fill_between(x, mean - se, mean + se, color=COLOR[method], alpha=0.2, lw=0)
        ax.plot(x, mean, color=COLOR[method], lw=4, solid_capstyle="round", solid_joinstyle="round")
    ax.set_ylabel(ylabel, color=INK)
    ax.set_xlim(0, total_steps(data) / 1e6 * 1.002)
    ax.set_ylim(*ylim)
    ax.set_yticks(yticks)
    if thousands:
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    else:
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    legend_above(ax, [method_handle("RND"), method_handle("PPO")])
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def plot_chain_seeds(data: dict, path: str) -> None:
    """Success rate per window of WINDOW steps: one thin line per seed and a thick line for their mean."""
    last = total_steps(data)
    edges = np.append(np.arange(0, last, WINDOW), last)
    x = (edges[:-1] + edges[1:]) / 2 / 1e6
    fig, ax = new_axes()
    ax.axvspan(0.9 * last / 1e6, last / 1e6, color=SHADE, lw=0, zorder=0)  # the steps chain_n3_reach.md is computed over
    ax.text(0.95 * last / 1e6, 0.42, "table window", rotation=90, ha="center", va="center", color=INK_SOFT)
    # Drawing order, bottom to top: RND mean, PPO, RND seeds. So where everything is at 0, the PPO line stays
    # visible and the thin RND seed lines show on top of it.
    z_mean, z_seed = {"RND": 2, "PPO": 3}, {"RND": 4, "PPO": 3}
    for method in ("PPO", "RND"):
        per_seed = np.array([interval_means(*run["minigrid/episode_success"], edges) for run in data[method]])
        for y in per_seed:
            ax.plot(x, y, color=COLOR[method], lw=1.3, solid_joinstyle="round", zorder=z_seed[method])
        ax.plot(x, np.nanmean(per_seed, axis=0), color=COLOR[method], lw=4, solid_capstyle="round", solid_joinstyle="round", zorder=z_mean[method])
    ax.set_ylabel("Success rate", color=INK)
    ax.set_xlim(0, 5)
    ax.set_ylim(-0.03, 1.03)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    legend_above(ax, [method_handle("RND", "RND, mean"), method_handle("PPO", "PPO, mean"), Line2D([], [], color=INK_SOFT, lw=1.3, label="one seed")], compact=True)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------------------------------


def write_markdown(path: str, lines: list[str]) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")


def montezuma_table(data: dict, path: str) -> list[str]:
    """Mean episodic return over the last 25% of the steps, and rooms found, per seed and as mean."""
    stats = {}
    for method in ("RND", "PPO"):
        stats[method] = []
        for run in data[method]:
            late, returns = last_share(run, "charts/episodic_return", 0.25)
            stats[method].append({"seed": run["seed"], "exp": run["exp"], "episodes": int(late.sum()), "return": float(returns.mean()), "rooms": int(run["charts/total_rooms"][1][-1])})
    rows = ["| Method | Seed | Episodes in the last 25% | Mean episodic return, last 25% of steps | Rooms found |", "|---|---|---|---|---|"]
    for method, s in stats.items():
        rows.append(f"| **{method}** | **mean of {len(s)} seeds** | {sum(x['episodes'] for x in s):,} (sum) | **{np.mean([x['return'] for x in s]):,.0f}** | **{np.mean([x['rooms'] for x in s]):.1f}** |")
    for method, s in stats.items():
        for x in s:
            rows.append(f"| {method} | {x['seed']} (`{x['exp']}`) | {x['episodes']:,} | {x['return']:,.0f} | {x['rooms']} |")
    last = total_steps(data)
    write_markdown(path, [
        "# Montezuma's Revenge: return and rooms found, mean of 3 seeds",
        "",
        f"`MontezumaRevenge-v5`, RND and the PPO baseline (`--int-coef 0`), both with `--original-code`, 32 envs, {last:,} agent steps",
        f"per run ({last // 4096:,} iterations; with frame skip 4 that is {4 * last / 1e6:.1f}M frames). These are short runs, not a reproduction",
        "of the paper's final scores.",
        "",
        *rows,
        "",
        f"- **Mean episodic return, last 25% of steps:** mean of `charts/episodic_return` over the episodes that ended after step {int(0.75 * last):,}.",
        "  An episode is a whole game (all lives).",
        "- **Rooms found:** last value of `charts/total_rooms`, the number of different rooms the run's agents were in during training.",
        "- **Mean of 3 seeds:** the mean of the three per-seed values (each seed counts the same).",
        "- Values are read from the TensorBoard files in `runs/` by `plot_poster.py`. Run details: `experiment_log.md`.",
    ])
    return rows


def chain_reach_table(data: dict, path: str) -> list[str]:
    """Share of episodes that reach room 2, room 3 and the goal, over the last 10% of the steps."""
    stats = {}
    for method in ("PPO", "RND"):
        stats[method] = []
        for run in data[method]:
            late, success = last_share(run, "minigrid/episode_success", 0.10)
            room = run["minigrid/episode_furthest_room"][1][late]
            stats[method].append({"seed": run["seed"], "exp": run["exp"], "episodes": int(late.sum()), "room2": float((room >= 2).mean()), "room3": float((room >= 3).mean()), "goal": float(success.mean())})
    rows = ["| Method | Seed | Episodes in the last 10% | Reached room 2 | Reached room 3 | Reached the goal |", "|---|---|---|---|---|---|"]
    for method, s in stats.items():
        mean = {k: 100 * np.mean([x[k] for x in s]) for k in ("room2", "room3", "goal")}
        rows.append(f"| **{method}** | **mean of {len(s)} seeds** | {sum(x['episodes'] for x in s):,} (sum) | **{mean['room2']:.1f}%** | **{mean['room3']:.1f}%** | **{mean['goal']:.1f}%** |")
    for method, s in stats.items():
        for x in s:
            rows.append(f"| {method} | {x['seed']} (`{x['exp']}`) | {x['episodes']:,} | {100 * x['room2']:.1f}% | {100 * x['room3']:.1f}% | {100 * x['goal']:.1f}% |")
    last = total_steps(data)
    episodes = {m: sum(len(run["minigrid/episode_success"][1]) for run in data[m]) for m in data}
    successes = {m: int(sum(run["minigrid/episode_success"][1].sum() for run in data[m])) for m in data}
    write_markdown(path, [
        "# Share of episodes in the last 10% of training steps, mean of 5 seeds",
        "",
        "RoomChain with 3 rooms: share of episodes that reached room 2, room 3 and the goal, over the episodes that ended in the",
        f"last 10% of the training steps (4.5M to 5.0M; exactly: after step {int(0.9 * last):,} of {last:,}). Five seeds per",
        "method, all with `--original-code`; PPO is the baseline with `--int-coef 0`.",
        "",
        *rows,
        "",
        "- **Reached room 2 / room 3:** the furthest room of the episode is at least 2 / at least 3. The goal is in room 3, so every",
        "  episode that reached the goal also reached room 3.",
        "- **Mean of 5 seeds:** the mean of the five per-seed shares (each seed counts the same).",
        "- An episode ends at the goal or after 120 steps. PPO never reaches the goal, so all its episodes last 120 steps and",
        "  it has fewer episodes than RND in the same number of steps.",
        f"- **Whole runs:** PPO reaches the goal in {successes['PPO']:,} of its {episodes['PPO']:,} episodes, RND in {successes['RND']:,} of {episodes['RND']:,}.",
        "- Values are read from the TensorBoard files in `runs/` by `plot_poster.py`. Run details: `experiment_log.md`.",
    ])
    return rows


# ---------------------------------------------------------------------------------------------------


def make_montezuma(data: dict) -> list[str]:
    plot_se(data, "charts/episodic_return", "Mean score", os.path.join(OUT_DIR, "poster_montezuma_se.png"), ylim=(-80, 4000), yticks=[0, 1000, 2000, 3000, 4000], thousands=True)
    return montezuma_table(data, os.path.join(OUT_DIR, "montezuma_results.md"))


def make_chain(data: dict) -> list[str]:
    plot_se(data, "minigrid/episode_success", "Success rate", os.path.join(OUT_DIR, "poster_chain_n3_se_5seeds.png"), ylim=(-0.03, 1.05), yticks=[0, 0.25, 0.5, 0.75, 1])
    plot_chain_seeds(data, os.path.join(OUT_DIR, "poster_chain_n3.png"))
    return chain_reach_table(data, os.path.join(OUT_DIR, "chain_n3_reach.md"))


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    montezuma = load_group("MontezumaRevenge-v5", MONTEZUMA, ["charts/episodic_return", "charts/total_rooms"])
    print("\n".join(make_montezuma(montezuma)))
    chain = load_group("RoomChain-v0", CHAIN, ["minigrid/episode_success", "minigrid/episode_furthest_room"])
    print("\n".join(make_chain(chain)))
    print(f"written to {OUT_DIR}/: poster_montezuma_se.png, poster_chain_n3_se_5seeds.png, poster_chain_n3.png, montezuma_results.md, chain_n3_reach.md")
