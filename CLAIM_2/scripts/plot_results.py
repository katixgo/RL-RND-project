"""Plot real runs and paired seed effects from aggregate_results outputs."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

COLORS = {"ppo": "#0072B2", "dqn": "#D55E00", "discrete_sac": "#009E73"}
NAMES = {"ppo": "PPO", "dqn": "DQN", "discrete_sac": "Discrete SAC"}


def save(fig, target):
    fig.tight_layout()
    fig.savefig(target, dpi=145)
    plt.close(fig)


def curves(df, key, label, file, *, stepwise=False, grid=None):
    fig, ax = plt.subplots(figsize=(8, 4))
    grid = np.sort(df.step.unique()) if grid is None else grid
    for (algo, rnd), group in df.groupby(["algo", "rnd"]):
        opts = dict(color=COLORS[algo], linestyle="-" if rnd else "--")
        if stepwise:
            opts["drawstyle"] = "steps-post"
        else:
            opts.update(marker=".", markersize=3)
        for _, seed in group.groupby("seed"):
            values = seed.set_index("step")[key].reindex(grid)
            ax.plot(grid, values, alpha=.22, linewidth=.8, **opts)
        mean = group.groupby("step")[key].mean().reindex(grid)
        ax.plot(mean.index, mean.values, label=f"{NAMES[algo]}, RND {'on' if rnd else 'off'}", **opts)
    ax.set(xlabel="Training environment transitions", ylabel=label)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize="small", ncol=2)
    else:
        ax.text(.5, .5, "No observations for this metric", ha="center", transform=ax.transAxes)
    save(fig, file)


def plot_results(source, output):
    source, output = Path(source), Path(output)
    output.mkdir(parents=True, exist_ok=False)
    read = lambda name: pd.read_csv(source / (name + ".csv"))
    coverage, returns, runs = read("coverage"), read("returns"), read("runs")
    curves(coverage, "rooms", "Cumulative unique room IDs", output / "coverage.png", stepwise=True)
    bin_grid = coverage.loc[coverage.is_bin, "step"] if "is_bin" in coverage else coverage.step
    curves(returns, "raw_return", "Raw episodic return (seed means per bin)", output / "returns.png",
           grid=np.sort(bin_grid.unique()))
    evaluations = read("evaluations")
    if not evaluations.empty:
        seed_scores = evaluations.groupby(["algo", "rnd", "seed", "step"], as_index=False).raw_return.mean()
        curves(seed_scores, "raw_return", "Held-out raw return (mean of episodes per training seed)",
               output / "evaluation_returns.png")

    fig, ax = plt.subplots(figsize=(7, 4))
    for index, (algo, color) in enumerate(COLORS.items()):
        by_algo = runs[runs.algo == algo]
        for seed, pair in by_algo.groupby("seed"):
            pair = pair.sort_values("rnd")
            ax.plot(index + np.where(pair.rnd, .15, -.15), pair.coverage_auc,
                    color=color, alpha=.5, marker="o", markersize=4)
        for rnd in (False, True):
            scores = by_algo.loc[by_algo.rnd == rnd, "coverage_auc"]
            if not scores.empty:
                position = index + (.15 if rnd else -.15)
                ax.scatter(position, scores.mean(), color=color,
                           marker="D", s=65, edgecolor="black" if rnd else "white")
                ax.annotate(f"n={len(scores)}", (position, scores.mean()), xytext=(0, 9),
                            textcoords="offset points", ha="center", fontsize="x-small")
    ax.set(xticks=range(3), xticklabels=list(NAMES.values()), ylabel="Normalized room coverage AUC",
           title="Off (left) vs. on (right): dots are seeds, diamonds are available-case means")
    save(fig, output / "auc.png")

    fig, ax = plt.subplots(figsize=(7, 4))
    pairs = read("paired")
    for i, (algo, color) in enumerate(COLORS.items()):
        diff = pairs.loc[pairs.algo == algo, "delta_auc"]
        if not diff.empty:
            ax.scatter(np.full(len(diff), i), diff, color=color, alpha=.6)
            ax.scatter(i, diff.mean(), color=color, marker="D", edgecolor="black")
    ax.axhline(0, color="grey", linestyle="--")
    ax.set(xticks=range(3), xticklabels=list(NAMES.values()), ylabel="Paired AUC gain (RND on − off)")
    save(fig, output / "paired_gain.png")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, field, label in zip(axes, ["wall_seconds", "sps"], ["Wall time (s)", "Transitions / training s"]):
        for i, (algo, color) in enumerate(COLORS.items()):
            for rnd in (False, True):
                values = runs.loc[(runs.algo == algo) & (runs.rnd == rnd), field]
                ax.scatter(np.full(len(values), i + (.13 if rnd else -.13)), values,
                           color=color, marker="o" if rnd else "x", alpha=.75)
        ax.set(xticks=range(3), xticklabels=list(NAMES.values()), ylabel=label)
    fig.suptitle("Full runs on recorded hardware; RND off (×), on (○)")
    save(fig, output / "runtime.png")

    diag = read("diagnostics")
    fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    for ax, metric, ylabel in zip(axes, ("bonus_collection_normalized_mean", "rnd_predictor_loss"),
                                ("Mean normalized collection bonus", "RND predictor loss")):
        if metric in diag:
            valid = diag.loc[diag.rnd].dropna(subset=[metric])
            labeled = set()
            for (algo, _seed), group in valid.groupby(["algo", "seed"]):
                group = group.sort_values("step")
                ax.plot(group.step, group[metric], color=COLORS[algo], alpha=.65,
                        label=NAMES[algo] if algo not in labeled else None)
                labeled.add(algo)
            if labeled:
                ax.legend(fontsize="small", ncol=3)
        else:
            ax.text(.5, .5, "No RND observations", ha="center", transform=ax.transAxes)
        ax.set_ylabel(ylabel)
    axes[-1].set_xlabel("Training environment transitions")
    save(fig, output / "rnd_diagnostics.png")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args(argv)
    plot_results(args.source, args.output)


if __name__ == "__main__":
    main()
