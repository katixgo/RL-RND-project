"""Generate publication-ready multi-seed comparison plots for passive-noise RND experiments.

Reads TensorBoard event files from `d_runs` (or any runs directory), groups all seeds by
noise condition (`none`, `patch`, `static`, `white`), clips to `--max-steps`, and outputs:
  1. `<out_prefix>_learning_curves.png`: 2x2 learning curves (mean +- 1 std across seeds)
     for Success Rate, Episode Length, RND Predictor Loss (`fwd_loss`), and Curiosity Reward.
  2. `<out_prefix>_summary_bars.png`: 1x3 summary bar + individual-seed dot plot for
     Steps to 90% Success, Last-10% Success Rate, and Last-10% Episode Length.

Example:
    uv run python plot_noise_comparison.py --env-id MiniGrid-LavaGapS5-v0 \
        --max-steps 300000 --out-prefix plots/lavagaps5
"""

import argparse
import glob
import os
import re
import warnings
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mticker  # noqa: E402
import numpy as np  # noqa: E402
from tensorboard.backend.event_processing.event_accumulator import (  # noqa: E402
    EventAccumulator,
)

CONDITIONS = ["none", "patch", "static", "white"]
DISPLAY_NAMES = {
    "none": "None (baseline)",
    "patch": "Patch (16×16)",
    "static": "Static (p=0.05)",
    "white": "White (p=0.05)",
}
# Colorblind-friendly Okabe-Ito-inspired palette
COLORS = {
    "none": "#0072B2",    # blue
    "patch": "#009E73",   # teal/green
    "static": "#E69F00",  # amber/orange
    "white": "#D55E00",   # vermilion/red
}
LINESTYLES = {
    "none": "-",
    "patch": "--",
    "static": "-",
    "white": "-",
}

TAGS = [
    "minigrid/episode_success",
    "charts/episodic_return",
    "charts/episodic_length",
    "minigrid/episode_cells",
    "losses/fwd_loss",
    "charts/episode_curiosity_reward",
]


def load_run(path: str, max_steps: int) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    ea = EventAccumulator(path, size_guidance={"scalars": 0})
    ea.Reload()
    available = set(ea.Tags()["scalars"])
    out = {}
    for tag in TAGS:
        if tag in available:
            events = [e for e in ea.Scalars(tag) if e.step <= max_steps]
            steps = np.array([e.step for e in events], dtype=float)
            vals = np.array([e.value for e in events], dtype=float)
            out[tag] = (steps, vals)
    return out


def binned(steps: np.ndarray, values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    idx = np.digitize(steps, edges) - 1
    out = np.full(len(edges) - 1, np.nan)
    for i in range(len(edges) - 1):
        sel = values[idx == i]
        if len(sel):
            out[i] = sel.mean()
    return out


def get_success_series(run_data: dict[str, tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    """Return (steps, binary_success) using minigrid/episode_success or fallback to return > 0.5."""
    if "minigrid/episode_success" in run_data:
        return run_data["minigrid/episode_success"]
    steps, vals = run_data["charts/episodic_return"]
    return steps, (vals > 0.5).astype(float)


def compute_summary(run_data: dict[str, tuple[np.ndarray, np.ndarray]]) -> dict[str, float]:
    steps_succ, vals_bin = get_success_series(run_data)
    _, vals_len = run_data["charts/episodic_length"]

    m90 = np.nan
    for i in range(49, len(vals_bin)):
        if vals_bin[i - 49 : i + 1].mean() >= 0.9:
            m90 = float(steps_succ[i])
            break

    l10 = max(1, len(vals_bin) // 10)
    return {
        "m90": m90,
        "last10_succ": float(vals_bin[-l10:].mean()),
        "last10_len": float(vals_len[-l10:].mean()),
    }


def discover_runs(runs_dir: str, env_id: str, reward_mode: str = "goal") -> dict[str, list[tuple[int, str]]]:
    pattern = os.path.join(runs_dir, f"{env_id}__*")
    grouped: dict[str, list[tuple[int, str]]] = defaultdict(list)
    suffix = "_int" if reward_mode == "intermediate" else "(?:_goal)?"
    regex = re.compile(
        rf"^{re.escape(env_id)}__(?:noise|pilot)_[^_]+_(none|patch|static|white){suffix}__(\d+)__"
    )
    for path in sorted(glob.glob(pattern)):
        if not os.path.isdir(path):
            continue
        name = os.path.basename(path)
        m = regex.match(name)
        if not m:
            continue
        cond, seed = m.group(1), int(m.group(2))
        grouped[cond].append((seed, path))
    for cond in grouped:
        grouped[cond].sort(key=lambda x: x[0])
    return grouped


def format_k(x, _pos):
    if x == 0:
        return "0"
    if x >= 1_000_000:
        return f"{x / 1_000_000:.1f}M"
    return f"{int(round(x / 1000))}k"


def plot_learning_curves(
    loaded: dict[str, list[tuple[int, dict]]],
    env_id: str,
    max_steps: int,
    bins: int,
    out_path: str,
    error_band: str = "se",
    reward_mode: str = "goal",
) -> None:
    edges = np.linspace(0, max_steps, bins + 1)
    centers = (edges[:-1] + edges[1:]) / 2

    panels = [
        ("minigrid/episode_success", "Goal Success Rate", "Success Rate", (-0.03, 1.05)),
        ("charts/episodic_return", "Episodic Return", "Return", None),
        ("charts/episodic_length", "Episode Length", "Steps per Episode", None),
        ("minigrid/episode_cells", "Unique (x, y) Tiles Visited", "Distinct Cells / Episode", None),
        ("losses/fwd_loss", "RND Predictor Loss (fwd_loss)", "MSE Loss", None),
        ("charts/episode_curiosity_reward", "Episodic Curiosity Reward", "Intrinsic Reward / Episode", None),
    ]

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig, axes = plt.subplots(3, 2, figsize=(11.5, 10.5), sharex=True)
    for ax, (tag, title, ylabel, ylim) in zip(axes.flat, panels):
        for cond in CONDITIONS:
            runs = loaded.get(cond, [])
            if not runs:
                continue
            if tag == "minigrid/episode_success":
                curves = np.array([binned(*get_success_series(rd), edges) for _, rd in runs])
            else:
                curves = np.array([binned(*rd[tag], edges) for _, rd in runs if tag in rd])
            if len(curves) == 0:
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                mean = np.nanmean(curves, axis=0)
                std = np.nanstd(curves, axis=0, ddof=1) if len(curves) > 1 else np.zeros_like(mean)
                n_valid = np.sum(~np.isnan(curves), axis=0)
                err = std / np.sqrt(np.maximum(n_valid, 1)) if error_band == "se" else std
            ok = ~np.isnan(mean)
            low = mean[ok] - err[ok]
            high = mean[ok] + err[ok]
            if tag in ("minigrid/episode_success", "losses/fwd_loss", "charts/episode_curiosity_reward", "charts/episodic_length", "minigrid/episode_cells"):
                low = np.maximum(0.0, low)
            if tag == "minigrid/episode_success":
                high = np.minimum(1.0, high)
            ax.plot(
                centers[ok],
                mean[ok],
                label=f"{DISPLAY_NAMES[cond]} (n={len(curves)})",
                color=COLORS[cond],
                linestyle=LINESTYLES[cond],
                linewidth=2.1,
            )
            ax.fill_between(centers[ok], low, high, color=COLORS[cond], alpha=0.18, linewidth=0)

        ax.set_title(title, fontweight="bold", pad=8)
        ax.set_ylabel(ylabel)
        ax.set_xlim(0, max_steps)
        if ylim is not None:
            ax.set_ylim(*ylim)
        ax.xaxis.set_major_formatter(mticker.FuncFormatter(format_k))
        ax.grid(True, linestyle=":", alpha=0.45)

    for ax in axes[2, :]:
        ax.set_xlabel("Environment Steps")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.955),
        ncol=4,
        frameon=False,
        fontsize=10,
    )
    band_label = "SE" if error_band == "se" else "1 std"
    reward_label = "Intermediate Rewards" if reward_mode == "intermediate" else "Goal-Only"
    fig.suptitle(
        f"{env_id} ({reward_label}) — Passive Observation Noise (mean ± {band_label})",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Saved: {out_path}")


def plot_summary_bars(
    loaded: dict[str, list[tuple[int, dict]]],
    env_id: str,
    out_path: str,
    error_band: str = "se",
    reward_mode: str = "goal",
) -> None:
    summaries = {
        cond: [(seed, compute_summary(rd)) for seed, rd in loaded.get(cond, [])]
        for cond in CONDITIONS
    }

    metrics = [
        ("m90", "Steps to 90% Success\n(lower is faster)", "Environment Steps", True),
        ("last10_succ", "Final Success Rate\n(last 10% of episodes)", "Success Rate", False),
        ("last10_len", "Final Episode Length\n(last 10%, lower is cleaner)", "Steps / Episode", False),
    ]

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.4))
    x = np.arange(len(CONDITIONS))
    short_labels = ["None", "Patch\n(16×16)", "Static\n(p=0.05)", "White\n(p=0.05)"]

    for ax, (key, title, ylabel, use_k) in zip(axes, metrics):
        means, errs = [], []
        for cond in CONDITIONS:
            vals = [s[key] for _, s in summaries[cond] if not np.isnan(s[key])]
            means.append(np.mean(vals) if vals else np.nan)
            std = np.std(vals, ddof=1) if len(vals) > 1 else 0.0
            errs.append(std / np.sqrt(len(vals)) if (error_band == "se" and vals) else std)

        bars = ax.bar(
            x,
            means,
            yerr=errs,
            capsize=4,
            color=[COLORS[c] for c in CONDITIONS],
            alpha=0.72,
            edgecolor="#222222",
            linewidth=0.8,
            error_kw={"ecolor": "#333333", "elinewidth": 1.2},
            zorder=2,
        )

        # Overlay individual seeds with deterministic small horizontal jitter
        for i, cond in enumerate(CONDITIONS):
            seed_vals = [(seed, s[key]) for seed, s in summaries[cond] if not np.isnan(s[key])]
            offsets = np.linspace(-0.16, 0.16, len(seed_vals)) if len(seed_vals) > 1 else [0.0]
            for (seed, val), dx in zip(seed_vals, offsets):
                ax.scatter(
                    i + dx,
                    val,
                    color="#111111",
                    s=28,
                    zorder=4,
                    edgecolors="white",
                    linewidths=0.6,
                )
                # Annotate seed 42 outlier in white condition for clarity
                if cond == "white" and seed == 42:
                    ax.annotate(
                        "s42",
                        (i + dx, val),
                        xytext=(6, -2 if key == "last10_succ" else 4),
                        textcoords="offset points",
                        fontsize=8,
                        color="#333333",
                    )

        ax.set_xticks(x)
        ax.set_xticklabels(short_labels)
        ax.set_title(title, fontweight="bold", pad=8)
        ax.set_ylabel(ylabel)
        ax.grid(True, axis="y", linestyle=":", alpha=0.45, zorder=0)
        if use_k:
            ax.yaxis.set_major_formatter(mticker.FuncFormatter(format_k))
        if key == "last10_succ":
            ax.set_ylim(0.0, 1.08)

    band_label = "SE" if error_band == "se" else "1 std"
    reward_label = "Intermediate Rewards" if reward_mode == "intermediate" else "Goal-Only"
    fig.suptitle(
        f"{env_id} ({reward_label}) — Summary (bars = mean ± {band_label}, dots = individual seeds)",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Saved: {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-dir", default="d_runs")
    parser.add_argument("--env-id", default="MiniGrid-LavaGapS5-v0")
    parser.add_argument("--max-steps", type=int, default=300000)
    parser.add_argument("--bins", type=int, default=30)
    parser.add_argument("--reward-mode", choices=("goal", "intermediate"), default="goal")
    parser.add_argument("--error-band", choices=("se", "std"), default="se")
    parser.add_argument("--out-prefix", default="plots/lavagaps5")
    args = parser.parse_args()

    grouped = discover_runs(args.runs_dir, args.env_id, args.reward_mode)
    loaded = {}
    for cond in CONDITIONS:
        items = grouped.get(cond, [])
        print(f"{cond:6s}: {len(items)} run(s) -> seeds {[s for s, _ in items]}")
        loaded[cond] = [(seed, load_run(path, args.max_steps)) for seed, path in items]

    plot_learning_curves(
        loaded,
        args.env_id,
        args.max_steps,
        args.bins,
        f"{args.out_prefix}_learning_curves.png",
        error_band=args.error_band,
        reward_mode=args.reward_mode,
    )
    plot_summary_bars(
        loaded,
        args.env_id,
        f"{args.out_prefix}_summary_bars.png",
        error_band=args.error_band,
        reward_mode=args.reward_mode,
    )


if __name__ == "__main__":
    main()
