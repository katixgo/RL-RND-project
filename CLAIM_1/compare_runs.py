"""Compare learning curves of two groups of TensorBoard runs (e.g. reference vs. port).

Each group may contain several runs (seeds). Every scalar is averaged per run in bins of
global steps; the plot shows the mean over the runs of a group and its min-max band.

Example (see README, "Verification"):
    uv run python compare_runs.py --a "reference/runs/*__ref__*" --b "runs/*__port__*" \
        --labels reference port --out compare.png
"""

import glob
import warnings
from dataclasses import dataclass, field

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import tyro  # noqa: E402
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator  # noqa: E402


@dataclass
class Args:
    a: list[str]
    """glob pattern(s) of the run directories of group A"""
    b: list[str]
    """glob pattern(s) of the run directories of group B"""
    labels: tuple[str, str] = ("A", "B")
    """names of the two groups in the plot"""
    tags: list[str] = field(
        default_factory=lambda: [
            "charts/episodic_return",
            "charts/episodic_length",
            "charts/episode_curiosity_reward",
            "losses/fwd_loss",
            "losses/value_loss",
            "losses/entropy",
            "losses/approx_kl",
            "losses/policy_loss",
        ]
    )
    """scalars to compare"""
    bins: int = 40
    """number of global-step bins"""
    out: str = "compare.png"
    """output image"""


def load_run(path: str, tags: list[str]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    ea = EventAccumulator(path, size_guidance={"scalars": 0})
    ea.Reload()
    available = set(ea.Tags()["scalars"])
    data = {}
    for tag in tags:
        if tag in available:
            events = ea.Scalars(tag)
            data[tag] = (np.array([e.step for e in events]), np.array([e.value for e in events]))
    return data


def binned(steps, values, edges):
    idx = np.digitize(steps, edges) - 1
    out = np.full(len(edges) - 1, np.nan)
    for i in range(len(edges) - 1):
        sel = values[idx == i]
        if len(sel):
            out[i] = sel.mean()
    return out


def expand(patterns: list[str]) -> list[str]:
    paths = sorted({p for pattern in patterns for p in glob.glob(pattern)})
    if not paths:
        raise SystemExit(f"no run directories match {patterns}")
    return paths


if __name__ == "__main__":
    args = tyro.cli(Args)
    groups = {label: [load_run(p, args.tags) for p in expand(patterns)]
              for label, patterns in zip(args.labels, (args.a, args.b))}
    for label, patterns in zip(args.labels, (args.a, args.b)):
        print(f"{label}: {len(groups[label])} run(s): {expand(patterns)}")

    max_step = max(steps.max() for runs in groups.values() for run in runs for steps, _ in run.values())
    edges = np.linspace(0, max_step + 1, args.bins + 1)
    centers = (edges[:-1] + edges[1:]) / 2

    ncols = 2
    nrows = (len(args.tags) + 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 3.2 * nrows), squeeze=False)
    print(f"\n{'scalar':34s}" + "".join(f"{label + ' (last 25%)':>22s}" for label in args.labels))
    for ax, tag in zip(axes.flat, args.tags):
        row = f"{tag:34s}"
        for label, runs in groups.items():
            curves = np.array([binned(*run[tag], edges) for run in runs if tag in run])
            if len(curves) == 0:
                row += f"{'-':>22s}"
                continue
            with warnings.catch_warnings():  # empty bins give all-NaN columns
                warnings.simplefilter("ignore", RuntimeWarning)
                mean = np.nanmean(curves, axis=0)
                low, high = np.nanmin(curves, axis=0), np.nanmax(curves, axis=0)
            ok = ~np.isnan(mean)
            ax.plot(centers[ok], mean[ok], label=f"{label} (n={len(curves)})")
            ax.fill_between(centers[ok], low[ok], high[ok], alpha=0.2)
            # summary: mean of all logged values in the last 25% of the steps
            last = np.concatenate([values[steps >= 0.75 * max_step] for steps, values in
                                   (run[tag] for run in runs if tag in run)])
            row += f"{(last.mean() if len(last) else float('nan')):22.4g}"
        print(row)
        ax.set_title(tag)
        ax.set_xlabel("global step")
        ax.legend(fontsize=8)
    for ax in axes.flat[len(args.tags):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(args.out, dpi=120)
    print(f"\nsaved {args.out}")
