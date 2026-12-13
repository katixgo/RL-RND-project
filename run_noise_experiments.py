"""Run passive-noise MiniGrid experiments (3 noise types x 3 environments) with progress bars."""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

GLOBAL_STEP_RE = re.compile(r"\bglobal_step=(\d+)\b")
BAR_WIDTH = 24
ALL_NOISE_TYPES: tuple[str, ...] = ("none", "white", "static", "patch")
NOISE_TYPES: tuple[str, ...] = ("white", "static", "patch")


@dataclass(frozen=True)
class EnvSpec:
    short_name: str
    env_id: str
    total_timesteps: int
    extra_args: tuple[str, ...] = ()


ENVS: tuple[EnvSpec, ...] = (
    EnvSpec(
        short_name="doorkey5x5",
        env_id="MiniGrid-DoorKey-5x5-v0",
        total_timesteps=300_000,
    ),
    EnvSpec(
        short_name="roomchain2",
        env_id="RoomChain-v0",
        total_timesteps=1_500_000,
        extra_args=("--mg-num-rooms", "2"),
    ),
    EnvSpec(
        short_name="lavagaps5",
        env_id="MiniGrid-LavaGapS5-v0",
        total_timesteps=300_000,
    ),
)


@dataclass(frozen=True)
class RunSpec:
    env: EnvSpec
    noise_type: str
    intermediate_rewards: bool
    seed: int
    noise_prob: float
    patch_size: int

    @property
    def exp_name(self) -> str:
        reward_tag = "int" if self.intermediate_rewards else "goal"
        return f"noise_{self.env.short_name}_{self.noise_type}_{reward_tag}"

    @property
    def label(self) -> str:
        return f"{self.exp_name} (s{self.seed})"


def build_runs(
    envs: tuple[EnvSpec, ...],
    noise_types: tuple[str, ...],
    reward_mode: str,
    seeds: list[int],
    noise_prob: float,
    patch_size: int,
) -> list[RunSpec]:
    """Expand the experiment matrix into individual runs."""
    if reward_mode == "goal":
        reward_flags = (False,)
    elif reward_mode == "intermediate":
        reward_flags = (True,)
    else:
        reward_flags = (False, True)

    runs: list[RunSpec] = []
    for seed in seeds:
        for intermediate in reward_flags:
            for env in envs:
                for noise_type in noise_types:
                    runs.append(
                        RunSpec(
                            env=env,
                            noise_type=noise_type,
                            intermediate_rewards=intermediate,
                            seed=seed,
                            noise_prob=noise_prob,
                            patch_size=patch_size,
                        )
                    )
    return runs


def build_command(run: RunSpec) -> list[str]:
    """Build the ppo_rnd.py CLI command for a single experiment run."""
    cmd = [
        sys.executable,
        "-u",
        "ppo_rnd.py",
        "--env-id",
        run.env.env_id,
        *run.env.extra_args,
        "--num-envs",
        "32",
        "--vector-mode",
        "sync",
        "--update-proportion",
        "1.0",
        "--original-code",
        "--mg-sticky-prob",
        "0.0",
        "--mg-noise-type",
        run.noise_type,
        "--mg-noise-prob",
        str(run.noise_prob),
        "--mg-patch-size",
        str(run.patch_size),
        "--seed",
        str(run.seed),
        "--total-timesteps",
        str(run.env.total_timesteps),
        "--exp-name",
        run.exp_name,
    ]
    if run.intermediate_rewards:
        cmd.append("--mg-intermediate-rewards")
    return cmd


def format_duration(seconds: float) -> str:
    """Format elapsed seconds as MmSSs (or HhMMmSSs)."""
    total = int(round(seconds))
    mins, secs = divmod(total, 60)
    hours, mins = divmod(mins, 60)
    if hours:
        return f"{hours}h{mins:02d}m{secs:02d}s"
    return f"{mins}m{secs:02d}s"


def format_bar(run: RunSpec, step: int, status: str, elapsed: float | None = None) -> str:
    """Format one progress bar line with timestep/total counter and optional elapsed time."""
    total = run.env.total_timesteps
    clamped = min(step, total)
    frac = clamped / total if total > 0 else 1.0
    filled = int(BAR_WIDTH * frac)
    bar = "#" * filled + "-" * (BAR_WIDTH - filled)
    time_str = f" {format_duration(elapsed)}" if elapsed is not None else ""
    return (
        f"{run.label:<34} [{bar}] {frac * 100:5.1f}% "
        f"{clamped:>{len(f'{total:,}')},}/{total:,} ({status}{time_str})"
    )


def print_timing_summary(timings: list[tuple[RunSpec, str, float]], total_elapsed: float) -> None:
    """Print a summary table of per-run and total wall-clock durations."""
    print("\n=== Timing Summary ===")
    for run, status, elapsed in timings:
        print(f"  {run.label:<34} {status:<8} {format_duration(elapsed)}")
    print(f"  Total wall-clock time: {format_duration(total_elapsed)}")


def unbuffered_env() -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    return env


def run_sequential(runs: list[RunSpec], log_dir: Path, dry_run: bool) -> int:
    """Run experiments one after another with a live progress bar."""
    if not dry_run:
        log_dir.mkdir(parents=True, exist_ok=True)
    is_tty = sys.stdout.isatty()
    timings: list[tuple[RunSpec, str, float]] = []
    suite_start = time.monotonic()

    for idx, run in enumerate(runs, start=1):
        cmd = build_command(run)
        log_path = log_dir / f"{run.exp_name}_seed{run.seed}.log"
        print(f"[{idx}/{len(runs)}] Running {run.label} (log: {log_path}): {' '.join(cmd)}", flush=True)
        if dry_run:
            continue

        run_start = time.monotonic()
        step = 0
        status = "init"
        last_pct = -1
        with log_path.open("w", encoding="utf-8") as log_file:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                env=unbuffered_env(),
            )
            assert proc.stdout is not None
            if is_tty:
                print(format_bar(run, step, status, 0.0), end="", flush=True)

            for line in proc.stdout:
                log_file.write(line)
                log_file.flush()
                if "End to initialize" in line and status == "init":
                    status = "running"
                match = GLOBAL_STEP_RE.search(line)
                if match:
                    step = int(match.group(1))
                    status = "running"
                    elapsed = time.monotonic() - run_start
                    if is_tty:
                        print(f"\r{format_bar(run, step, status, elapsed)}", end="", flush=True)
                    else:
                        pct = int(100 * min(step, run.env.total_timesteps) / run.env.total_timesteps)
                        if pct >= last_pct + 5:
                            last_pct = pct
                            print(format_bar(run, step, status, elapsed), flush=True)

            rc = proc.wait()

        elapsed = time.monotonic() - run_start
        final_status = "done" if rc == 0 else f"exit {rc}"
        if rc == 0:
            step = max(step, run.env.total_timesteps)
        timings.append((run, final_status, elapsed))
        prefix = "\r" if is_tty else ""
        print(f"{prefix}{format_bar(run, step, final_status, elapsed)}", flush=True)
        if rc != 0:
            print(f"ERROR: {run.label} exited with code {rc} (see {log_path})", file=sys.stderr)
            print_timing_summary(timings, time.monotonic() - suite_start)
            return rc

    if not dry_run:
        print_timing_summary(timings, time.monotonic() - suite_start)
    return 0


def run_parallel(runs: list[RunSpec], log_dir: Path, max_parallel: int, dry_run: bool) -> int:
    """Run experiments in batches of up to max_parallel concurrent processes."""
    if not dry_run:
        log_dir.mkdir(parents=True, exist_ok=True)
    is_tty = sys.stdout.isatty()
    timings: list[tuple[RunSpec, str, float]] = []
    suite_start = time.monotonic()

    for batch_start in range(0, len(runs), max_parallel):
        batch = runs[batch_start : batch_start + max_parallel]
        print(
            f"\n=== Batch {batch_start // max_parallel + 1} "
            f"({len(batch)} run(s), total {len(runs)}) ===",
            flush=True,
        )
        for run in batch:
            cmd = build_command(run)
            log_path = log_dir / f"{run.exp_name}_seed{run.seed}.log"
            print(f"==> Launching {run.label} (log: {log_path}): {' '.join(cmd)}", flush=True)

        if dry_run:
            continue

        procs: list[subprocess.Popen[bytes]] = []
        log_files = []
        readers = []
        steps = [0] * len(batch)
        statuses = ["init"] * len(batch)
        start_times = [time.monotonic()] * len(batch)
        end_times: list[float | None] = [None] * len(batch)

        for run in batch:
            cmd = build_command(run)
            log_path = log_dir / f"{run.exp_name}_seed{run.seed}.log"
            wf = log_path.open("wb")
            proc = subprocess.Popen(cmd, stdout=wf, stderr=subprocess.STDOUT, env=unbuffered_env())
            rf = log_path.open("r", encoding="utf-8", errors="replace")
            procs.append(proc)
            log_files.append(wf)
            readers.append(rf)

        if is_tty:
            for i, run in enumerate(batch):
                print(format_bar(run, steps[i], statuses[i], 0.0))
            sys.stdout.flush()

        last_non_tty_report = 0.0
        try:
            while True:
                all_done = True
                now = time.monotonic()
                for i, (run, proc, rf) in enumerate(zip(batch, procs, readers)):
                    for line in rf:
                        if "End to initialize" in line and statuses[i] == "init":
                            statuses[i] = "running"
                        match = GLOBAL_STEP_RE.search(line)
                        if match:
                            steps[i] = int(match.group(1))
                            statuses[i] = "running"

                    rc = proc.poll()
                    if rc is None:
                        all_done = False
                    else:
                        if end_times[i] is None:
                            end_times[i] = now
                        if rc == 0:
                            steps[i] = max(steps[i], run.env.total_timesteps)
                            statuses[i] = "done"
                        else:
                            statuses[i] = f"exit {rc}"

                if is_tty:
                    sys.stdout.write(f"\033[{len(batch)}A")
                    for i, run in enumerate(batch):
                        elapsed = (end_times[i] or now) - start_times[i]
                        sys.stdout.write(f"\r\033[K{format_bar(run, steps[i], statuses[i], elapsed)}\n")
                    sys.stdout.flush()
                else:
                    if all_done or now - last_non_tty_report >= 15.0:
                        last_non_tty_report = now
                        for i, run in enumerate(batch):
                            elapsed = (end_times[i] or now) - start_times[i]
                            print(format_bar(run, steps[i], statuses[i], elapsed), flush=True)

                if all_done:
                    break
                time.sleep(0.5)
        finally:
            for rf in readers:
                rf.close()
            for wf in log_files:
                wf.close()

        for i, (run, proc) in enumerate(zip(batch, procs)):
            elapsed = (end_times[i] or time.monotonic()) - start_times[i]
            timings.append((run, statuses[i], elapsed))
            rc = proc.returncode or 0
            if rc != 0:
                print(
                    f"ERROR: {run.label} exited with code {rc} "
                    f"(see {log_dir / f'{run.exp_name}_seed{run.seed}.log'})",
                    file=sys.stderr,
                )
                print_timing_summary(timings, time.monotonic() - suite_start)
                return rc

    if not dry_run:
        print_timing_summary(timings, time.monotonic() - suite_start)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[42],
        help="One or more training seeds (default: 42; e.g. --seeds 1 2 3)",
    )
    parser.add_argument(
        "--reward-mode",
        choices=("goal", "intermediate", "both"),
        default="goal",
        help="Reward setting: goal-only, intermediate, or both (default: goal)",
    )
    parser.add_argument(
        "--noise-prob",
        type=float,
        default=0.05,
        help="Pixel corruption probability for white/static noise (default: 0.05)",
    )
    parser.add_argument(
        "--patch-size",
        type=int,
        default=16,
        help="Square patch size in pixels for patch noise (default: 16)",
    )
    parser.add_argument(
        "--envs",
        choices=[e.short_name for e in ENVS],
        nargs="+",
        default=[e.short_name for e in ENVS],
        help="Environments to run (default: all three)",
    )
    parser.add_argument(
        "--noise-types",
        choices=ALL_NOISE_TYPES,
        nargs="+",
        default=list(NOISE_TYPES),
        help="Noise types to run (default: white static patch)",
    )
    parser.add_argument(
        "--include-baseline",
        action="store_true",
        help="Also include noise_type=none baseline for each environment/seed",
    )
    parser.add_argument(
        "--parallel",
        action="store_true",
        help="Run in parallel batches (use --max-parallel to control concurrency)",
    )
    parser.add_argument(
        "--max-parallel",
        type=int,
        default=3,
        help="Max concurrent runs when --parallel is set (default: 3)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print commands without executing them",
    )
    args = parser.parse_args()

    selected_envs = tuple(e for e in ENVS if e.short_name in set(args.envs))
    noise_types = list(dict.fromkeys(args.noise_types))
    if args.include_baseline and "none" not in noise_types:
        noise_types.insert(0, "none")

    runs = build_runs(
        envs=selected_envs,
        noise_types=tuple(noise_types),
        reward_mode=args.reward_mode,
        seeds=args.seeds,
        noise_prob=args.noise_prob,
        patch_size=args.patch_size,
    )
    log_dir = Path("noise_logs")
    if args.parallel:
        return run_parallel(runs, log_dir, max(1, args.max_parallel), args.dry_run)
    return run_sequential(runs, log_dir, args.dry_run)


if __name__ == "__main__":
    raise SystemExit(main())
