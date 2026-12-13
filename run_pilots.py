"""Run the three zero-noise MiniGrid pilot experiments sequentially or in parallel with progress bars."""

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
BAR_WIDTH = 28


@dataclass(frozen=True)
class PilotSpec:
    env_id: str
    exp_name: str
    total_timesteps: int
    extra_args: tuple[str, ...] = ()


PILOTS: tuple[PilotSpec, ...] = (
    PilotSpec(
        env_id="MiniGrid-DoorKey-5x5-v0",
        exp_name="pilot_doorkey5x5_none",
        total_timesteps=500_000,
    ),
    PilotSpec(
        env_id="RoomChain-v0",
        exp_name="pilot_roomchain2_none",
        total_timesteps=1_500_000,
        extra_args=("--mg-num-rooms", "2"),
    ),
    PilotSpec(
        env_id="MiniGrid-LavaGapS5-v0",
        exp_name="pilot_lavagaps5_none",
        total_timesteps=500_000,
    ),
)


def build_command(spec: PilotSpec, seed: int) -> list[str]:
    """Build the ppo_rnd.py CLI command for a single pilot run."""
    return [
        sys.executable,
        "-u",
        "ppo_rnd.py",
        "--env-id",
        spec.env_id,
        *spec.extra_args,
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
        "none",
        "--seed",
        str(seed),
        "--total-timesteps",
        str(spec.total_timesteps),
        "--exp-name",
        spec.exp_name,
    ]


def format_bar(spec: PilotSpec, step: int, status: str) -> str:
    """Format one progress bar line with timestep/total counter."""
    total = spec.total_timesteps
    clamped = min(step, total)
    frac = clamped / total if total > 0 else 1.0
    filled = int(BAR_WIDTH * frac)
    bar = "#" * filled + "-" * (BAR_WIDTH - filled)
    return (
        f"{spec.exp_name:<22} [{bar}] {frac * 100:5.1f}% "
        f"{clamped:>{len(f'{total:,}')},}/{total:,} ({status})"
    )


def unbuffered_env() -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    return env


def run_sequential(specs: tuple[PilotSpec, ...], seed: int, dry_run: bool) -> int:
    """Run pilot experiments one after another with a live progress bar."""
    log_dir = Path("pilot_logs")
    if not dry_run:
        log_dir.mkdir(parents=True, exist_ok=True)
    is_tty = sys.stdout.isatty()

    for spec in specs:
        cmd = build_command(spec, seed)
        log_path = log_dir / f"{spec.exp_name}_seed{seed}.log"
        print(f"==> Running {spec.exp_name} (log: {log_path}): {' '.join(cmd)}", flush=True)
        if dry_run:
            continue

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
                print(format_bar(spec, step, status), end="", flush=True)

            for line in proc.stdout:
                log_file.write(line)
                log_file.flush()
                if "End to initialize" in line and status == "init":
                    status = "running"
                match = GLOBAL_STEP_RE.search(line)
                if match:
                    step = int(match.group(1))
                    status = "running"
                    if is_tty:
                        print(f"\r{format_bar(spec, step, status)}", end="", flush=True)
                    else:
                        pct = int(100 * min(step, spec.total_timesteps) / spec.total_timesteps)
                        if pct >= last_pct + 5:
                            last_pct = pct
                            print(format_bar(spec, step, status), flush=True)

            rc = proc.wait()

        final_status = "done" if rc == 0 else f"exit {rc}"
        if rc == 0:
            step = max(step, spec.total_timesteps)
        prefix = "\r" if is_tty else ""
        print(f"{prefix}{format_bar(spec, step, final_status)}", flush=True)
        if rc != 0:
            print(f"ERROR: {spec.exp_name} exited with code {rc} (see {log_path})", file=sys.stderr)
            return rc
    return 0


def run_parallel(specs: tuple[PilotSpec, ...], seed: int, dry_run: bool) -> int:
    """Run all pilot experiments concurrently with a live multi-line progress display."""
    log_dir = Path("pilot_logs")
    if not dry_run:
        log_dir.mkdir(parents=True, exist_ok=True)

    for spec in specs:
        cmd = build_command(spec, seed)
        log_path = log_dir / f"{spec.exp_name}_seed{seed}.log"
        print(f"==> Launching {spec.exp_name} (log: {log_path}): {' '.join(cmd)}", flush=True)

    if dry_run:
        return 0

    procs: list[subprocess.Popen[bytes]] = []
    log_files = []
    readers = []
    steps = [0] * len(specs)
    statuses = ["init"] * len(specs)

    for spec in specs:
        cmd = build_command(spec, seed)
        log_path = log_dir / f"{spec.exp_name}_seed{seed}.log"
        wf = log_path.open("wb")
        proc = subprocess.Popen(cmd, stdout=wf, stderr=subprocess.STDOUT, env=unbuffered_env())
        rf = log_path.open("r", encoding="utf-8", errors="replace")
        procs.append(proc)
        log_files.append(wf)
        readers.append(rf)

    is_tty = sys.stdout.isatty()
    if is_tty:
        for i, spec in enumerate(specs):
            print(format_bar(spec, steps[i], statuses[i]))
        sys.stdout.flush()

    last_non_tty_report = 0.0
    try:
        while True:
            all_done = True
            for i, (spec, proc, rf) in enumerate(zip(specs, procs, readers)):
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
                elif rc == 0:
                    steps[i] = max(steps[i], spec.total_timesteps)
                    statuses[i] = "done"
                else:
                    statuses[i] = f"exit {rc}"

            if is_tty:
                sys.stdout.write(f"\033[{len(specs)}A")
                for i, spec in enumerate(specs):
                    sys.stdout.write(f"\r\033[K{format_bar(spec, steps[i], statuses[i])}\n")
                sys.stdout.flush()
            else:
                now = time.monotonic()
                if all_done or now - last_non_tty_report >= 15.0:
                    last_non_tty_report = now
                    for i, spec in enumerate(specs):
                        print(format_bar(spec, steps[i], statuses[i]), flush=True)

            if all_done:
                break
            time.sleep(0.5)
    finally:
        for rf in readers:
            rf.close()
        for wf in log_files:
            wf.close()

    exit_code = 0
    for spec, proc in zip(specs, procs):
        rc = proc.returncode or 0
        if rc != 0:
            print(
                f"ERROR: {spec.exp_name} exited with code {rc} "
                f"(see pilot_logs/{spec.exp_name}_seed{seed}.log)",
                file=sys.stderr,
            )
            exit_code = rc
    return exit_code


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42, help="Training seed (default: 42)")
    parser.add_argument(
        "--parallel",
        action="store_true",
        help="Launch all 3 pilot runs concurrently (logs written to pilot_logs/)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print commands without executing them",
    )
    args = parser.parse_args()

    if args.parallel:
        return run_parallel(PILOTS, args.seed, args.dry_run)
    return run_sequential(PILOTS, args.seed, args.dry_run)


if __name__ == "__main__":
    raise SystemExit(main())
