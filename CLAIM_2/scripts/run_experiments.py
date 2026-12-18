"""Print or execute selected factorial cells sequentially."""
import argparse
import itertools
from pathlib import Path
import shlex
import signal
import subprocess
import sys

ALGOS = ("ppo", "dqn", "discrete_sac")
ROOT = Path(__file__).resolve().parents[1]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--algorithms", nargs="+", choices=ALGOS, default=ALGOS)
    p.add_argument("--rnd", choices=["on", "off", "both"], default="both")
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 456])
    p.add_argument("--total-timesteps", type=int)
    p.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    p.add_argument("--output-dir", default="results")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args(argv)
    if not (args.dry_run or args.smoke or args.total_timesteps):
        p.error("Supply an explicit budget for a non-smoke experiment")
    modes = ["off", "on"] if args.rnd == "both" else [args.rnd]
    failures = []
    child = None
    requested = None

    def forward(signum, _frame):
        nonlocal requested
        requested = signum
        if child is not None:
            try:
                child.send_signal(signum)
            except ProcessLookupError:
                pass

    previous = {sig: signal.signal(sig, forward) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        for seed, algo, rnd in itertools.product(args.seeds, args.algorithms, modes):
            if requested is not None:
                break
            cmd = [sys.executable, str(ROOT / "train.py"), "--algo", algo,
                   "--rnd" if rnd == "on" else "--no-rnd", "--seed", str(seed),
                   "--device", args.device, "--output-dir", args.output_dir]
            if args.total_timesteps is not None:
                cmd += ["--total-timesteps", str(args.total_timesteps)]
            if args.smoke:
                cmd.append("--smoke")
            print(shlex.join(cmd), flush=True)
            if not args.dry_run and requested is None:
                child = subprocess.Popen(cmd)
                if requested is not None:
                    forward(requested, None)
                code = child.wait()
                child = None
                if code and requested is None:
                    failures.append((algo, rnd, seed, code))
    finally:
        for sig, original in previous.items():
            signal.signal(sig, original)
    for algo, rnd, seed, code in failures:
        print(f"FAILED: {algo}, RND {rnd}, seed {seed}, exit {code}", file=sys.stderr)
    return 128 + requested if requested is not None else int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
