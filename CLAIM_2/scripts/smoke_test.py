"""Run all six local validation cells; retain artifacts and report failures."""
import sys

from scripts.run_experiments import main


if __name__ == "__main__":
    raise SystemExit(main(["--smoke", "--seeds", "42", "--output-dir", ".validation/smoke", *sys.argv[1:]]))
