"""Check that two TensorBoard runs logged identical scalars (except time-based ones).

Used to show that a code change leaves training unchanged: run the same command with a fixed
seed on the old and the new code, then compare the two run directories. Training is
reproducible with a fixed seed on the same machine, so any change in the algorithm shows up as
a difference. See experiment_log.md for the Atari check against commit 8b26e1d.

Usage:
    uv run python same_scalars.py RUN_DIR_A RUN_DIR_B
"""

import sys

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

IGNORE = {"charts/SPS"}  # steps per second depends on the machine's load, not on the algorithm


def scalars(path):
    acc = EventAccumulator(path, size_guidance={"scalars": 0})  # 0 = load every value
    acc.Reload()
    return {tag: [(e.step, e.value) for e in acc.Scalars(tag)] for tag in acc.Tags()["scalars"]}


if __name__ == "__main__":
    a, b = scalars(sys.argv[1]), scalars(sys.argv[2])
    tags = sorted((set(a) | set(b)) - IGNORE)
    bad = [t for t in tags if a.get(t) != b.get(t)]
    for t in tags:
        print(f"{'DIFFERENT' if t in bad else 'same     '}  {t:35s} {len(a.get(t, []))} values")
    print("RESULT:", "identical" if not bad else f"{len(bad)} tags differ")
    sys.exit(1 if bad else 0)
