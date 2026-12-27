"""Verify two LeJEPA updates and time fresh directions and complete training steps."""

import argparse
import csv
import gzip
import io
import math
import statistics
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np

from run_jepa import WINDOWS
from verify import compare


SKETCHES = (64, 256, 1024)
WIDTH = 128


def command(args, exe, path=""):
    # Keep the original fixed-batch binaries usable as controls.
    cmd = [exe, str(args.reps)]
    if args.batch != 32:
        return [*cmd, path, str(args.batch)]
    return [*cmd, path] if path else cmd


def verify(args, programs):
    with tempfile.TemporaryDirectory(dir=args.scratch) as root:
        paths = []
        for label, exe in programs:
            path = Path(root) / label
            path.mkdir()
            subprocess.run(command(args, exe, path), check=True)
            paths.append(path)
        with args.out.with_suffix("").with_suffix(".checks.csv").open("x") as file:
            checks = csv.writer(file, lineterminator="\n")
            checks.writerow(["batch", "sketches", "step", "values", "outside", "max_abs", "dir_diff",
                             "terms_diff", "loss_diff", "state_diff"])
            for n in SKETCHES:
                # Snapshots start with the directions, two terms and the weighted scalar loss.
                end = n * WIDTH
                previous = None
                for step in (1, 2):
                    files = [path / f"{n}-{step}.bin" for path in paths]
                    count, bad, worst = compare(files[1], files[0], False)
                    if bad or count <= end + 3:
                        raise ValueError(f"{n} directions, step {step}, invalid training snapshot")
                    data = [np.fromfile(path, np.float32) for path in files]
                    current = [x[:end] for x in data]
                    if previous and any(np.array_equal(a, b) for a, b in zip(previous, current)):
                        raise ValueError(f"reused directions at step {step}")
                    previous = current
                    delta = np.abs(data[0] - data[1])
                    checks.writerow([args.batch, n, step, count, bad, worst, delta[:end].max(),
                                     delta[end:end + 2].max(), delta[end + 2], delta[end + 3:].max()])


def samples(output):
    expected = {(str(n), mode, key) for n in SKETCHES for mode in ("draw", "train")
                for key in ["warm_ms", *WINDOWS]}
    expected.update((str(n), "train", "loss") for n in SKETCHES)
    for n, mode, key, value in csv.reader(output.splitlines()):
        if (n, mode, key) not in expected or not math.isfinite(float(value)) or (
            key != "loss" and float(value) <= 0
        ):
            raise ValueError(f"invalid LeJEPA sample {(n, mode, key, value)}")
        expected.remove((n, mode, key))
        yield n, mode, key, value
    if expected:
        raise ValueError(f"missing samples {expected}")


def sweep(args):
    programs = [("old", args.before), ("new", args.binary)]
    verify(args, programs)
    buf = io.StringIO()
    out = csv.writer(buf, lineterminator="\n")
    out.writerow(["version", "batch", "trial", "reps", "sketches", "mode", "key", "value"])
    times = defaultdict(list)
    for trial in range(1, args.trials + 1):
        for version, exe in programs if trial % 2 else reversed(programs):
            output = subprocess.check_output(command(args, exe), text=True)
            for n, mode, key, value in samples(output):
                out.writerow([version, args.batch, trial, args.reps, n, mode, key, value])
                if key in WINDOWS:
                    times[int(n), mode, version].append(float(value) * 1000)
    with args.out.open("xb") as file:
        file.write(gzip.compress(buf.getvalue().encode(), mtime=0))
    print("directions mode version median_us p95_us")
    for group, values in sorted(times.items()):
        p95 = sorted(values)[math.ceil(.95 * len(values)) - 1]
        print(*group, f"{statistics.median(values):.3f}", f"{p95:.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--binary", type=Path, default=Path("build/lejepa-steps"))
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--scratch", type=Path)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--reps", type=int, default=8)
    options = parser.parse_args()
    if min(options.batch, options.trials, options.reps) < 1:
        parser.error("batch, trial and repetition counts must be positive")
    if not options.out.name.endswith(".csv.gz") or options.out.exists():
        parser.error("choose a new .csv.gz file")
    options.out.parent.mkdir(parents=True, exist_ok=True)
    sweep(options)
