"""Verify two LeJEPA updates and time fresh directions and complete training steps."""

import argparse
import csv
import gzip
import io
import math
import statistics
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np

from run_jepa import WINDOWS
from verify import compare


SKETCHES = (64, 256, 1024)
WIDTH = 128
TORCH = ("eager", "graph", "compile-graph")


def command(args, exe, path=""):
    # Keep the original fixed-batch binaries usable as controls.
    cmd = [exe, str(args.reps)]
    if args.crops:
        return [*cmd, path, str(args.batch), "crops"]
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


def reference(args, engine, path=None):
    cmd = [sys.executable, Path(__file__).with_name("lejepa_reference.py"), engine,
           "--batch", str(args.batch), "--reps", str(args.reps)]
    if args.crops:
        cmd.append("--crops")
    return [*cmd, "--check", path] if path else cmd


def verify_torch(args):
    with tempfile.TemporaryDirectory(dir=args.scratch) as root:
        subprocess.run(command(args, args.binary, root), check=True)
        with args.out.with_suffix("").with_suffix(".checks.csv").open("x") as file:
            checks = csv.writer(file, lineterminator="\n")
            checks.writerow(["engine", "batch", "directions", "step", "values", "outside",
                             "max_abs", "consistency", "penalty", "loss", "state"])
            for engine in TORCH:
                output = subprocess.check_output(reference(args, engine, root), text=True)
                expected = {(str(n), step) for n in SKETCHES for step in ("1", "2")}
                for row in csv.reader(output.splitlines()):
                    if (len(row) != 9 or int(row[2]) < 4 or int(row[3])
                            or not all(math.isfinite(float(x)) for x in row[4:])):
                        raise ValueError(f"invalid {engine} comparison {row}")
                    expected.remove(tuple(row[:2]))
                    checks.writerow([engine, args.batch, *row])
                if expected:
                    raise ValueError(f"missing checks for {engine} {expected}")


def samples(output, torch=False):
    modes = ("train",) if torch else ("draw", "train")
    expected = {(str(n), mode, key) for n in SKETCHES for mode in modes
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
    if args.torch:
        programs = [("mojo", args.binary), *((name, None) for name in TORCH)]
        verify_torch(args)
    else:
        programs = [("old", args.before), ("new", args.binary)]
        verify(args, programs)
    buf = io.StringIO()
    out = csv.writer(buf, lineterminator="\n")
    out.writerow(["version", "batch", "trial", "reps", "sketches", "mode", "key", "value", "local_views"])
    times = defaultdict(list)
    for trial in range(1, args.trials + 1):
        order = programs if trial % 2 else programs[::-1]
        shift = ((trial - 1) // 2) % len(order) if args.torch else 0
        for version, exe in order[shift:] + order[:shift]:
            print("Timing", args.batch, trial, version, flush=True)
            cmd = command(args, exe) if exe else reference(args, version)
            output = subprocess.check_output(cmd, text=True)
            for n, mode, key, value in samples(output, torch=exe is None):
                out.writerow([version, args.batch, trial, args.reps, n, mode, key, value, 6 if args.crops else 0])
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
    comparison = parser.add_mutually_exclusive_group(required=True)
    comparison.add_argument("--before", type=Path)
    comparison.add_argument("--torch", action="store_true", help="compare PyTorch eager, CUDA graph and compiled graph")
    parser.add_argument("--scratch", type=Path)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--crops", action="store_true", help="add six local crops to the two global views")
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--reps", type=int, default=8)
    options = parser.parse_args()
    if min(options.batch, options.trials, options.reps) < 1:
        parser.error("batch, trial and repetition counts must be positive")
    if not options.out.name.endswith(".csv.gz") or options.out.exists():
        parser.error("choose a new .csv.gz file")
    options.out.parent.mkdir(parents=True, exist_ok=True)
    sweep(options)
