"""Measure the cost and numerical effect of BF16 projections in one JEPA model."""

import argparse
import csv
import gzip
import io
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from run_jepa import FIELDS, METRICS, SNAPSHOTS, report, samples
from verify import compare


def difference(mixed, fp32):
    """Report FP32-band crossings between precisions separately from replay errors."""
    x = np.memmap(mixed, dtype=np.float32, mode="r")
    y = np.memmap(fp32, dtype=np.float32, mode="r")
    if x.shape != y.shape:
        raise ValueError(f"mismatched precision snapshots for {mixed.name}")
    bad, worst, squares = 0, 0.0, 0.0
    for start in range(0, len(x), 1 << 20):
        section = slice(start, start + (1 << 20))
        delta = np.abs(x[section].astype(np.float64) - y[section])
        bad += np.count_nonzero(delta > 2e-5 + 2e-4 * np.abs(y[section]))
        worst = max(worst, delta.max())
        squares += np.sum(delta * delta)
    return bad, worst, (squares / len(x)) ** .5


def command(args, exe, mode, width, side):
    return [exe, mode, str(args.reps), str(side), str(args.batch), "selected", "--width", str(width)]


def verify(args, programs, width, side, writer):
    with tempfile.TemporaryDirectory(dir=args.scratch) as root:
        paths = {}
        for precision, exe in programs.items():
            for mode in (["replay"] if precision == "before-bf16" else ["gpu", "replay"]):
                path = paths[precision, mode] = Path(root) / f"{precision}-{mode}"
                path.mkdir()
                subprocess.run([*command(args, exe, mode, width, side), path], check=True)

        for file in SNAPSHOTS:
            errors = []
            for precision in ("fp32", "bf16"):
                path = paths[precision, "replay"] / file
                count, bad, _ = compare(path, paths[precision, "gpu"] / file, True)
                if bad:
                    raise ValueError(f"replay changed {bad} {precision} values in {file}")
                errors.append(bad)
            fp32 = paths["fp32", "replay"] / file
            mixed = paths["bf16", "replay"] / file
            if args.before_bf16:
                _, bad, _ = compare(mixed, paths["before-bf16", "replay"] / file, True)
                if bad:
                    raise ValueError(f"the BF16 comparison changed {bad} values in {file}")
                errors.append(bad)
            deltas = difference(mixed, fp32)
            losses = ["", ""]
            if file.startswith("train"):
                # Teacher features and predictions each occupy B*N*width/2 floats.
                offset = 4 * args.batch * side**2 * width
                losses = [np.fromfile(path, np.float32, count=1, offset=offset)[0] for path in (fp32, mixed)]
            writer.writerow([args.batch, side**2, width, file, count, *errors, *deltas, *losses])


def sweep(args):
    shapes = [(w, s) for w in args.widths for s in args.sides]
    programs = {"fp32": args.fp32, "bf16": args.bf16}
    extra = []
    if args.before_bf16:
        programs["before-bf16"] = args.before_bf16
        extra.append("before_bf16_errors")
    engines = list(programs)
    checks = args.out.with_suffix("").with_suffix(".checks.csv")
    with checks.open("x", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["batch", "tokens", "width", "file", "values_per_precision",
                         "fp32_replay_errors", "bf16_replay_errors", *extra, "outside_fp32_band",
                         "max_abs", "rms", "fp32_loss", "bf16_loss"])
        for width, side in shapes:
            print("Checking", width, side**2, flush=True)
            verify(args, programs, width, side, writer)
            file.flush()
    buf = io.StringIO()
    out = csv.writer(buf, lineterminator="\n")
    out.writerow([*FIELDS, "trial", "reps", *METRICS])
    for trial in range(1, args.trials + 1):
        indices = range(len(shapes))
        for i in indices if trial % 2 else reversed(indices):
            width, side = shapes[i]
            shift = (trial - 1 + i) % len(engines)
            for precision in engines[shift:] + engines[:shift]:
                print("Timing", trial, precision, width, side**2, flush=True)
                cmd = command(args, programs[precision], "replay", width, side)
                data = subprocess.check_output(cmd, text=True)
                tag = "selected" if precision == "fp32" else "bf16-selected"
                for mode, how, values in samples(data, args.batch, side, tag):
                    out.writerow([args.batch, side**2, width, mode, how.removeprefix("bf16-"),
                                  f"replay-{precision}", trial, args.reps, *values])
    with args.out.open("xb") as file:
        file.write(gzip.compress(buf.getvalue().encode(), mtime=0))
    report(args.out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--fp32", type=Path, default=Path("build/jepa-steps"))
    parser.add_argument("--bf16", type=Path, default=Path("build/jepa-steps-bf16"))
    parser.add_argument("--before-bf16", type=Path, help="also check bitwise equality to an earlier BF16 build")
    parser.add_argument("--scratch", type=Path)
    parser.add_argument("--widths", type=int, nargs="+", default=[128, 384, 768])
    parser.add_argument("--sides", type=int, nargs="+", default=[8, 14, 24])
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--reps", type=int, default=16)
    parser.add_argument("--trials", type=int, default=3)
    options = parser.parse_args()
    if min(options.trials, options.batch, options.reps, *options.widths, *options.sides) < 1:
        parser.error("all sizes and repetition counts must be positive")
    for dimensions, block in ((options.widths, 64), (options.sides, 2)):
        if len(set(dimensions)) != len(dimensions) or any(x % block for x in dimensions):
            parser.error(f"use distinct positive multiples of {block} for each dimension")
    if not options.out.name.endswith(".csv.gz") or options.out.exists():
        parser.error("choose a new .csv.gz file")
    options.out.parent.mkdir(parents=True, exist_ok=True)
    sweep(options)
