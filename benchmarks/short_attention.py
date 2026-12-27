"""Verify the short attention grid and compare replay medians and p95s."""

import argparse
import csv
import gzip
import math
import statistics
import subprocess
from collections import defaultdict
from pathlib import Path


HEADER = "trial build batch queries keys heads width mode metric value".split()
WINDOWS = tuple(map(str, range(1, 8)))


def sweep(path, binaries, boundary):
    with gzip.open(path, "xt") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(HEADER)
        for trial, order in enumerate((binaries, reversed(binaries), binaries), 1):
            for exe in order:
                for batch in ((1,) if boundary else (1, 4)):
                    print("Timing", trial, exe.name, batch, flush=True)
                    args = ["boundary"] if boundary else ["short", "32", str(batch)]
                    out = subprocess.check_output([exe.resolve(), *args], text=True)
                    for row in csv.reader(out.splitlines()):
                        if int(row[0]) != batch:
                            raise ValueError(f"wrong batch from {exe}")
                        writer.writerow([trial, exe.name, *row])


def report(path, sms=None, boundary=False, control=None):
    runs = defaultdict(lambda: defaultdict(dict))
    with gzip.open(path, "rt") as file:
        reader = csv.reader(file)
        if next(reader, None) != HEADER:
            raise ValueError("unexpected short attention header")
        for trial, build, b, q, k, h, d, mode, metric, value in reader:
            shape = tuple(map(int, (b, q, k, h, d)))
            slot = int(trial), metric
            data = runs[build][shape, mode]
            x = float(value)
            if slot in data or not math.isfinite(x) or x < 0 or (metric in WINDOWS and not x):
                raise ValueError(f"duplicate or invalid result for {build} {shape} {mode} {slot}")
            data[slot] = x
    if len(runs) < 2:
        raise ValueError("need a control and at least one other build")
    if control is None:
        control = next(iter(runs))
    if control not in runs:
        raise ValueError(f"unknown control {control}, expected one of {list(runs)}")
    others = [name for name in runs if name != control]
    shapes = {shape for shape, _ in runs[control]}
    expected = {(shape, mode) for shape in shapes for mode in ("infer", "vjp")}
    count = 330 if boundary else 448
    if len(shapes) != count or any(cases.keys() != expected for cases in runs.values()):
        raise ValueError(f"expected the same {count} shapes in both modes for every build")

    def summary(data):
        windows = sorted(data[i, name] for i in range(1, 4) for name in WINDOWS)
        return statistics.median(windows), windows[math.ceil(0.95 * len(windows)) - 1]

    ratios = defaultdict(list)
    for shape, mode in sorted(expected):
        signals = [f"mean_square_{i}" for i in range(4 if mode == "vjp" else 1)]
        slots = {(i, name) for i in range(1, 4) for name in (*WINDOWS, "warm_ms", *signals)}
        data = {build: cases[shape, mode] for build, cases in runs.items()}
        if any(samples.keys() != slots for samples in data.values()):
            raise ValueError(f"incomplete windows or checksums for {shape} {mode}")
        for signal in signals:
            values = [samples[i, signal] for samples in data.values() for i in range(1, 4)]
            if max(values) - min(values) > 2e-5 + 2e-4 * min(values):
                raise ValueError(f"checksum mismatch for {shape} {mode} {signal}")
        groups = ["all"]
        b, q, k, h, d = shape
        if boundary:
            groups.append(f"d{d}")
            if d == 32:
                blocks = b * h * ((q + 15) // 16)
                groups.append("one-wave" if blocks <= 82 else "extra-wave")
        elif sms:
            # Two 32-channel query rows count as one 64-channel row.
            work = b * q * h * d if 24 <= q <= k and k >= 32 else 0
            groups.append("8+" if work >= 8 * sms * 64 else "4-8" if work >= 4 * sms * 64 else "other")
        median, tail = summary(data[control])
        for build in others:
            new, p95 = summary(data[build])
            for group in groups:
                ratios[build, group, mode].append((median / new, tail / p95, shape))

    print("control build group mode cases median_ratio p95_ratio wins below_95pct minimum worst_shape")
    for key, records in sorted(ratios.items()):
        medians, tails, _ = zip(*records)
        lowest, _, shape = min(records)
        print(control, *key, len(records), round(statistics.geometric_mean(medians), 4),
              round(statistics.geometric_mean(tails), 4), sum(v > 1 for v in medians),
              sum(v < 0.95 for v in medians), round(lowest, 4), "x".join(map(str, shape)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    grid = parser.add_mutually_exclusive_group()
    grid.add_argument("--sms", type=int, help="group by equivalent 64-channel query rows per SM")
    grid.add_argument("--boundary", action="store_true", help="use 330 short grids near the 82-SM cutoff")
    parser.add_argument("--control", help="compare against this build (default is the first in the archive)")
    parser.add_argument("--binaries", type=Path, nargs="+", help="measure these builds before reporting")
    args = parser.parse_args()
    if args.sms is not None and args.sms < 1:
        parser.error("use a positive SM count")
    if args.binaries:
        if len(args.binaries) < 2 or len(set(p.name for p in args.binaries)) != len(args.binaries):
            parser.error("use at least two binaries with distinct names")
        sweep(args.archive, args.binaries, args.boundary)
    report(args.archive, args.sms, args.boundary, args.control)
