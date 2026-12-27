"""Rotate prebuilt product binaries or rescore their synchronized windows."""

import argparse
import csv
import gzip
import math
import statistics
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

CASES = {"partial": 360, "aligned": 297, "narrow": 203}
ALIGNED = {"aligned": CASES["aligned"]}
MIXED = {"bf16-partial": 240, "bf16-aligned": 240, "bf16-odd": 120}
PATCHES = {name.replace("bf16", "fp32"): count for name, count in MIXED.items()}
REDUCTIONS = {"reduction": 288}
EDGES = {"reduction-edges": 288}
LONG = {"reduction-long": 336}
RAGGED = {"ragged": 270}
HEADER = ["trial", "build", "group", "m", "n", "k", "layout", "window", "us"]


def sweep(path, binaries, groups=CASES):
    with gzip.open(path, "xt") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(HEADER)
        for i in range(3):
            for j, group in enumerate(list(groups)[::1 if i % 2 == 0 else -1]):
                offset = (i + j) % len(binaries)
                for exe in binaries[offset:] + binaries[:offset]:
                    print("Timing", i + 1, group, exe, flush=True)
                    rows = subprocess.check_output([exe.resolve(), "28", group], text=True)
                    for row in csv.reader(rows.splitlines()):
                        writer.writerow([i + 1, exe.name, group, *row])
                    file.flush()


def report(path, expected=None):
    timings = defaultdict(lambda: defaultdict(dict))
    with gzip.open(path, "rt") as file:
        reader = csv.reader(file)
        if next(reader, None) != HEADER:
            raise ValueError("unexpected rectangular product header")
        for trial, build, group, m, n, k, layout, window, value in reader:
            key = group, int(m), int(n), int(k), layout
            slot = int(trial), int(window)
            samples = timings[build][key]
            us = float(value)
            if (layout not in ("NN", "NT", "TN") or (group.startswith("reduction") and layout != "TN")
                    or min(key[1:4]) < 1 or slot in samples
                    or not (1 <= slot[0] <= 3 and 1 <= slot[1] <= 7) or not math.isfinite(us) or us <= 0):
                raise ValueError(f"invalid sample for {build} {key} {slot}")
            samples[slot] = us
    if len(timings) < 2:
        raise ValueError("need a baseline and at least one comparison")
    first, *rest = timings
    cases = timings[first].keys()
    counts = Counter(key[0] for key in cases)
    if counts not in (CASES, ALIGNED, MIXED, PATCHES, REDUCTIONS, EDGES, LONG, RAGGED) or (expected and counts != expected):
        raise ValueError("missing or unexpected shapes")
    summary = {}
    for build, rows in timings.items():
        if rows.keys() != cases or any(len(values) != 21 for values in rows.values()):
            raise ValueError(f"incomplete windows for {build}")
        summary[build] = {key: (statistics.median(v.values()), sorted(v.values())[19]) for key, v in rows.items()}
    print("baseline build group cases median_gmean p95_gmean wins min_ratio")
    for build in rest:
        for group in [*counts, "all"]:
            ratios = [(summary[first][key][0] / summary[build][key][0],
                       summary[first][key][1] / summary[build][key][1])
                      for key in cases if group in ("all", key[0])]
            gains, tails = zip(*ratios)
            print(first, build, group, len(gains), f"{statistics.geometric_mean(gains):.4f}",
                  f"{statistics.geometric_mean(tails):.4f}", sum(t > 1 for t in gains), f"{min(gains):.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--binaries", type=Path, nargs="+", help="create a fresh archive with the baseline first")
    grid = parser.add_mutually_exclusive_group()
    grid.add_argument("--aligned", dest="groups", action="store_const", const=ALIGNED,
                      help="repeat only the aligned group from the main FP32 grid")
    grid.add_argument("--bf16", dest="groups", action="store_const", const=MIXED,
                      help="measure BF16 patch projections including packing")
    grid.add_argument("--patches", dest="groups", action="store_const", const=PATCHES,
                      help="measure the same patch projections in FP32")
    grid.add_argument("--reductions", dest="groups", action="store_const", const=REDUCTIONS,
                      help="measure FP32 weight gradients with varying reduction lengths")
    grid.add_argument("--reduction-edges", dest="groups", action="store_const", const=EDGES,
                      help="measure FP32 weight gradients with small, large and partial output grids")
    grid.add_argument("--reduction-long", dest="groups", action="store_const", const=LONG,
                      help="measure FP32 weight gradients over up to 131072 activation rows")
    grid.add_argument("--ragged", dest="groups", action="store_const", const=RAGGED,
                      help="exercise partial FP32 vectors in all three product orientations")
    args = parser.parse_args()
    if args.binaries:
        if len(args.binaries) < 2 or len({p.name for p in args.binaries}) != len(args.binaries):
            parser.error("provide at least two binaries with distinct file names")
        args.groups = args.groups or CASES
        sweep(args.archive, args.binaries, args.groups)
    elif args.groups:
        parser.error("choose a grid only for new measurements with --binaries")
    report(args.archive, args.groups)
