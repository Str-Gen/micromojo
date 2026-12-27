"""Rotate prebuilt FP32 image predictors and compare two updates per shape."""

import argparse
import csv
import gzip
import shutil
import subprocess
import tempfile
from pathlib import Path

from run_jepa import FIELDS, METRICS, SNAPSHOTS, report, samples
from verify import compare


def command(args, binary, engine, width, side):
    cmd = [binary.resolve(), engine, str(args.reps), str(side), "4", "selected", "--width", str(width)]
    if args.blocks != 2:
        cmd.extend(["--blocks", str(args.blocks)])
    return cmd


def check(args, width, side, writer):
    with tempfile.TemporaryDirectory(dir=args.scratch) as root:
        paths = {}

        def verify(key, reference, exact):
            for name in SNAPSHOTS:
                n, bad, error = compare(paths[key] / name, paths[reference] / name, exact)
                writer.writerow([width, side**2, args.blocks, *key, *reference, name, int(exact), n, bad, error])
                if bad:
                    raise ValueError(f"{key} vs {reference} failed for {bad} values in {name}")

        for binary in args.binaries:
            for engine in ("gpu", "replay"):
                dest = paths[binary.name, engine] = Path(root) / f"{binary.name}-{engine}"
                dest.mkdir()
                subprocess.run([*command(args, binary, engine, width, side), dest], check=True)
            verify((binary.name, "replay"), (binary.name, "gpu"), True)
            shutil.rmtree(paths.pop((binary.name, "gpu")))
            if binary != args.binaries[0]:
                verify((binary.name, "replay"), (args.binaries[0].name, "replay"), False)
                shutil.rmtree(paths.pop((binary.name, "replay")))


def sweep(args):
    # The longest grids fit the compact encoder. Use --sides to override.
    widths = args.widths or (128, 384, 768)
    if any(w < 1 or w % 64 for w in widths) or len(set(widths)) != len(widths):
        raise ValueError("use distinct positive multiples of 64 for --width")
    shapes = [(w, n) for w in widths
              for n in (args.sides or ([8, 14, 24, 32, 48] if w == 128 else [8, 14, 24]))]
    if (args.reps < 1 or args.blocks < 1 or len(shapes) != len(set(shapes))
            or any(n < 2 or n % 2 or n**2 // 2 % args.blocks for _, n in shapes)):
        raise ValueError("use positive counts and distinct even sides with equal target blocks")
    binaries = args.binaries
    if len(binaries) < 2 or len({p.name for p in binaries}) != len(binaries):
        raise ValueError("supply at least two binaries with distinct file names")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if not args.out.name.endswith(".csv.gz") or args.out.exists():
        raise ValueError("choose a new .csv.gz file")
    with args.out.with_suffix("").with_suffix(".checks.csv").open("x", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["width", "tokens", "blocks", "build", "engine", "reference", "execution",
                         "file", "bitwise", "values", "outside", "max_abs"])
        for width, side in shapes:
            print("Checking", width, side, flush=True)
            check(args, width, side, writer)
            file.flush()
    with gzip.open(args.out, "xt", newline="") as file:
        out = csv.writer(file, lineterminator="\n")
        out.writerow([*FIELDS, "blocks", "trial", "reps", *METRICS])
        for i in range(3):
            for j, (width, side) in enumerate(shapes[::1 if i % 2 == 0 else -1]):
                offset = (i + j) % len(binaries)
                for binary in binaries[offset:] + binaries[:offset]:
                    print("Timing", i + 1, width, side, binary, flush=True)
                    data = subprocess.check_output(command(args, binary, "replay", width, side), text=True)
                    for mode, variant, values in samples(data, 4, side, "selected", blocks=args.blocks):
                        out.writerow([4, side**2, width, mode, variant, f"{binary.name}-replay",
                                      args.blocks, i + 1, args.reps, *values])
    report(args.out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--binaries", type=Path, nargs="+", required=True, help="first is the baseline")
    parser.add_argument("--scratch", type=Path)
    parser.add_argument("--sides", type=int, nargs="+")
    parser.add_argument("--width", dest="widths", type=int, action="append",
                        help="repeat to select encoder widths (defaults to 128, 384 and 768)")
    parser.add_argument("--blocks", type=int, default=2)
    parser.add_argument("--reps", type=int, default=16)
    sweep(parser.parse_args())
