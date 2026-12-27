"""Verify streamed RGB updates and compare grouped reads to the same resident batches."""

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

from run_jepa import WINDOWS


def samples(path, args, side, width, method, count):
    cmd = [args.binary, path, str(side), str(args.batch), method, str(count), str(width)]
    modes = ["encoder", "train"]
    if args.redraw:
        cmd.append("--redraw")
        modes.append("train-redraw")
    rows = csv.reader(subprocess.check_output(cmd, text=True).splitlines())
    status, batch, tokens, steps, group, actual, transfer, channels = next(rows)
    if (status != "verified" or actual in ("auto", "resident") or (method != "auto" and actual != method)
            or tuple(map(int, (batch, tokens, steps, group, channels))) != (
                args.batch, side**2, args.steps, count, width)):
        raise ValueError(f"unexpected streaming result for {cmd}")
    expected = {(mode, src, w) for mode in modes for src in (actual, "resident") for w in WINDOWS}
    for mode, b, n, s, src, w, us in rows:
        key = (mode, src, w)
        if (key not in expected or (b, n, s) != (batch, tokens, steps)
                or not math.isfinite(float(us)) or float(us) <= 0):
            raise ValueError(f"invalid or duplicate window {key}")
        expected.remove(key)
        yield actual, transfer, mode, batch, tokens, steps, src, w, us
    if expected:
        raise ValueError(f"missing stream windows {expected}")


def sweep(args):
    import numpy as np

    data = io.StringIO()
    writer = csv.writer(data, lineterminator="\n")
    writer.writerow("method transfer batches_per_window trial width mode batch tokens steps source window us".split())
    with tempfile.TemporaryDirectory(dir=args.scratch) as root:
        rng = np.random.default_rng(378)
        paths = {side: Path(root) / f"{side}.rgb" for side in args.sides}
        for side, path in paths.items():
            shape = (args.steps, args.batch, side * 4, side * 4, 3)
            rng.integers(0, 256, size=shape, dtype=np.uint8).tofile(path)
        for trial in range(1, args.trials + 1):
            order = args.sides
            if trial % 3 == 2:
                order = order[::-1]
            elif trial % 3 == 0:
                mid = len(order) // 2
                order = order[mid:] + order[:mid]
            for side in order:
                for width in args.widths:
                    print("Checking", trial, side**2, width, flush=True)
                    for method in ("auto", "mmap"):
                        for count in args.groups:
                            for actual, transfer, *row in samples(paths[side], args, side, width, method, count):
                                writer.writerow([actual, transfer, count, trial, width, *row])
    with args.out.open("xb") as file:
        file.write(gzip.compress(data.getvalue().encode(), mtime=0))


def report(path):
    values = defaultdict(lambda: defaultdict(list))
    with gzip.open(path, "rt") as file:
        for row in csv.DictReader(file):
            key = (int(row.get("width", 128)), row["method"], row["transfer"], int(row["batches_per_window"]),
                   row["mode"], int(row["batch"]), int(row["steps"]), int(row["tokens"]))
            values[key][row["source"]].append(float(row["us"]))
    print("width,method,transfer,group,mode,batch,steps,tokens,resident_us,streamed_us,streamed_p95_us,ratio,windows")
    for key, times in sorted(values.items()):
        resident, stream = times["resident"], sorted(times[key[1]])
        if len(stream) != len(resident) or not stream or len(stream) % len(WINDOWS):
            raise ValueError(f"incomplete window pairs for {key}")
        a, b = statistics.median(resident), statistics.median(stream)
        tail = stream[math.ceil(.95 * len(stream)) - 1]
        print(*key, round(a, 3), round(b, 3), round(tail, 3), round(b / a, 5), len(stream), sep=",")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--binary", type=Path, default=Path("build/jepa-stream"))
    parser.add_argument("--report", action="store_true")
    parser.add_argument("--redraw", action="store_true", help="also train with fresh target rectangles every batch")
    parser.add_argument("--scratch", type=Path)
    parser.add_argument("--sides", nargs="+", type=int, default=[8, 14, 24, 32, 48])
    parser.add_argument("--widths", nargs="+", type=int, default=[128])
    parser.add_argument("--groups", nargs="+", type=int, default=[1, 8])
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--trials", type=int, default=3)
    options = parser.parse_args()
    if not options.report:
        for sizes, multiple in ((options.sides, 2), (options.widths, 64), (options.groups, 1)):
            if len(set(sizes)) != len(sizes) or any(x < 1 or x % multiple for x in sizes):
                parser.error(f"expected distinct positive multiples of {multiple} in {sizes}")
        if min(options.steps, options.batch, options.trials) < 1:
            parser.error("use positive batch, step and trial counts")
        if max(options.groups) * options.batch * max(options.sides)**2 * 48 > 1 << 30:
            parser.error("Flywheel windows must fit in 1 GiB")
        if options.out.exists() or not options.out.name.endswith(".csv.gz"):
            parser.error("choose a new .csv.gz file")
        options.out.parent.mkdir(parents=True, exist_ok=True)
        sweep(options)
    report(options.out)
