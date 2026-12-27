"""Verify and time whole-batch and two-shard JEPA updates on the same pair."""

import argparse
import csv
import gzip
import io
import math
import statistics
import subprocess
import sys
from collections import defaultdict
from pathlib import Path


def cases(model, batch_sweep=False):
    if model == "jepa":
        # Increase work at fixed gradient volume. Cap the larger grid
        # at 64 images since GPU 0 also retains the unsplit computation.
        if batch_sweep:
            return [(w, patches, b) for w in (128, 384, 768) for patches in (196, 576)
                    for b in (8, 16, 32, 64, 128) if patches == 196 or b <= 64]
        # Width, patch count, global batch. Keep the uneven split.
        return [(w, s * s, 8) for w in (128, 384, 768)
                for s in ((8, 14, 24, 32, 48) if w == 128 else (8, 14, 24))] + [(128, 196, 5)]
    if model in ("lejepa", "lejepa-crops"):
        if batch_sweep:
            sizes = [(n, k) for n in (512, 1024, 2048, 4096) for k in (64, 1024)]
        else:
            sizes = [(5, 11)] + [(n, k) for n in (32, 128, 512) for k in (64, 256, 1024)]
        return [(p, b, d) for b, d in sizes for p in ("features", "moments")]
    raise ValueError(f"unknown model {model}")


def run(model, method, binaries, reps, batch_sweep=False):
    shapes = cases(model, batch_sweep)
    for trial in range(1, 4):
        for i, (x, y, z) in enumerate(shapes[::1 if trial % 2 else -1]):
            args = [math.isqrt(y), z, reps, x] if model == "jepa" else [x, y, z, reps]
            title = [y, z, reps, x] if model == "jepa" else args
            if model == "lejepa-crops":
                args = [*args, "crops"]
            start = (i + trial - 1) % len(binaries)
            for binary in binaries[start:] + binaries[:start]:
                print("Timing", trial, binary.name, method, *args, file=sys.stderr, flush=True)
                data = subprocess.check_output([binary.resolve(), method, *map(str, args)], text=True)
                if not data:
                    raise ValueError(f"{binary} returned no records")
                for row in csv.reader(data.splitlines()):
                    if row[1:7] != [model, method, *map(str, title)]:
                        raise ValueError(f"unexpected benchmark output {row}")
                    yield [str(trial), binary.name, *row]


def report(rows, batch_sweep=False):
    times = defaultdict(dict)
    checks = defaultdict(dict)
    sizes = defaultdict(dict)
    runs = set()
    for trial, build, kind, model, method, a, b, c, d, *values in rows:
        if model == "jepa":
            shape, reps = (int(d), int(a), int(b)), int(c)
        else:
            shape, reps = (a, int(b), int(c)), int(d)
        if reps < 1 or method not in ("auto", "peer", "staged"):
            raise ValueError("invalid repetitions or transport")
        key = build, shape
        runs.add((model, method, reps))
        if kind == "time":
            variant, window, value = values
            table, slot, item = times[key], (int(trial), int(variant), int(window)), float(value)
            if not math.isfinite(item) or item <= 0:
                raise ValueError("invalid window duration")
        elif kind == "verified":
            errors = list(map(float, values[1:]))
            if len(errors) != (1 if model == "jepa" else 3) or not all(math.isfinite(e) and e >= 0 for e in errors):
                raise ValueError("invalid verification record")
            table, slot, item = checks[key], (int(trial), int(values[0])), max(errors)
        elif kind in ("buffers", "loss-bytes"):
            if kind == "buffers" and values.pop(0) != ("pair" if model == "jepa" else "gradients"):
                raise ValueError("unexpected gradient buffer")
            table, slot, item = sizes[key], (int(trial), kind), tuple(map(int, values))
        else:
            raise ValueError(f"unknown record {kind}")
        if slot in table:
            raise ValueError(f"duplicate {kind} for {key} {slot}")
        table[slot] = item

    if len(runs) != 1:
        raise ValueError("expected one model, transport and repetition count")
    (model, method, reps), = runs
    shapes = cases(model, batch_sweep)
    builds = {name for name, _ in times}
    expected = {(build, s) for build in builds for s in shapes}
    if not expected or times.keys() != checks.keys() or checks.keys() != sizes.keys() or times.keys() != expected:
        raise ValueError("missing shapes, checks or buffers")
    trials = range(1, 4)
    labels = ["width", "patches", "batch"] if model == "jepa" else ["message", "batch", "directions"]
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(["build", "transport", *labels, "reps", "single_us", "single_p95", "pair_us", "pair_p95",
                  "speedup", "worst_check", "gradient_bytes", "loss_bytes",
                  "exchanges", "gradient_device_bytes", "gradient_pinned_bytes", "loss_pinned_bytes"])
    transfers = {}
    for key in sorted(expected):
        build, shape = key
        if (times[key].keys() != {(t, v, w) for t in trials for v in (0, 1) for w in range(1, 8)}
                or checks[key].keys() != {(t, i) for t in trials for i in (1, 2)}):
            raise ValueError(f"incomplete windows or updates for {key}")
        kinds = ["buffers"] if model == "jepa" else ["buffers", "loss-bytes"]
        buffers = sizes[key]
        if (buffers.keys() != {(t, k) for t in trials for k in kinds}
                or any(buffers[t, k] != buffers[1, k] for t in trials for k in kinds)):
            raise ValueError(f"inconsistent buffer records for {key}")
        gradients = buffers[1, "buffers"]
        if batch_sweep and transfers.setdefault((build, shape[0]), gradients) != gradients:
            raise ValueError(f"gradient exchange changed within the batch sweep for {key}")
        peer, exchanges, volume, scratch, staged = gradients
        loss, host = buffers.get((1, "loss-bytes"), (0, 0))
        actual = "peer" if peer else "staged"
        if (peer not in (0, 1) or method not in ("auto", actual) or min(exchanges, volume, scratch) <= 0
                or min(staged, host) < 0 or (staged == 0) != bool(peer)
                or (model != "jepa" and (loss <= 0 or (host == 0) != bool(peer)))):
            raise ValueError(f"unexpected transfer path for {key}")
        if model != "jepa":
            message, batch, directions = shape
            # Features cover both shards together. Each device sends a
            # real and imaginary mean at all 17 knots in the other mode.
            views = 8 if model == "lejepa-crops" else 2
            values = batch * 128 if message == "features" else 2 * 2 * directions * 17
            if loss != 4 * views * values:
                raise ValueError(f"wrong loss message volume for {key}")
        stats = []
        for variant in (0, 1):
            samples = sorted(t for (_, v, _), t in times[key].items() if v == variant)
            stats.extend([statistics.median(samples), samples[math.ceil(.95 * len(samples)) - 1]])
        out.writerow([build, actual, *shape, reps, *(round(x, 3) for x in stats), round(stats[0] / stats[2], 4),
                      max(checks[key].values()), volume, loss, exchanges, scratch, staged, host])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--report", action="store_true")
    parser.add_argument("--model", choices=("jepa", "lejepa", "lejepa-crops"), default="jepa")
    parser.add_argument("--batch-sweep", action="store_true",
                        help="run or report increasing global batch sizes at fixed gradient volume")
    parser.add_argument("--method", choices=("auto", "peer", "staged"), default="auto")
    parser.add_argument("--binaries", type=Path, nargs="+")
    parser.add_argument("--reps", type=int)
    args = parser.parse_args()
    if args.report:
        with gzip.open(args.archive, "rt") as file:
            report(csv.reader(file), args.batch_sweep)
    else:
        paths = args.binaries or [Path(f"build/{args.model.removesuffix('-crops')}-pair")]
        if args.archive.exists() or not args.archive.name.endswith(".csv.gz"):
            parser.error("choose a new .csv.gz archive")
        if len(set(p.name for p in paths)) != len(paths) or (args.reps is not None and args.reps <= 0):
            parser.error("choose distinct binary names and positive repetitions")
        count = args.reps or (10 if args.model == "jepa" else 8)
        data = list(run(args.model, args.method, paths, count, args.batch_sweep))
        report(data, args.batch_sweep)
        buf = io.StringIO()
        csv.writer(buf, lineterminator="\n").writerows(data)
        args.archive.parent.mkdir(parents=True, exist_ok=True)
        with args.archive.open("xb") as file:
            file.write(gzip.compress(buf.getvalue().encode(), mtime=0))
