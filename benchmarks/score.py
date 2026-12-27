"""Combine complete step runs or rescore the checked-in samples with Python's standard library."""

import argparse
import csv
import gzip
import io
import math
import statistics as stats
from collections import defaultdict
from pathlib import Path


WINDOWS = [str(i) for i in range(1, 8)]
HEADER = ["device", "precision", "engine", "case", "batch", "mode", "trial", "warm_ms", *WINDOWS, "loss"]
REFERENCE = ("torch-", "compile-", "graph-", "tinygrad-")
BATCH = dict(block=1024, mlp=1024, ragged=127, cnn=16, decoder=4)
CASES = {(name, str(size), mode) for name, n in BATCH.items()
         for size, mode in [(1, "infer"), (n, "infer"), (n, "train")]}


def collect(directory, output):
    """Read device/precision/engine[.trial].csv, one entire 'all' run per file."""
    stream = io.StringIO()
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(HEADER)
    for path in sorted(directory.glob("*/*/*.csv")):
        device, precision, _ = path.relative_to(directory).parts
        engine, _, trial = path.stem.partition(".")
        data = defaultdict(dict)
        with path.open() as file:
            for name, batch, mode, key, value in csv.reader(file):
                record = data[name, batch, mode]
                if key in record or not math.isfinite(float(value)):
                    raise ValueError(f"{path} has a duplicate or nonfinite value")
                record[key] = value
        if data.keys() != CASES:
            raise ValueError(f"{path} is missing cases or has unexpected labels")
        for label, series in data.items():
            if min(float(series[k]) for k in WINDOWS) <= 0 or len(series) != 9:
                raise ValueError(f"{path} has invalid samples")
            writer.writerow([device, precision, engine, *label, trial or 1,
                             *(series[k] for k in ["warm_ms", *WINDOWS, "loss"])])
    stream.seek(0)
    _groups(stream)
    raw = stream.getvalue().encode()
    output.write_bytes(gzip.compress(raw, mtime=0) if output.suffix == ".gz" else raw)


def _groups(file):
    """Reject missing cases or trials before a fast reference can drop out."""
    groups = defaultdict(dict)
    layouts = defaultdict(dict)
    reader = csv.DictReader(file)
    if reader.fieldnames != HEADER:
        raise ValueError("unexpected step archive header")
    for row in reader:
        key = tuple(row[k] for k in HEADER[:6])
        device, precision, engine, *case = key
        trial = int(row["trial"])
        if trial < 1 or trial in groups[key]:
            raise ValueError(f"duplicate or invalid trial {trial} for {key}")
        if (not all(math.isfinite(float(row[k])) for k in HEADER[7:])
                or float(row["warm_ms"]) < 0 or min(float(row[k]) for k in WINDOWS) <= 0):
            raise ValueError(f"invalid samples for {key} trial {trial}")
        groups[key][trial] = row
        # An explicitly disqualified measurement remains visible in the
        # archive under invalid-<engine>. It never enters the reference set.
        cases = layouts[device, precision, engine.removeprefix("invalid-")]
        if cases.setdefault(tuple(case), engine) != engine:
            raise ValueError(f"conflicting eligibility for {key}")
    if not groups:
        raise ValueError("no measurements under device/precision/engine[.trial].csv")
    for label, cases in layouts.items():
        if cases.keys() != CASES:
            raise ValueError(f"incomplete or unexpected cases for {label}")
    schedules = {}
    for key, trials in groups.items():
        if max(trials) != len(trials) or trials.keys() != schedules.setdefault(key[:2], trials.keys()):
            raise ValueError(f"unmatched trials for {key}")
    return groups


def summarize(path):
    with (gzip.open if path.suffix == ".gz" else open)(path, "rt") as file:
        groups = _groups(file)
    for key, trials in groups.items():
        times = sorted(float(row[k]) for row in trials.values() for k in WINDOWS)
        med = stats.median(times)
        mad = stats.median(abs(t - med) for t in times)
        yield dict(zip(HEADER, key), windows=len(times), median_ms=med,
                   p95_ms=times[math.ceil(.95 * len(times)) - 1], mad_pct=100 * mad / med,
                   examples_s=int(key[4]) * 1000 / med,
                   loss=stats.median(float(row["loss"]) for row in trials.values()))


def scores(rows, detail):
    runs = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        key = row["device"], row["precision"], row["mode"]
        label = row["case"], row["batch"]
        runs[key][row["engine"]][label] = row
    print("device precision mode engine start_gmean start_min ref_gmean wins p95_pass worst_final_loss_diff")
    for key, engines in sorted(runs.items()):
        refs = {k: v for k, v in engines.items() if k.startswith(REFERENCE)}
        for engine in ("eager", "replay", "default"):
            if engine not in engines:
                continue
            start, gains, errors = [], [], []
            passed = 0
            baseline = engines.get("before-default" if engine == "default" else "before")
            if engine == "replay" and "before-replay" in engines:
                baseline = engines["before-replay"]
            for label, obs in engines[engine].items():
                t = obs["median_ms"]
                if baseline:
                    start.append(baseline[label]["median_ms"] / t)
                matched = [v[label] for v in refs.values() if label in v]
                if not matched:
                    if detail:
                        print(" ", *label, f"{t:.5f} ms", "no reference")
                    continue
                fast = min(matched, key=lambda r: r["median_ms"])
                gains.append(fast["median_ms"] / t)
                passed += obs["p95_ms"] <= 0.9 * fast["p95_ms"]
                errors.extend(abs(r["loss"] - obs["loss"]) for r in matched)
                if detail:
                    print(" ", *label, f"{t:.5f} ms", fast["engine"], f"{gains[-1]:.3f}x")
            base = f"{stats.geometric_mean(start):.3f} {min(start):.3f}" if start else "n/a n/a"
            ref = f"{stats.geometric_mean(gains):.3f}" if len(gains) == len(engines[engine]) else "n/a"
            wins = sum(ratio > 1 for ratio in gains)
            print(*key, engine, base, ref, f"{wins}/{len(gains)}", f"{passed}/{len(gains)}",
                  f"{max(errors):.3g}" if errors else "n/a")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, nargs="?", default=Path(__file__).parent / "results/steps.csv.gz")
    parser.add_argument("--collect", type=Path, help="first build the CSV from device/precision/engine[.trial].csv")
    parser.add_argument("--summary", type=Path, help="save per-case medians, p95, MAD and throughput")
    parser.add_argument("--detail", action="store_true")
    args = parser.parse_args()
    if args.collect:
        collect(args.collect, args.csv)
    summaries = list(summarize(args.csv))
    if args.summary:
        with args.summary.open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=summaries[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(summaries)
    scores(summaries, args.detail)
