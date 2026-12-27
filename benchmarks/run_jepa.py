"""Verify matching updates and alternate seven-window JEPA measurements."""

import argparse
import csv
import gzip
import io
import math
import shutil
import statistics
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

WINDOWS = [str(i) for i in range(1, 8)]
METRICS = ["warm_ms", *WINDOWS, "mean_square"]
SNAPSHOTS = ["encoder-1.bin", "predict-1.bin", "train-1.bin", "train-2.bin"]
FIELDS = ["batch", "tokens", "width", "mode", "rows", "engine"]


def runs(args, side, check=False):
    # The original 128-channel binaries predate the optional width argument.
    shape = ["--width", str(args.width)] if args.width != 128 else []
    if args.blocks != 2:
        shape.extend(["--blocks", str(args.blocks)])
    for name, binary in [("before", args.before), ("mojo", args.binary)]:
        if binary:
            # Compare eager and replay back to back for each query strategy.
            for variant in (["selected", "full"] if check else ["both"]):
                for mode in (("cpu",) if args.cpu else ("gpu", "replay")):
                    cmd = [binary, mode, str(args.reps), str(side), str(args.batch), variant, *shape]
                    yield f"{name}-{mode}", variant, cmd
    for engine in (("cpu",) if args.cpu else ("gpu", "graph", "compile-graph")):
        cmd = [sys.executable, "benchmarks/jepa_reference.py", engine, "--reps", str(args.reps),
               "--batch", str(args.batch), "--side", str(side), *shape]
        if args.bf16:
            cmd.append("--bf16")
        yield f"torch-{engine}", "selected", cmd
        yield f"torch-{engine}", "full", [*cmd, "--full"]


def verify(args, side, checks):
    """Keep only one grid's snapshots. All runs start at the same RNG offset."""
    from verify import compare

    with tempfile.TemporaryDirectory(dir=args.scratch) as root:
        paths = {}

        def validate(key, reference, exact=False, loss_only=False):
            count, bad, worst = 0, 0, 0
            engine, variant = key
            if loss_only:
                engine += "-loss"
            prefix = [args.batch, side**2, args.width, args.blocks, engine, variant, *reference, int(exact)]
            for file in SNAPSHOTS[2:] if loss_only else SNAPSHOTS:
                actual = file.replace("train-", "train-loss-") if loss_only else file
                with (paths[reference] / file).open("rb") as expected:
                    if loss_only:
                        # Skip the target and prediction, each [B, N/2, width] FP32.
                        expected.seek(2 * args.batch * (side**2 // 2) * args.width * 4)
                    n, errors, delta = compare(paths[key] / actual, expected, exact)
                count += n
                bad += errors
                worst = max(worst, delta)
                if args.bf16:
                    checks.writerow([*prefix, n, errors, delta, "bf16", actual])
            if not args.bf16:
                checks.writerow([*prefix, count, bad, worst])
            if bad:
                # The same projection arithmetic can cross rounding boundaries
                # after FP32 reductions in different orders. Keep the FP32
                # discrepancies visible. Replay must always agree bitwise.
                if args.bf16 and not exact:
                    print(f"{key} vs {reference}: {bad}/{count} outside FP32 tolerance, max {worst}", flush=True)
                    return
                raise ValueError(f"{key} vs {reference} at {side**2} tokens failed for {bad} values")

        reference = ("torch-cpu" if args.cpu else "torch-gpu", "selected")
        candidate = "mojo-cpu" if args.cpu else "mojo-replay"
        # Start with the eager reference. Retain at most four directories
        # even with both builds and six PyTorch variants. Each wide model
        # writes hundreds of MiB of weights, gradients and optimizer state.
        jobs = sorted(runs(args, side, check=True), key=lambda job: not job[0].startswith("torch-"))
        for engine, variant, cmd in jobs:
            key = engine, variant
            path = paths[key] = Path(root) / f"{engine}-{variant}"
            path.mkdir()
            extra = ["--verify", path] if engine.startswith("torch") else [path]
            subprocess.run([*cmd, *extra], check=True)
            if key == reference:
                continue
            validate(key, reference)
            if engine == "torch-compile-graph":
                validate(key, reference, loss_only=True)
            if engine.endswith("-replay"):
                eager = engine.replace("-replay", "-gpu"), variant
                validate(key, eager, exact=True)
                shutil.rmtree(paths.pop(eager))
            elif engine in ("before-gpu", "mojo-gpu"):
                continue  # Still needed for the bitwise replay comparison.
            if engine != candidate:
                shutil.rmtree(paths.pop(key))
        validate((candidate, "selected"), (candidate, "full"))


def cases_for(strategies):
    return {("encoder", "unmasked")} | {
        (mode, strategy) for mode in ("predict", "train") for strategy in strategies
    }


def samples(data, batch, side, variant, *, bf16=False, blocks=2):
    rows = defaultdict(dict)
    for mode, b, tokens, how, key, value in csv.reader(data.splitlines()):
        if int(b) != batch or int(tokens) != side**2 or not math.isfinite(float(value)):
            raise ValueError("unexpected batch, token count or nonfinite value")
        if how.startswith("bf16-") != bf16:
            raise ValueError("projection precision does not match the requested run")
        how = how.removeprefix("bf16-")
        if blocks != 2:
            prefix = f"{blocks}x-"
            if not how.startswith(prefix):
                raise ValueError("unexpected number of target blocks")
            how = how.removeprefix(prefix)
        if how not in ("selected", "full") or (variant != "both" and how != variant):
            raise ValueError("unexpected query strategy")
        series = rows[mode, "unmasked" if mode == "encoder" else how]
        if key in series or key not in METRICS or (key in WINDOWS and float(value) <= 0):
            raise ValueError(f"invalid sample {mode} {key} {value}")
        series[key] = value
    methods = ["full", "selected"] if variant == "both" else [variant]
    if cases_for(methods) != rows.keys() or any(len(row) != len(METRICS) for row in rows.values()):
        raise ValueError("incomplete JEPA measurements")
    for (mode, method), series in rows.items():
        # Both variants run the same unmasked encoder.
        if mode == "encoder" and variant == "full":
            continue
        yield mode, method, [series[k] for k in METRICS]


def sweep(args):
    shapes = [(argparse.Namespace(**vars(args), width=w), side) for w in args.widths for side in args.sides]
    precision = ["precision"] if args.bf16 else []
    if args.bf16:
        # Snapshot files store FP32 accumulators in both modes. Check
        # the executable's own precision tag even in a verify-only run.
        for binary in (args.binary, args.before):
            if binary:
                probe = subprocess.check_output([binary, "gpu", "1", "2", "1", "selected"], text=True)
                list(samples(probe, 1, 2, "selected", bf16=True))
    with args.out.with_suffix("").with_suffix(".checks.csv").open("x", newline="") as file:
        checks = csv.writer(file, lineterminator="\n")
        checks.writerow(["batch", "tokens", "width", "blocks", "engine", "variant", "reference", "query_rows",
                         "bitwise", "values", "outside", "max_abs", *(["precision", "file"] if args.bf16 else [])])
        for config, side in shapes:
            print("Checking", config.width, "channels,", side**2, "tokens", flush=True)
            verify(config, side, checks)
            file.flush()
    if not args.trials:
        return
    buf = io.StringIO()
    out = csv.writer(buf, lineterminator="\n")
    out.writerow([*FIELDS, "blocks", "trial", "reps", *METRICS, *precision])
    for trial in range(1, args.trials + 1):
        for config, side in shapes if trial % 2 else reversed(shapes):
            jobs = list(runs(config, side))
            if trial % 2 == 0:
                jobs.reverse()
            elif trial > 1:
                mid = len(jobs) // 2
                jobs = jobs[mid:] + jobs[:mid]
            for engine, variant, cmd in jobs:
                print("Timing", trial, config.width, side**2, engine, variant, flush=True)
                data = subprocess.check_output(cmd, text=True)
                for mode, how, values in samples(data, args.batch, side, variant, bf16=args.bf16, blocks=args.blocks):
                    row = [args.batch, side**2, config.width, mode, how, engine, args.blocks, trial, args.reps, *values]
                    out.writerow(row + (["bf16"] if args.bf16 else []))
    with args.out.open("xb") as file:
        file.write(gzip.compress(buf.getvalue().encode(), mtime=0))
    report(args.out)


def summaries(path, *, matched=False, rotated=False):
    """Pool synchronized window averages. Never average precomputed ratios."""
    times, warm, trials = defaultdict(list), defaultdict(list), defaultdict(dict)
    precision = blocks = None
    with gzip.open(path, "rt") as file:
        for row in csv.DictReader(file):
            current = row.get("precision", "fp32")
            if current not in ("fp32", "bf16") or (precision and current != precision):
                raise ValueError("cannot pool results with different projection precision")
            precision = current
            groups = int(row.get("blocks", 2))
            if rotated:
                tokens = int(row["tokens"])
                if current != "fp32" or tokens <= 0 or math.isqrt(tokens)**2 != tokens or tokens % 4:
                    raise ValueError("expected FP32 timings on an even square grid")
            if groups < 1 or int(row["tokens"]) % (2 * groups) or (blocks and groups != blocks):
                raise ValueError("invalid or inconsistent number of target blocks")
            blocks = groups
            row.setdefault("width", "128")
            if int(row["width"]) <= 0 or int(row["width"]) % 64:
                raise ValueError("invalid encoder width")
            key = tuple(int(row[k]) if k in ("batch", "tokens", "width") else row[k] for k in FIELDS)
            trial, reps = int(row["trial"]), int(row["reps"])
            values = [float(row[k]) for k in WINDOWS]
            if (trial in trials[key] or min(trial, reps) < 1
                    or not all(math.isfinite(x) and x > 0 for x in values)):
                raise ValueError(f"duplicate trial or invalid timing for {key} trial {trial}")
            warm_ms = float(row["warm_ms"])
            if not all(math.isfinite(x) and x >= 0 for x in (warm_ms, float(row["mean_square"]))):
                raise ValueError(f"invalid warmup or output for {key} trial {trial}")
            trials[key][trial] = reps
            times[key].extend(1000 * x for x in values)
            warm[key].append(warm_ms)
    if not times:
        raise ValueError("empty JEPA archive")
    if blocks != 2:
        print(f"{blocks} target blocks per sample", file=sys.stderr)
    if precision == "bf16" and matched:
        print("BF16 timing only. See the accompanying checks for FP32 tolerance crossings.", file=sys.stderr)
    if matched or rotated:
        # A dropped row must not remove a slow case or a fast reference.
        programs = defaultdict(set)
        schedules = {}
        for (batch, tokens, width, mode, strategy, engine), runs in trials.items():
            group = (batch,) if rotated else (batch, width, engine.endswith("-cpu"))
            programs[group, width, tokens].add((engine, mode, strategy))
            if runs != schedules.setdefault(group, runs) or max(runs) != len(runs):
                raise ValueError(f"unmatched trials or repetitions for batch {batch}")
            if rotated and (
                batch != 4 or len(runs) != 3 or len(set(runs.values())) != 1
                or not engine.endswith("-replay") or engine == "-replay"
            ):
                raise ValueError("expected three batch-four replay trials per build")
        layouts = {}
        strategies = ["selected"] if rotated else ["selected", "full"]
        for (group, width, tokens), actual in programs.items():
            engines = {e for e, _, _ in actual}
            if engines != layouts.setdefault(group, engines) or (
                not rotated and not any(e.startswith("mojo-") for e in engines)
            ):
                raise ValueError(f"unmatched engines at width {width}, {tokens} tokens")
            expected = {(e, *case) for e in engines for case in cases_for(strategies)}
            if actual != expected:
                raise ValueError(f"incomplete or unexpected measurements at {tokens} tokens")
    for key, values in sorted(times.items()):
        med = statistics.median(values)
        p95 = sorted(values)[math.ceil(.95 * len(values)) - 1]
        mad = statistics.median(abs(x - med) for x in values)
        yield key, med, p95, 100 * mad / med, statistics.median(warm[key]), len(values)


def report(path):
    """Recompute steady-state statistics from archived windows without a GPU."""
    print(*FIELDS, "median_us", "p95_us", "examples_per_s", "mad_pct", "warm_ms", "windows", sep=",")
    for key, med, p95, mad, warm, count in summaries(path):
        print(*key, round(med, 3), round(p95, 3), round(key[0] * 1e6 / med),
              round(mad, 3), round(warm, 3), count, sep=",")


def compare_builds(path, baseline):
    """Compare rotated Mojo replays, using each shape and operation once."""
    cases = defaultdict(dict)
    for (_, n, w, mode, _, engine), med, p95, *_ in summaries(path, rotated=True):
        cases[w, n, mode][engine.removesuffix("-replay")] = med, p95
    ratios = defaultdict(list)
    for (width, tokens, mode), runs in cases.items():
        if baseline not in runs or len(runs) < 2:
            raise ValueError(f"need {baseline} and another build at width {width}, {tokens} tokens")
        for build, (med, p95) in runs.items():
            if build != baseline:
                ratio = runs[baseline][0] / med, runs[baseline][1] / p95
                ratios[build, str(width), mode].append(ratio)
                ratios[build, "all", mode].append(ratio)
                if mode != "train":
                    ratios[build, "all", "infer"].append(ratio)
    print("baseline build width mode median_gmean p95_gmean wins min_ratio")
    for key, values in sorted(ratios.items()):
        median, p95 = zip(*values)
        print(baseline, *key, f"{statistics.geometric_mean(median):.4f}", f"{statistics.geometric_mean(p95):.4f}",
              f"{sum(x > 1 for x in median)}/{len(median)}", f"{min(median):.4f}")


def score(path):
    """Compare the default query strategy with the fastest reference for each case."""
    cases = defaultdict(dict)
    for (batch, tokens, width, mode, strategy, engine), med, p95, _, _, count in summaries(path, matched=True):
        cases[batch, tokens, width, mode][engine, strategy] = med, p95, count
    groups = defaultdict(list)
    for (batch, tokens, width, mode), runs in sorted(cases.items()):
        strategy = "unmasked" if mode == "encoder" else "selected"
        for (engine, rows), (med, p95, count) in sorted(runs.items()):
            if not engine.startswith("mojo-") or rows != strategy:
                continue
            refs = [(t, tail, key) for key, (t, tail, _) in runs.items()
                    if key[0].startswith("torch-") and (key[0] == "torch-cpu") == (engine == "mojo-cpu")]
            if not refs or any(n != count for _, _, n in runs.values()):
                raise ValueError(f"missing reference or unequal sample counts at {batch}, {tokens}, {mode}")
            best, tail, reference = min(refs)
            base = runs.get((engine.replace("mojo-", "before-"), rows))
            gains = groups[batch, width, engine, "train" if mode == "train" else "infer"]
            gains.append((base[0] / med if base else None, best / med, p95 <= .9 * tail))
            print(batch, tokens, width, mode, engine, f"{med:.2f} us", *reference, f"{best:.2f} us", f"{best / med:.3f}x")
    if not groups:
        raise ValueError("no measurements of the default query strategy")

    def summary(key, ratios):
        before, ref, tail = zip(*ratios)
        base = f"{statistics.geometric_mean(before):.3f}" if all(before) else "n/a"
        print(*key, base, f"{statistics.geometric_mean(ref):.3f}",
              f"{sum(x > 1 for x in ref)}/{len(ref)}", f"{sum(tail)}/{len(tail)}")

    print("batch width engine mode before_gmean reference_gmean wins p95_pass")
    combined = defaultdict(list)
    for key, ratios in sorted(groups.items()):
        summary(key, ratios)
        batch, width, engine, mode = key
        combined[batch, "all", engine, mode].append(ratios)
    for key, widths in sorted(combined.items()):
        if len(widths) > 1:
            # Each measured shape counts once, including extra lengths at one width.
            summary(key, [case for cases_at_width in widths for case in cases_at_width])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help=".csv.gz archive path for timings and adjacent verification CSV")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--report", action="store_true", help="summarize an existing archive without running models")
    action.add_argument("--score", action="store_true", help="compare medians with the fastest reference per case")
    action.add_argument("--compare", metavar="BUILD", help="score a compare_jepa.py archive against this binary name")
    parser.add_argument("--binary", type=Path, help="defaults to build/jepa-steps or build/jepa-steps-bf16")
    parser.add_argument("--cpu", action="store_true", help="compare host implementations without graph replay")
    parser.add_argument("--bf16", action="store_true", help="measure mixed CUDA projections and report FP32 drift")
    parser.add_argument("--before", type=Path, help="optional pre-optimization jepa-steps executable")
    parser.add_argument("--scratch", type=Path, help="temporary directory for binary snapshots")
    parser.add_argument("--sides", type=int, nargs="+", default=[8, 14, 24, 32])
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--width", dest="widths", type=int, action="append",
                        help="encoder channels (default 128), repeat to sweep multiple widths")
    parser.add_argument("--blocks", type=int, default=2, help="split the hidden half into equal target blocks")
    parser.add_argument("--reps", type=int, default=32)
    parser.add_argument("--trials", type=int, default=3, help="zero only checks snapshots")
    options = parser.parse_args()
    if options.compare is not None:
        compare_builds(options.out, options.compare)
        sys.exit()
    if options.report or options.score:
        (score if options.score else report)(options.out)
        sys.exit()
    if options.bf16 and options.cpu:
        parser.error("--bf16 requires a CUDA device")
    if not options.binary:
        options.binary = Path("build/jepa-steps-bf16" if options.bf16 else "build/jepa-steps")
    options.widths = options.widths or [128]
    if len(set(options.widths)) != len(options.widths) or any(w < 1 or w % 64 for w in options.widths):
        parser.error("use distinct positive multiples of 64 for --width")
    if options.blocks < 1 or any(n**2 // 2 % options.blocks for n in options.sides):
        parser.error("--blocks must divide half the patch count for every side")
    if (options.trials < 0 or min(options.batch, options.reps, *options.sides) < 1
            or any(n % 2 for n in options.sides) or len(set(options.sides)) != len(options.sides)):
        parser.error("use positive sizes, distinct even sides and nonnegative trials")
    if not options.out.name.endswith(".csv.gz") or options.out.exists():
        parser.error("choose a new .csv.gz file")
    options.out.parent.mkdir(parents=True, exist_ok=True)
    sweep(options)
