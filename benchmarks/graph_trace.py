"""Report stable, single-stream CUDA graph replays from cupti.c kernel traces."""

import argparse
import csv
import gzip
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path


FIELDS = "graph node stream call start end blocks threads registers shared local name".split()
CONFIG = "node blocks threads registers shared local name".split()


def read(path):
    groups = defaultdict(lambda: defaultdict(list))
    with (gzip.open(path, "rt") if path.suffix == ".gz" else path.open()) as file:
        reader = csv.DictReader(file, delimiter="\t")
        if reader.fieldnames != FIELDS:
            raise ValueError(f"{path} has an unexpected header")
        for record in reader:
            if not record["name"] or None in record or None in record.values():
                raise ValueError(f"incomplete record at {path} line {reader.line_num}")
            row = {k: (v if k == "name" else int(v)) for k, v in record.items()}
            if row["graph"]:
                if not 0 < row["start"] < row["end"]:
                    raise ValueError(f"invalid kernel interval at {path} line {reader.line_num}")
                groups[row["graph"]][row["call"]].append(row)
    if not groups:
        raise ValueError(f"no CUDA graph records in {path}")
    return groups


def validated(groups, repeats):
    for graph, calls in groups.items():
        if len(calls) != repeats:
            raise ValueError(f"graph {graph} has {len(calls)} launches, expected {repeats}")
        launches = list(calls.values())
        if len({r["stream"] for rows in launches for r in rows}) != 1:
            raise ValueError(f"graph {graph} used multiple streams")
        configurations = set()
        for rows in launches:
            rows.sort(key=lambda r: r["start"])
            configurations.add(tuple(tuple(r[k] for k in CONFIG) for r in rows))
        if len(configurations) != 1:
            raise ValueError(f"graph {graph} changed kernel order or launch configuration")
        yield min(rows[0]["start"] for rows in launches), graph, launches


def duration(row):
    return row["end"] - row["start"]


def report(paths, repeats, nodes):
    out = csv.writer(sys.stdout, lineterminator="\n")
    prefix = ["trace", "graph", "replays"]
    if nodes:
        out.writerow([*prefix, "index", *CONFIG, "median_ns", "p95_ns"])
    else:
        out.writerow([*prefix, "kernels_per_replay", "median_span_ns", "median_kernel_sum_ns",
                      "median_gemm_ns", "median_tiled_attention_ns", "max_local_bytes_per_thread"])
    for path in paths:
        for _, graph, launches in sorted(validated(read(path), repeats)):
            key = path.name, graph, repeats
            if nodes:
                for i, events in enumerate(zip(*launches)):
                    times = sorted(map(duration, events))
                    out.writerow([*key, i, *(events[0][field] for field in CONFIG),
                                  statistics.median(times), times[math.ceil(0.95 * repeats) - 1]])
                continue

            def total(prefix=""):
                return statistics.median(
                    sum(duration(r) for r in rows if r["name"].startswith(prefix)) for rows in launches
                )

            span = statistics.median(rows[-1]["end"] - rows[0]["start"] for rows in launches)
            out.writerow([*key, len(launches[0]), span, total(), total(("micromojo__gemm_", "micromojo__mma_")),
                          total("micromojo__tiled_attention_"), max(r["local"] for r in launches[0])])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", type=Path, nargs="+")
    parser.add_argument("--replays", type=int, required=True, help="graph launches per graph, including warmup")
    parser.add_argument("--nodes", action="store_true", help="report individual kernels in execution order")
    args = parser.parse_args()
    if args.replays < 1:
        parser.error("--replays must be positive")
    report(args.traces, args.replays, args.nodes)
