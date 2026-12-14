"""Validate all detections and report first-call and warmed latency in ms."""
import csv
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

root = Path(sys.argv[1])
repeats = int(sys.argv[2])
errors = [0.0, 0.0]
rows = []


def read_log(path):
    times = defaultdict(dict)
    boxes = defaultdict(list)
    for line in path.read_text().splitlines():
        kind, mode, idx, *values = line.split()
        if kind == "time":
            times[mode][int(idx)] = float(values[0])
        elif kind == "box":
            boxes[mode, int(idx)].append(list(map(float, values)))
    return times, boxes


def validate(actual, reference, context):
    if len(actual) != len(reference):
        raise ValueError((context, actual))
    for a, b in zip(actual, reference):
        delta = [abs(x-y) for x, y in zip(a, b)]
        if a[5] != b[5] or max(delta[:4]) > 0.01 or delta[4] > 1e-4:
            raise ValueError((context, a, b))
        errors[0] = max(errors[0], *delta[:4])
        errors[1] = max(errors[1], delta[4])


def summarize(image, device, suffix, modes, n, reference):
    path = root / f"{image}-{device}-{suffix}.log"
    times, boxes = read_log(path)
    for mode in modes:
        samples = [times[mode][i] for i in range(n + 5)]
        warm = samples[5:]
        rows.append([image, device, suffix, mode, samples[0], median(warm),
                     min(warm), max(warm), n])
        if mode not in ("features", "heads"):
            for i in range(n + 5):
                validate(boxes[mode, i], reference, (path, mode, i))


for image, expected in [("car.jpg", 1), ("Chicken.jpg", 3)]:
    _, boxes = read_log(root / f"{image}-gpu-tinygrad.log")
    reference = boxes["original", 0]
    if len(reference) != expected:
        raise ValueError((image, reference))
    for device in ["gpu", "cpu"]:
        summarize(image, device, "tinygrad", ["original", "jit"], repeats, reference)
        for cache in ["0", "67108864"]:
            summarize(image, device, cache, ["full", "features", "heads"], repeats, reference)
    if "--repeat" in sys.argv:
        for run in range(1, 4):
            for mode in ("jit", "full"):
                summarize(image, "gpu", f"{run}-{mode}", [mode], 100, reference)

with (root / "summary.csv").open("w", newline="") as f:
    writer = csv.writer(f, lineterminator="\n")
    writer.writerow("image device log_suffix mode first_ms median_ms min_ms max_ms n".split())
    writer.writerows(rows)
print((root / "summary.csv").read_text())
print("Max coordinate and confidence errors:", *errors)
