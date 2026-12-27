"""Check both inference batches and all saved values for two training steps."""

import argparse
from pathlib import Path

import numpy as np
from reference import BATCH


def compare(actual, reference, exact):
    def values(file):
        # A caller can seek past the predictions to compare just the
        # loss and optimizer state. memmap offsets are absolute.
        offset = file.tell() if hasattr(file, "tell") else 0
        return np.memmap(file, dtype=np.float32, mode="r", offset=offset)

    left, right = values(actual), values(reference)
    if not left.size or left.shape != right.shape:
        raise ValueError(f"{actual.name} has an empty or mismatched snapshot")
    outside, worst = 0, 0.0
    chunk = 1 << 20
    for start in range(0, left.size, chunk):
        x, y = left[start:start + chunk], right[start:start + chunk]
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError(f"{actual.name} has a nonfinite snapshot")
        error = np.abs(x - y)
        bad = x.view('u4') != y.view('u4') if exact else error > 2e-5 + 2e-4 * np.abs(y)
        if not outside and bad.any():
            i = bad.argmax()
            print(f"{actual.name} first mismatch at {start + i}, got {x[i]:.9g}, expected {y[i]:.9g}")
        outside += np.count_nonzero(bad)
        worst = max(worst, error.max())
    return left.size, outside, worst


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("actual", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--exact", action="store_true", help="require bitwise agreement")
    parser.add_argument("--case", choices=list(BATCH))
    args = parser.parse_args()
    failed = False
    print("case,values,outside,max_abs")
    for name, batch in BATCH.items():
        if args.case and args.case != name:
            continue
        count, outside, worst = 0, 0, 0
        for suffix in ("infer-1", f"infer-{batch}", "1", "2"):
            file = f"{name}-{suffix}.bin"
            n, bad, error = compare(args.actual / file, args.reference / file, args.exact)
            count += n
            outside += bad
            worst = max(worst, error)
        print(f"{name},{count},{outside},{worst:.8g}")
        failed |= bool(outside)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
