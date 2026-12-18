"""Reconstruct BF16 residual updates and selected MLP logits with FP64 dot products.

Derive the upstream seed separately from each program's own FP32 output.
A small forward difference can cross a BF16 rounding boundary.
"""

import argparse
from pathlib import Path

import numpy as np
from reference import inputs


def rounded(x):
    bits = x.view(np.uint32)
    even = (bits >> 16) & 1
    return ((bits + 0x7fff + even) & 0xffff0000).view(np.float32).astype(np.float64)


def check(directory):
    x, _, (w,) = inputs("block", 1024)
    previous_m = previous_v = 0.0
    states = []
    for step in (1, 2):
        data = np.fromfile(directory / f"block-{step}.bin", np.float32)
        y = data[:x.size].reshape(x.shape)
        loss = data[x.size]
        grad, first, second, weight = data[x.size + 1:].reshape(4, *w.shape)
        expected = np.maximum(rounded(x) @ rounded(w) + x, 0)
        seed = rounded((y - x) * np.float32(2 / x.size) * (y > 0))
        exact = rounded(x).T @ seed
        g = grad.astype(np.float64)
        m = .9 * previous_m + .1 * g
        v = .999 * previous_v + .001 * g * g
        direction = (m / (1 - .9**step)) / (np.sqrt(v / (1 - .999**step)) + 1e-8)
        update = w.astype(np.float64) * (1 - 1e-4 * .01) - 1e-4 * direction
        print(directory, "update", step, "maximum absolute error vs FP64")
        for name, actual, reference, tolerance in (
            ("output", y, expected, 2e-5), ("loss", loss, np.mean((y.astype(np.float64) - x)**2), 2e-6),
            ("gradient", grad, exact, 1e-9), ("first moment", first, m, 1e-10),
            ("second moment", second, v, 1e-16), ("weight", weight, update, 1e-7),
        ):
            error = np.max(np.abs(actual - reference))
            print(f"  {name} {error:.5g}")
            if not error <= tolerance:
                raise ValueError(f"{name} error exceeds {tolerance}")
        states.append((seed, rounded(weight)))
        w, previous_m, previous_v = weight, first.astype(np.float64), second.astype(np.float64)
    return states


def check_mlp(actual, reference):
    """Reconstruct any second-step prediction outside the FP32 error band."""
    x, _, shapes = inputs("mlp", 1024)
    paths = (actual, reference)
    a, b = [np.fromfile(p / "mlp-2.bin", np.float32)[:x.size] for p in paths]
    flagged = np.flatnonzero(np.abs(a - b) > 2e-5 + 2e-4 * np.abs(b))
    print("MLP second-step logits outside FP32 tolerance", len(flagged))
    if not flagged.size:
        return
    rows, columns = np.divmod(flagged, x.shape[1])
    for path, logits in zip(paths, (a, b)):
        # Follow this run's own updated weights into the second forward.
        data = np.fromfile(path / "mlp-1.bin", np.float32)
        offset = x.size + 1
        weights = []
        for param in shapes:
            offset += 4 * param.size
            weights.append(data[offset - param.size:offset].reshape(param.shape))
        w, bias, u, shift = weights
        z = rounded(x[rows]) @ rounded(w) + bias
        h = 0.5 * z * (1 + np.tanh((z + .044715 * z**3) * np.sqrt(2 / np.pi)))
        y = rounded(h.astype(np.float32)) @ rounded(u) + shift
        error = np.max(np.abs(y[np.arange(len(rows)), columns] - logits[flagged]))
        print(path, "max absolute error on those logits", error)
        if not error <= 2e-5:
            raise ValueError("MLP reconstruction failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("actual", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--mlp", action="store_true", help="also check second-step MLP prediction differences")
    args = parser.parse_args()
    for i, (a, b) in enumerate(zip(check(args.actual), check(args.reference)), 1):
        print("update", i, "different rounded seeds", np.count_nonzero(a[0] != b[0]))
        print("update", i, "different rounded weights for the next update", np.count_nonzero(a[1] != b[1]))
    if args.mlp:
        check_mlp(args.actual, args.reference)
