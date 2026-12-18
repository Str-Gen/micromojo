"""Time the same FP32 products as matrices.mojo and check every result."""

import argparse
import os
import sys
import time

import numpy as np


def measure(n, layout):
    index = np.arange(n * n, dtype=np.int32).reshape(n, n)
    x = (index * 3 % 31 - 15).astype("f") / 32
    y = (index * 7 % 37 - 18).astype("f") / 32
    lhs = x.T if layout[0] == "T" else x
    rhs = y.T if layout[1] == "T" else y
    expected = lhs[:31] @ rhs[:, :37]
    if args.engine == "torch":
        a, b = [torch.as_tensor(t, device=device) for t in (x, y)]
        a = a.T if layout[0] == "T" else a
        b = b.T if layout[1] == "T" else b
        c = torch.empty((n, n), device=device)

        def step(a, b):
            return torch.mm(a, b, out=c)
    else:
        a, b = [Tensor(t).realize() for t in (x, y)]

        @TinyJit
        def step(a, b):
            left = a.T if layout[0] == "T" else a
            right = b.T if layout[1] == "T" else b
            return (left @ right).realize()

    for i in range(-2 if args.engine == "tinygrad" else 0, 8):
        sync()
        start = time.perf_counter_ns()
        result = step(a, b)
        sync()
        ns = time.perf_counter_ns() - start
        if i > 0:
            print(n, layout, args.engine, i, ns / 1e3, 2 * n**3 / ns / 1e3, sep=",", flush=True)
        elif i == 0:
            actual = result.cpu().numpy() if args.engine == "torch" else result.numpy()
            ids = np.arange(n)
            np.testing.assert_array_equal(actual, expected[ids[:, None] % 31, ids % 37])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", choices=["torch", "tinygrad"])
    parser.add_argument("target", choices=["cpu", "gpu"])
    args = parser.parse_args()
    if args.engine == "torch":
        import torch
        torch.backends.cuda.matmul.allow_tf32 = False
        device = "cpu" if args.target == "cpu" else "mps" if sys.platform == "darwin" else "cuda"
        sync = (lambda: None) if device == "cpu" else getattr(torch, device).synchronize
        print(device, torch.__version__, torch.get_num_threads(), file=sys.stderr)
    else:
        os.environ.setdefault("DEV", "CPU" if args.target == "cpu" else "METAL" if sys.platform == "darwin" else "NV")
        from tinygrad import Device, Tensor, TinyJit
        assert (Device.DEFAULT == "CPU") == (args.target == "cpu")
        sync = Device[Device.DEFAULT].synchronize
    for size in (1024, 2048, 4096):
        for order in ("NN", "NT", "TN"):
            measure(size, order)
