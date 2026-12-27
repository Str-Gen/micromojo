"""Separate local errors from BF16 rounding differences propagated through the encoder."""

import argparse
import csv
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import jepa_reference as ref
from reference import sampler


def product(x, weight):
    a = x.flatten(0, 1).bfloat16()
    result = torch.mm(a, weight.bfloat16(), out_dtype=torch.float32)
    return result.view(*x.shape[:-1], weight.shape[-1])


def audit(side, width, path, writer):
    uniform = sampler(42)
    rows = (4, side * side)
    inputs = torch.tensor(uniform((*rows, 48), 1), device="cuda")
    table = ref.positions(side, width)

    def weight(i, j):
        return torch.tensor(uniform((i, j), 1 / np.sqrt(i)), device="cuda")

    patch = weight(48, width)
    q, k, v, out = [weight(width, width) for _ in range(4)]
    up = weight(width, 2 * width)
    down = weight(2 * width, width)

    def attention(q, k, v):
        heads = [x.view(*rows, width // 64, 64).transpose(1, 2) for x in (q, k, v)]
        return F.scaled_dot_product_attention(*heads).transpose(1, 2).reshape(*rows, width)

    def stage(name, op, *args):
        # The first graph propagates its own errors. The second runs
        # each operation once with the exact input saved by Mojo.
        full = op(*(pair[0] for pair in args))
        local = op(*(pair[1] for pair in args))
        data = np.fromfile(source, np.float32, count=full.numel())
        actual = torch.tensor(data, device="cuda").view_as(full)

        def difference(other):
            error = (actual - other).abs()
            if not torch.isfinite(error).all():
                raise ValueError(f"nonfinite difference at {name}")
            bad = torch.count_nonzero(error > 2e-5 + 2e-4 * other.abs()).item()
            return bad, error.max().item()

        accumulated = difference(full)
        isolated = difference(local)
        rounded = torch.count_nonzero(actual.bfloat16() != full.bfloat16()).item()
        writer.writerow([side**2, width, name, full.numel(), *accumulated, *isolated, rounded])
        if isolated[0] or (name == "input" and not torch.equal(actual, inputs)):
            raise ValueError(f"input-matched operation disagrees at {name}: {isolated}")
        return full, actual

    with path.open("rb") as source:
        x = stage("input", lambda: inputs)
        pos = stage("position", lambda: table)
        z = stage("embed", lambda x, p: product(x, patch) + p, x, pos)
        h = stage("norm1", ref.norm, z)
        queries = stage("query", lambda x: product(x, q), h)
        keys = stage("key", lambda x: product(x, k), h)
        values = stage("value", lambda x: product(x, v), h)
        context = stage("attention", attention, queries, keys, values)
        skip = stage("residual1", lambda x, y: product(x, out) + y, context, z)
        u = stage("norm2", ref.norm, skip)
        hidden = stage("up", lambda x: product(x, up), u)
        activation = stage("gelu", lambda x: F.gelu(x, approximate="tanh"), hidden)
        result = stage("residual2", lambda x, y: product(x, down) + y, activation, skip)
        stage("output", ref.norm, result)
        if source.read(1):
            raise ValueError("unexpected extra data")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--binary", type=Path, default=Path("build/jepa-audit"))
    parser.add_argument("--scratch", type=Path)
    parser.add_argument("--all", action="store_true", help="check all nine patch-count and width combinations")
    options = parser.parse_args()
    ref.device = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    with tempfile.TemporaryDirectory(dir=options.scratch) as root, options.out.open("x") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["tokens", "width", "op", "values", "propagated_outside", "propagated_max",
                         "isolated_outside", "isolated_max", "different_if_rounded"])
        shapes = [(8, 128), (14, 384), (24, 768)]
        if options.all:
            shapes = [(s, w) for s, _ in shapes for _, w in shapes]
        for side, width in shapes:
            path = Path(root) / "stages.bin"
            subprocess.run([options.binary, str(side), str(width), path], check=True)
            audit(side, width, path, writer)
