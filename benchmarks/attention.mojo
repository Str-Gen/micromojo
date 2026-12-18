"""Exact attention and its VJP, one 64-wide head. No global mask or host work."""

from std.math import isfinite
from std.sys import argv
from std.time import perf_counter_ns
from micromojo import Device, RNG, Tensor
from micromojo.nn import scaled_dot_product_attention, softmax

comptime F = Tensor[.float32]


def run(d: Device, length: Int, method: String, train: Bool, once: Bool, *, report: Bool = True) raises:
    var rng = RNG(83)
    var shape: List[Int] = [1, length, 64]
    var q = rng.uniform(shape.copy(), -1, 1, d, requires_grad=train)
    var k = rng.uniform(shape.copy(), -1, 1, d, requires_grad=train)
    var v = rng.uniform(shape.copy(), -1, 1, d, requires_grad=train)
    var g = rng.uniform(shape.copy(), -1, 1, d, requires_grad=False) if train else q.copy()
    var causal = method == "causal" or method == "window"
    var window = 64 if method == "window" else 0
    var mode = "vjp" if train else "infer"
    for i in range(1 if once else 8):
        d.synchronize()
        var start = perf_counter_ns()
        if train:
            q.zero_grad()
            k.zero_grad()
            v.zero_grad()
        var y: F
        if method == "dense":
            y = softmax(q.matmul(k, transpose_b=True) * 0.125) @ v
        else:
            y = scaled_dot_product_attention(q, k, v, causal=causal, window=window)
        if train:
            y.backward(g)
        d.synchronize()
        var ms = Float64(perf_counter_ns() - start) / 1e6
        if report and (i or once):
            print(method, length, mode, i, ms, sep=",")
        if not i and not once:
            var value = y.square().mean().item()
            if not isfinite(value):
                raise Error("nonfinite attention output")
        _ = y^


def main() raises:
    var args = argv()
    var methods = ["dense", "online", "causal", "window"]
    if len(args) < 2 or (args[1] != "cpu" and args[1] != "gpu"):
        raise Error("usage: attention cpu|gpu [dense|online|causal|window] [length] [once]")
    var selected = String(args[2]) if len(args) > 2 else ""
    if selected and selected not in methods:
        raise Error("unsupported attention method")
    var once = len(args) > 4 and args[4] == "once"
    var d = Device(gpu=args[1] == "gpu", cache_bytes=0 if once else 128 << 20)
    var lengths: List[Int] = [128, 512, 1024, 2048]
    if len(args) > 3:
        lengths = [Int(args[3])]
    for length in lengths:
        for method in methods:
            if selected and method != selected:
                continue
            if not once:
                run(d, length, method, False, once)
            run(d, length, method, True, once)
