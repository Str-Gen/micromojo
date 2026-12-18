"""Compare the same activation chain and reduced losses in eager and fused form."""

from std.math import ceil, sqrt
from std.sys import argv
from std.testing import assert_equal, assert_true
from std.time import perf_counter_ns
from layout import Coord
from micromojo import AdamW, Device, Dual, Optimizer, RNG, SGD, Tensor, clip_grad_norm, fused
from micromojo.nn import bce_with_logits, cross_entropy, dropout, l1_loss, log_softmax, poisson_nll

comptime F = Tensor[.float32]
comptime DEPTH = 6


def chain[dt: DType, w: Int](x: Dual[dt, w]) -> Dual[dt, w]:
    var y = x
    comptime for _ in range(DEPTH):
        y = (y * 0.75 + 0.125).tanh()
    return y


def eager(x: F) raises -> F:
    var y = x.copy()
    for _ in range(DEPTH):
        y = y.affine(0.75, 0.125).tanh()
    return y^


def loss(x: F, y: F, kind: Int, combine: Bool) raises -> F:
    if kind == 0:
        if combine:
            return l1_loss(x, y)
        var error = x - y
        return (error.relu() + (-error).relu()).mean()
    if kind == 1:
        if combine:
            return bce_with_logits(x, y)
        return ((1 - y) * x.softplus() + y * (-x).softplus()).mean()
    return poisson_nll(x, y) if combine else (x.exp() - y * x).mean()


def time_loss[Fn: def(Bool) raises -> F](x: F, name: String, size: Int, count: Int, f: Fn) raises:
    """Compare prediction gradients at the scale of a single training example."""
    var d = x.device()
    var n = x.numel()
    var value = Float32(0)
    var reference = List[Float32]()
    var reps = 4 if n < 10000 else 1
    for window in range(8):
        for alt in range(2):
            var combine = (window + alt) % 2 == 1
            d.synchronize()
            var start = perf_counter_ns()
            for _ in range(reps):
                x.zero_grad()
                f(combine).backward()
            d.synchronize()
            var us = Float64(perf_counter_ns() - start) / Float64(reps) / 1e3
            if window:
                print(name, size, "fused" if combine else "eager", window, us, sep=",")
            elif combine:
                assert_true(abs(f(True).item() - value) < 1e-5)
                var grad = x.grad().values()
                for i in range(n):
                    assert_true(abs(grad[i] - reference[i]) * Float32(count) < 2e-5)
            else:
                value = f(False).item()
                reference = x.grad().values()


def losses(d: Device) raises:
    """Alternate the two implementations with a trainable prediction and frozen targets."""
    var rng = RNG(647)
    var names = ["l1", "bce", "poisson"]
    for n in [8192, 1048576]:
        var x = rng.uniform([n], -4, 4, d)
        var y = rng.uniform([n], 0, 1, d, requires_grad=False)
        for kind in range(len(names)):
            def elementwise(combine: Bool) raises {imm} -> F:
                return loss(x, y, kind, combine)

            time_loss(x, names[kind], n, n, elementwise)
    for shape in [[1, 256], [256, 4096], [32, 32000], [1, 128257]]:
        var rows, cols = shape[0], shape[1]
        var x = rng.uniform([rows, cols], -4, 4, d)
        var labels = Tensor[.int32]([Int32((i * 43 + 17) % cols) for i in range(rows)], [rows], d)

        def classify(combine: Bool) raises {imm} -> F:
            if combine:
                return cross_entropy(x, labels)
            return -(log_softmax(x) * labels.one_hot(cols)).sum(-1).mean()

        time_loss(x, String(t"nll-{rows}"), cols, rows, classify)


def masked(x: F, p: Float64, seed: UInt64) raises -> F:
    """Original dropout implementation with an explicit FP32 mask."""
    var mask = F.unsafe_empty(x.device(), x.shape())
    var dst = mask.unsafe_ptr()
    var threshold, scale = UInt64(ceil(p * Float64(1 << 53))), Float32(1 / (1 - p))

    def body[w: Int, al: Int = 1](c: Coord) {var}:
        comptime for lane in range(w):
            var i = Int(c[0]) + lane
            dst[unsafe_offset=i] = scale if (RNG.at(seed, i) >> 11) >= threshold else Float32(0)

    x.device().launch(x.numel(), body)
    return x * mask


def compare_dropout(d: Device) raises:
    var rng = RNG(298)
    for n in [8193, 1 << 20, 1 << 22]:
        var x = rng.uniform([n], -0.8, 0.9, d)
        var g = rng.uniform([n], -0.7, 1.1, d, requires_grad=False)
        var seed = UInt64(0xDB2BE2D0129BB4A7)
        var expected = List[Float32]()
        var gradient = List[Float32]()
        var reps = 6 if n < 10000 else 2
        for window in range(8):
            for j in range(2):
                var store = (j + window) % 2 == 0
                d.synchronize()
                var start = perf_counter_ns()
                for r in range(reps):
                    x.zero_grad()
                    var state = seed + UInt64(r)
                    var y = masked(x, 0.13, state) if store else dropout(x, 0.13, training=True, seed=state)
                    y.backward(g)
                    if not window and r == reps - 1:
                        if store:
                            expected = y.values()
                            gradient = x.grad().values()
                        else:
                            assert_equal(y.values(), expected)
                            assert_equal(x.grad().values(), gradient)
                d.synchronize()
                if window:
                    var us = Float64(perf_counter_ns() - start) / Float64(reps) / 1e3
                    print("dropout", n, "mask" if store else "dropout", window, us, sep=",")


def clip_eager(params: List[F], limit: Float32) raises -> F:
    """Same scaled sum of squares for the nonzero gradients in this benchmark."""
    var d = params[0].device()
    var peak = F.full([], 0, d)
    for p in params:
        var g = p.grad()
        peak = peak.maximum(g.maximum(-g).max())
    var total = F.full([], 0, d)
    for p in params:
        total = total + (p.grad() / peak).square().sum()
    var norm = peak * total.sqrt()
    var bound = F.full([], Float64(limit), d)
    var factor = bound / norm.maximum(bound)
    for p in params:
        var g = p.grad()
        g.assign(g * factor)
    return norm^


def clipping(d: Device, count: Int, n: Int) raises:
    var models = List[List[F]]()
    var total = 0
    for _ in range(2):
        var params = List[F]()
        total = 0
        for i in range(count):
            var size = n + i % 3
            var p = F.full([size], 0, d, requires_grad=True)
            p.backward(F.full([size], -0.25, d))
            params.append(p^)
            total += size
        models.append(params^)
    var expected = sqrt(Float64(total)) / 4
    for window in range(8):
        var limit = Float32(expected * 0.875)
        for i in range(2):
            var mode = (window + i) % 2
            ref params = models[mode]
            d.synchronize()
            var start = perf_counter_ns()
            var norm = clip_grad_norm(params, limit) if mode else clip_eager(params, limit)
            d.synchronize()
            var us = Float64(perf_counter_ns() - start) / 1e3
            assert_true(abs(Float64(norm.item()) / expected - 1) < 1e-5)
            if window:
                print(count, n, "fused" if mode else "eager", window, us, sep=",")
        expected = Float64(limit)
    for params in models:
        for p in params:
            for value in p.grad().values():
                assert_true(abs(Float64(value) + expected / sqrt(Float64(total))) < 1e-5)


def optimizer[O: Optimizer & Movable & Deinitable](var opt: O, x: F, mode: String, once: Bool) raises:
    var d = x.device()
    for i in range(1 if once else 8):
        d.synchronize()
        var start = perf_counter_ns()
        opt.step()
        d.synchronize()
        print(mode, x.numel(), i, Float64(perf_counter_ns() - start) / 1e6, sep=",")


def main() raises:
    var args = argv()
    var modes = ["eager", "fused", "copy", "adam", "sgd", "nesterov", "losses", "dropout", "clip"]
    if len(args) < 3 or (args[1] != "cpu" and args[1] != "gpu") or String(args[2]) not in modes:
        raise Error("usage: fusion cpu|gpu eager|fused|copy|adam|sgd|nesterov|losses|dropout|clip [elements] [once]")
    var d = Device(gpu=args[1] == "gpu", cache_bytes=1 << 30)
    var mode = String(args[2])
    if mode == "losses":
        return losses(d)
    if mode == "dropout":
        return compare_dropout(d)
    if mode == "clip":
        clipping(d, 1, 1 << 20)
        clipping(d, 8, 65536)
        return clipping(d, 16, 513)
    var n = Int(args[3]) if len(args) > 3 else 1 << 22
    var once = len(args) > 4 and args[4] == "once"
    var x = F.full([n], 0.125, d, requires_grad=True)
    var seed = F.full([n], -0.75, d)
    if mode == "adam" or mode == "sgd" or mode == "nesterov":
        x.backward(seed)
        if mode == "adam":
            return optimizer(AdamW([x.copy()]), x, mode, once)
        var momentum = Float64(0.9) if mode == "nesterov" else 0
        return optimizer(SGD([x.copy()], momentum=momentum, nesterov=True), x, mode, once)
    else:
        for i in range(1 if once else 8):
            x.zero_grad()
            d.synchronize()
            var start = perf_counter_ns()
            if mode == "copy":
                x.assign(seed)
                d.synchronize()
                print(mode, n, i, Float64(perf_counter_ns() - start) / 1e6, sep=",")
            else:
                var y = fused[chain](x) if mode == "fused" else eager(x)
                d.synchronize()
                var split = perf_counter_ns()
                y.backward(seed)
                d.synchronize()
                var end = perf_counter_ns()
                print(mode, n, i, Float64(split - start) / 1e6, Float64(end - split) / 1e6, sep=",")
