"""Exact attention and its VJP. Optional GPU replay for multi-head workloads."""

from std.math import isfinite
from std.memory import ArcPointer
from std.sys import argv
from std.time import perf_counter_ns
from micromojo import Device, RNG, Tensor
from micromojo.nn import scaled_dot_product_attention, softmax
from steps import windows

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


def replay(
    d: Device, length: Int, width: Int, group: Int, window: Int, train: Bool, reps: Int,
    *, batch: Int = 4, heads: Int = 2, keys: Int = 0,
) raises:
    """One stream. Each replay writes fresh gradients."""
    var rng = RNG(855)
    var shape: List[Int] = [batch, length, heads * width]
    var kv: List[Int] = [batch, keys if keys else length, heads * width]
    var q = rng.uniform(shape.copy(), -1, 1, d, requires_grad=train)
    var k = rng.uniform(kv.copy(), -1, 1, d, requires_grad=train)
    var v = rng.uniform(kv^, -1, 1, d, requires_grad=train)
    var g = rng.uniform(shape.copy(), -1, 1, d, requires_grad=False) if train else q.copy()
    var result = ArcPointer(List[F]())

    def step() raises {imm}:
        var y = scaled_dot_product_attention(
            q, k, v, heads=heads, causal=group > 0, window=window, causal_block_size=max(1, group),
        )
        if train:
            y.backward(g)
        result[].append(y.detach())

    d.synchronize()
    var start = perf_counter_ns()
    var graph = d.capture(step)
    var setup = perf_counter_ns() - start

    def play() raises {imm}:
        graph.replay()

    var mode = "vjp" if train else "infer"
    var label = String(t"{length},{width},{group},{window},{mode}")
    if keys:
        label = String(t"{batch},{length},{keys},{heads},{width},{mode}")
    windows(d, label, reps, play, setup)
    var checks = result[].copy()
    if train:
        checks.extend([q.grad(), k.grad(), v.grad()])
    for i in range(len(checks)):
        var value = checks[i].square().mean().item()
        if not isfinite(value):
            raise Error("nonfinite attention output or gradient")
        print(label, String(t"mean_square_{i}"), value, sep=",")


def main() raises:
    var args = argv()
    var methods = ["dense", "online", "causal", "window"]
    if len(args) > 1 and args[1] == "crops":
        var reps = Int(args[2]) if len(args) > 2 else 16
        if len(args) > 3 or reps < 1:
            raise Error("usage: attention crops [positive reps]")
        var device = Device.gpu(cache_bytes=512 << 20)
        # Two global views of 16 patches and six local views of four
        # patches. Also cover uneven tiles and selected-query attention.
        for width in [32, 64]:
            for batch in [2, 16, 64, 192, 256, 768, 1024, 3072, 4096]:
                for t, s in [
                    (3, 3), (4, 4), (5, 5), (8, 8), (9, 9), (12, 12), (15, 15), (16, 16), (17, 17),
                    (4, 16), (8, 16), (12, 16), (16, 32),
                ]:
                    for train in [False, True]:
                        replay(device, t, width, 0, 0, train, reps, batch=batch, heads=128 // width, keys=s)
        return
    if len(args) > 1 and args[1] == "boundary":
        var sms = Int(args[2]) if len(args) > 2 else 82
        if len(args) > 3 or sms <= 0 or sms > Int.max // 16:
            raise Error("usage: attention boundary [positive SM count]")
        # Freeze the SM count so different builds see the same shapes.
        var device = Device.gpu(cache_bytes=256 << 20)
        var found = False
        for width in [32, 64]:
            for heads in [4, 6, 8, 10, 12, 16, 24]:
                for t in [32, 48, 56, 64, 72, 81, 92, 98, 109, 112, 121, 127]:
                    var low = sms * (8 if width == 32 else 4)
                    if not low <= heads * t < low * 2:
                        continue
                    found = True
                    for s in [t, 2 * t, 3 * t, 4 * t, 512, 1024]:
                        for train in [False, True]:
                            replay(device, t, width, 0, 0, train, 48, batch=1, heads=heads, keys=s)
        if not found:
            raise Error("no short grids for this SM count")
        return
    if len(args) > 1 and args[1] == "short":
        var reps = Int(args[2]) if len(args) > 2 else 32
        var batch = Int(args[3]) if len(args) > 3 else 4
        if len(args) > 4 or min(reps, batch) < 1:
            raise Error("usage: attention short [positive reps] [batch]")
        var device = Device.gpu(cache_bytes=512 << 20)
        for width in [32, 64]:
            for heads in [2, 4, 6, 8, 12, 16, 24]:
                for t, s in [
                    (16, 48), (25, 75), (32, 32), (36, 108), (48, 96), (49, 147), (64, 64), (64, 192),
                    (72, 72), (81, 243), (98, 98), (96, 192), (109, 257), (112, 112), (121, 363), (127, 127),
                ]:
                    for train in [False, True]:
                        replay(device, t, width, 0, 0, train, reps, batch=batch, heads=heads, keys=s)
        return
    if len(args) > 1 and args[1] == "replay":
        var reps = Int(args[2]) if len(args) > 2 else 16
        if len(args) > 3 or reps <= 0:
            raise Error("usage: attention replay [positive reps]")
        var device = Device.gpu(cache_bytes=256 << 20)
        for size in [128, 288, 512, 1024, 2048]:
            for width in [32, 64]:
                for block, window in [(0, 0), (1, 0), (66, 0), (1, 64)]:
                    for train in [False, True]:
                        replay(device, size, width, block, window, train, reps)
        return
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
