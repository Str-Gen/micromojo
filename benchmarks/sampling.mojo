"""Check indexed uniforms against SplitMix64 scalar host draws and time complete fills."""

from std.memory import bitcast
from std.sys import argv
from std.testing import assert_equal, assert_true
from std.time import perf_counter_ns
from micromojo import Device, RNG, Tensor

comptime F = Tensor[.float32]


def host(d: Device, n: Int, low: Float64, high: Float64, mut rng: RNG) raises -> F:
    var values = [Float32(low + (high - low) * rng.random()) for _ in range(n)]
    return F(values, [n], d, requires_grad=True)


def check(d: Device) raises:
    var a = RNG(197)
    var b = RNG(197)
    for n in [0, 1, 3, 5, 16, 33, 513, 8195, 129031]:
        for low, high in [(Float64(-1), Float64(1)), (-0.02, 0.02), (-3.765, 5.231), (0.25, 0.25)]:
            var x = host(d, n, low, high, a)
            var y = b.uniform([n], low, high, d)
            assert_equal(a.state, b.state)
            assert_true(y.requires_grad())
            var s, t = x.values(), y.values()
            for j in range(n):
                assert_equal(bitcast[.uint32](s[j]), bitcast[.uint32](t[j]))
    assert_equal(a.next(), b.next())
    print("sample PASS", d.name())


def run(d: Device, n: Int, fast: Bool) raises:
    var rng = RNG(245)
    var label = "indexed" if fast else "host"
    var reps = max(1, min(64, (1 << 20) // n))
    for window in range(8):
        d.synchronize()
        var start = perf_counter_ns()
        for _ in range(reps):
            var x = rng.uniform([n], -0.02, 0.02, d) if fast else host(d, n, -0.02, 0.02, rng)
            _ = x^
        d.synchronize()
        var elapsed = Float64(perf_counter_ns() - start) / (1000 * Float64(reps))
        print(label, n, reps, window, elapsed, sep=",")


def main() raises:
    var args = argv()
    if len(args) != 3 or args[1] not in ["cpu", "gpu"] or args[2] not in ["0", "1"]:
        raise Error("usage: sampling cpu|gpu 0|1 (0 runs the host fill first)")
    var d = Device(gpu=args[1] == "gpu", cache_bytes=128 << 20)
    check(d)
    for n in [16, 6144, 16384, 294912, 1179648, 16777216]:
        for fast in [False, True]:
            run(d, n, fast == (Int(args[2]) == 0))
