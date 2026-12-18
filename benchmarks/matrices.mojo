"""Resident square FP32 products with an exact periodic scalar oracle."""

from std.sys import argv
from std.testing import assert_equal
from std.time import perf_counter_ns
from std.utils import StaticTuple
from layout import Coord
from micromojo import Device, Tensor
from micromojo._gemm import gemm

comptime F = Tensor[.float32]


def a(i: Int) -> Float32:
    return Float32(i * 3 % 31 - 15) / 32


def b(i: Int) -> Float32:
    return Float32(i * 7 % 37 - 18) / 32


def measure[ta: Bool, tb: Bool](d: Device, x: F, y: F, n: Int) raises:
    var layout = "TN" if ta else "NT" if tb else "NN"
    var z = d.alloc[.float32](n * n)
    for window in range(8):
        d.synchronize()
        var start = perf_counter_ns()
        _ = gemm[ta, tb](d, x.node[].buf[], y.node[].buf[], z, n, n, n)
        d.synchronize()
        var ns = Float64(perf_counter_ns() - start)
        if window:
            print(n, layout, "fp32", window, ns / 1e3, Float64(2 * n * n * n) / ns / 1e3, sep=",")
        else:
            # The input periods bound the number of distinct dot products.
            # Even at K=4096, every partial sum is exactly representable.
            var expected = List[Float32]()
            for i in range(31):
                for j in range(37):
                    var total = Float32(0)
                    for k in range(n):
                        total += a(k * n + i if ta else i * n + k) * b(j * n + k if tb else k * n + j)
                    expected.append(total)
            var actual = d.download(z, n * n)
            for i in range(n):
                for j in range(n):
                    assert_equal(actual[i * n + j], expected[(i % 31) * 37 + j % 37])


def arithmetic[chains: Int](d: Device) raises:
    """Measure sustained FP32 FMA throughput with independent accumulators."""
    comptime count = 1 << 18
    comptime steps = 1024
    var x = F([a(i) for i in range(count * chains)], [chains, count], d)
    var y = F.unsafe_empty(d, [chains, count])
    # Runtime operands prevent constant folding. The final increment is exactly one.
    var args = F([1, 1 / Float32(steps)], [2], d)
    var src, dst, p = x.unsafe_ptr(), y.unsafe_ptr(), args.unsafe_ptr()

    def kernel[w: Int, al: Int = 1](at: Coord) {var}:
        comptime V = SIMD[.float32, w]
        var scale, shift = V(p[]), V(p[unsafe_offset=1])
        var values = StaticTuple[V, chains](fill=0)
        comptime for j in range(chains):
            values[j] = src.unsafe_offset(j * count + Int(at[0])).unsafe_load[width=w]()
        for _ in range(steps // 4):
            comptime for _ in range(4):
                comptime for j in range(chains):
                    values[j] = values[j].fma(scale, shift)
        comptime for j in range(chains):
            dst.unsafe_offset(j * count + Int(at[0])).unsafe_store(values[j])

    for window in range(8):
        d.synchronize()
        var start = perf_counter_ns()
        d.launch(count, kernel, steps * chains)
        d.synchronize()
        var ns = Float64(perf_counter_ns() - start)
        if window:
            var rate = Float64(2 * chains * steps * count) / ns / 1e3
            print(count, chains, "fma", window, ns / 1e3, rate, sep=",")
        else:
            var result = y.values()
            for i in range(len(result)):
                assert_equal(result[i], a(i) + 1)
    _ = x^
    _ = args^


def main() raises:
    var args = argv()
    if len(args) not in [2, 3] or args[1] not in ["cpu", "gpu"] or (len(args) == 3 and args[2] != "fma"):
        raise Error("usage: matrices cpu|gpu [fma]")
    var d = Device(gpu=args[1] == "gpu", cache_bytes=128 << 20)
    if len(args) == 3:
        arithmetic[8](d)
        return arithmetic[12](d)
    for n in [1024, 2048, 4096]:
        var x = F([a(i) for i in range(n * n)], [n, n], d)
        var y = F([b(i) for i in range(n * n)], [n, n], d)
        measure[False, False](d, x, y, n)
        measure[False, True](d, x, y, n)
        measure[True, False](d, x, y, n)
