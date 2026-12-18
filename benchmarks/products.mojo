"""Time FP32 and BF16 products, with and without FP32 packing, against cuBLAS."""

from std.sys import argv
from std.time import perf_counter_ns
from std.testing import assert_equal
from layout import Coord
from blas_reference import blas_handle, reference
from micromojo import Device, Linear, RNG, Tensor
from micromojo.device import ptr
from micromojo._gemm import gpu_gemm
from micromojo._mma import _pack_pair, _product, _tile, bf16_gemm

comptime F = Tensor[.float32]


def measure[ta: Bool, tb: Bool](d: Device, n: Int, repeats: Int) raises:
    var ctx = d.gpu_context()
    # Dyadic inputs keep every partial sum exactly representable even at K=4096.
    var x = F([Float32((i * 3) % 31 - 15) / 32 for i in range(n * n)], [n, n], d)
    var y = F([Float32((i * 7) % 37 - 18) / 32 for i in range(n * n)], [n, n], d)
    var bx = x.cast[.bfloat16]()
    var by = y.cast[.bfloat16]()
    ref a = x.node[].buf[]
    ref b = y.node[].buf[]
    var tile = _tile(n, n, 1)
    var pair = _pack_pair(d, a, b, ta, tb, n, n, n, n, 1, tile)
    var c = d.alloc[.float32](n * n)
    var check = d.alloc[.float32](n * n)
    var handle = blas_handle(ctx)
    reference(handle, a, b, check, ta, tb, n, n, n)
    var ax = ptr(a)
    var ay = ptr(b)
    var zx = ptr(bx.node[].buf)
    var zy = ptr(by.node[].buf)

    def convert[w: Int, al: Int = 1](at: Coord) {var}:
        # Both inputs have a multiple of four elements. Match the single
        # preparation launch and give cuBLAS compact, preallocated operands.
        var i = Int(at[0]) * 4
        zx.unsafe_offset(i).unsafe_store(ax.unsafe_offset(i).unsafe_load[width=4]().cast[DType.bfloat16]())
        zy.unsafe_offset(i).unsafe_store(ay.unsafe_offset(i).unsafe_load[width=4]().cast[DType.bfloat16]())

    var names = ["fp32", "blas32", "packed", "blas16", "bf16", "cast-blas16", "pack", "cast"]
    var layout = "TN" if ta else "NT" if tb else "NN"
    for window in range(8):
        for offset in range(len(names)):
            var mode = (offset + window) % len(names)
            d.synchronize()
            var start = perf_counter_ns()
            for _ in range(repeats):
                if mode == 0:
                    _ = gpu_gemm[ta, tb](d, a, b, c, n, n, n)
                elif mode == 1:
                    reference(handle, a, b, c, ta, tb, n, n, n)
                elif mode == 2:
                    _product(ctx, pair, c, n, n, n, 1, tile)
                elif mode == 3:
                    reference(handle, bx.node[].buf[], by.node[].buf[], c, ta, tb, n, n, n)
                elif mode == 4:
                    if not bf16_gemm[ta, tb](d, a, b, c, n, n, n, 1):
                        raise Error("requested product does not fit the Tensor Core schedule")
                elif mode == 6:
                    _ = _pack_pair(d, a, b, ta, tb, n, n, n, n, 1, tile)
                else:
                    d.launch(n * n // 4, convert)
                    if mode == 5:
                        reference(handle, bx.node[].buf[], by.node[].buf[], c, ta, tb, n, n, n)
            d.synchronize()
            var ns = Float64(perf_counter_ns() - start) / Float64(repeats)
            if window:
                var work = 2 * n * n * n if mode < 6 else 0
                print(n, layout, names[mode], window, ns / 1e3, Float64(work) / ns / 1e3, sep=",")
            elif mode < 6:
                with c.map_to_host() as actual:
                    with check.map_to_host() as expected:
                        for i in range(n * n):
                            assert_equal(actual[i], expected[i])


def trace(d: Device, n: Int) raises:
    """Warm the layer, then trace its forward, input gradient and weight gradient."""
    var rng = RNG(42)
    var layer = Linear(n, n, d, rng)
    layer.weight.assign(F.full([n, n], 0.5, d))
    layer.bias.assign(F.full([n], 0.125, d))
    var x = F.full([n, n], 0.25, d, requires_grad=True)
    var seed = F.full(x.shape(), -0.125, d)

    def check(tensor: F, expected: Float32) raises:
        for value in tensor.values():
            assert_equal(value, expected)

    for step in range(2):
        x.zero_grad()
        layer.weight.zero_grad()
        layer.bias.zero_grad()
        var y = layer[.bfloat16](x)
        y.backward(seed)
        d.synchronize()
        if step:
            check(y, Float32(n + 1) / 8)
            check(x.grad(), -Float32(n) / 16)
            check(layer.weight.grad(), -Float32(n) / 32)
            check(layer.bias.grad(), -Float32(n) / 8)
    print("Linear BF16 forward and gradients PASS", n, d.name())


def main() raises:
    var args = argv()
    var profile = len(args) > 1 and args[1] == "trace"
    var repeats = Int(args[1]) if len(args) > 1 and not profile else 4
    if repeats < 1 or len(args) > 3 or (len(args) > 2 and Int(args[2]) not in [128, 256, 1024, 2048, 4096]):
        raise Error("usage: products [positive reps|trace] [128|256|1024|2048|4096]")
    var sizes: List[Int] = [Int(args[2])] if len(args) > 2 else [1024, 2048, 4096]
    var d = Device.gpu(cache_bytes=256 << 20)
    with d.gpu_context().push_context() as active:
        for n in sizes:
            if profile:
                trace(d, n)
                continue
            measure[False, False](d, n, repeats)
            measure[False, True](d, n, repeats)
            measure[True, False](d, n, repeats)
