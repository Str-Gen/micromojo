"""Kernel-level FP32 GEMM micro-benchmark against a cuBLAS reference.

Run with `pixi run -e bench bench-sgemm [iterations] [filter]`. Each case
checks micromojo's `gpu_gemm` against cuBLAS on random inputs, then times
both with back-to-back launches and one synchronization, so the numbers
reflect device throughput rather than host overhead. cuBLAS is only a
measuring stick: micromojo never links it.
"""

from std.random import random_float64, seed
from std.sys import argv
from std.time import perf_counter_ns
from max.gpu.host import DeviceBuffer, DeviceContext
from layout import TileTensor, row_major
from linalg.matmul.vendor import blas as vendor_blas

from micromojo import Device
from micromojo._gemm import gpu_gemm


@fieldwise_init
struct Case(Copyable):
    var name: String
    var m: Int
    var n: Int
    var k: Int
    var ta: Bool
    var tb: Bool


def _random(ctx: DeviceContext, count: Int) raises -> DeviceBuffer[DType.float32]:
    var host = ctx.enqueue_create_host_buffer[DType.float32](count)
    ctx.synchronize()
    for i in range(count):
        host[i] = Float32(random_float64(-1, 1))
    var dev = ctx.enqueue_create_buffer[DType.float32](count)
    ctx.enqueue_copy(dev, host)
    ctx.synchronize()
    return dev^


def _micromojo(
    device: Device,
    shape: Case,
    a: DeviceBuffer[DType.float32],
    b: DeviceBuffer[DType.float32],
    c: DeviceBuffer[DType.float32],
) raises:
    if shape.ta:
        _ = gpu_gemm[True, False](device, a, b, c, shape.m, shape.n, shape.k)
    elif shape.tb:
        _ = gpu_gemm[False, True](device, a, b, c, shape.m, shape.n, shape.k)
    else:
        _ = gpu_gemm[False, False](device, a, b, c, shape.m, shape.n, shape.k)


def _cublas(
    ctx: DeviceContext,
    shape: Case,
    a: DeviceBuffer[DType.float32],
    b: DeviceBuffer[DType.float32],
    c: DeviceBuffer[DType.float32],
) raises:
    var out = c
    var c_t = TileTensor(out, row_major(Int64(shape.m), Int64(shape.n)))
    if shape.ta:
        var a_t = TileTensor(a, row_major(Int64(shape.k), Int64(shape.m)))
        var b_t = TileTensor(b, row_major(Int64(shape.k), Int64(shape.n)))
        vendor_blas.matmul(
            ctx, c_t, a_t.as_imm(), b_t.as_imm(),
            c_row_major=True, transpose_a=True,
        )
    elif shape.tb:
        var a_t = TileTensor(a, row_major(Int64(shape.m), Int64(shape.k)))
        var b_t = TileTensor(b, row_major(Int64(shape.n), Int64(shape.k)))
        vendor_blas.matmul(
            ctx, c_t, a_t.as_imm(), b_t.as_imm(),
            c_row_major=True, transpose_b=True,
        )
    else:
        var a_t = TileTensor(a, row_major(Int64(shape.m), Int64(shape.k)))
        var b_t = TileTensor(b, row_major(Int64(shape.k), Int64(shape.n)))
        vendor_blas.matmul(
            ctx, c_t, a_t.as_imm(), b_t.as_imm(), c_row_major=True
        )


def _run[
    reference: Bool
](
    device: Device,
    shape: Case,
    a: DeviceBuffer[DType.float32],
    b: DeviceBuffer[DType.float32],
    c: DeviceBuffer[DType.float32],
) raises:
    comptime if reference:
        _cublas(device.ctx[], shape, a, b, c)
    else:
        _micromojo(device, shape, a, b, c)


def _time[
    reference: Bool
](
    device: Device,
    shape: Case,
    a: DeviceBuffer[DType.float32],
    b: DeviceBuffer[DType.float32],
    c: DeviceBuffer[DType.float32],
    iterations: Int,
) raises -> Float64:
    """Median-free steady-state time: warm up, then average one batch."""
    for _ in range(3):
        _run[reference](device, shape, a, b, c)
    device.synchronize()
    var start = perf_counter_ns()
    for _ in range(iterations):
        _run[reference](device, shape, a, b, c)
    device.synchronize()
    return Float64(perf_counter_ns() - start) / Float64(iterations)


def _max_error(
    ctx: DeviceContext,
    got: DeviceBuffer[DType.float32],
    want: DeviceBuffer[DType.float32],
    count: Int,
    k: Int,
) raises -> Float64:
    """Largest absolute difference, scaled by sqrt(k) (the typical magnitude
    of a dot product of k uniform(-1, 1) pairs)."""
    var worst: Float64 = 0
    with got.map_to_host() as g:
        with want.map_to_host() as w:
            for i in range(count):
                worst = max(worst, abs(Float64(g[i]) - Float64(w[i])))
    return worst / (Float64(k) ** 0.5)


def _pad(text: String, width: Int, left: Bool = False) -> String:
    var fill = String(" ") * max(0, width - text.byte_length())
    return text + fill if left else fill + text


def _fmt(value: Float64, digits: Int = 1) -> String:
    return String(round(value, digits))


def main() raises:
    var args = argv()
    var iterations = Int(String(args[1])) if len(args) > 1 else 20
    var filter = String(args[2]) if len(args) > 2 else String("")
    seed(0)
    var device = Device.gpu(cache_bytes=256 << 20)
    ref ctx = device.ctx[]
    var cases = List[Case]()
    # Square reference points.
    cases.append(Case("square-2048", 2048, 2048, 2048, False, False))
    cases.append(Case("square-4096", 4096, 4096, 4096, False, False))
    cases.append(Case("square-8192", 8192, 8192, 8192, False, False))
    # MLP 784->4096->4096->10 at batch 2048: forward x @ W.T, and the
    # backward data (G @ W) and weight (G.T @ X) products.
    cases.append(Case("mlp-fwd-NT", 2048, 4096, 4096, False, True))
    cases.append(Case("mlp-fwd-in-NT", 2048, 4096, 784, False, True))
    cases.append(Case("mlp-bwd-data-NN", 2048, 4096, 4096, False, False))
    cases.append(Case("mlp-bwd-wgrad-TN", 4096, 4096, 2048, True, False))
    cases.append(Case("mlp-bwd-wgrad-in-TN", 4096, 784, 2048, True, False))
    # 30 x 34 = 1020 tiles: exactly three waves of 2 blocks on 170 SMs.
    cases.append(Case("waves-3-NN", 3840, 4352, 4096, False, False))
    # Odd sizes exercise edge tiles.
    cases.append(Case("odd-NN", 3001, 2999, 1531, False, False))

    print(
        "case                  m     n     k   micromojo_TF cublas_TF  ratio "
        " err/sqrt(k)"
    )
    for shape in cases:
        if filter and filter not in shape.name:
            continue
        var a = _random(ctx, shape.m * shape.k)
        var b = _random(ctx, shape.k * shape.n)
        var c = ctx.enqueue_create_buffer[DType.float32](shape.m * shape.n)
        var ref_c = ctx.enqueue_create_buffer[DType.float32](shape.m * shape.n)
        _micromojo(device, shape, a, b, c)
        _cublas(ctx, shape, a, b, ref_c)
        ctx.synchronize()
        var err = _max_error(ctx, c, ref_c, shape.m * shape.n, shape.k)
        var flops = 2.0 * Float64(shape.m) * Float64(shape.n) * Float64(shape.k)
        var ours = _time[False](device, shape, a, b, c, iterations)
        var theirs = _time[True](device, shape, a, b, ref_c, iterations)
        var ours_tf = flops / ours / 1e3
        var theirs_tf = flops / theirs / 1e3
        print(
            _pad(shape.name, 20, left=True),
            _pad(String(shape.m), 5),
            _pad(String(shape.n), 5),
            _pad(String(shape.k), 5),
            _pad(_fmt(ours_tf), 12),
            _pad(_fmt(theirs_tf), 10),
            _pad(_fmt(ours_tf / theirs_tf, 2), 6),
            "  ",
            err,
        )
