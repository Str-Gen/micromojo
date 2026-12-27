"""Time FP32 and mixed row panels and check every output against cuBLAS."""

from std.sys import argv
from std.testing import assert_equal
from std.time import perf_counter_ns

from blas_reference import blas_handle, reference
from micromojo import Device, Tensor
from micromojo._gemm import gpu_gemm
from micromojo._mma import bf16_gemm


def measure[ta: Bool, tb: Bool, mixed: Bool = False](d: Device, m: Int, n: Int, k: Int, reps: Int) raises:
    comptime F = Tensor[.float32]
    # Both dyadic inputs are exact in BF16 and every partial sum fits
    # in FP32. The FP32 cuBLAS result is an exact oracle for both paths.
    var x = F([Float32(i * 3 % 31 - 15) / 32 for i in range(m * k)], [m, k], d)
    # Even at K=131072, 15 * 8 * K is below 2^24.
    var radius = 8 if k > 32768 else 18
    var y = F([Float32(i * 7 % (2 * radius + 1) - radius) / 32 for i in range(n * k)], [k, n], d)
    ref a = x.node[].buf[]
    ref b = y.node[].buf[]
    var c = d.alloc[.float32](m * n)
    var check = d.alloc[.float32](m * n)
    var handle = blas_handle(d.gpu_context())
    reference(handle, a, b, check, ta, tb, m, n, k)
    var layout = "TN" if ta else "NT" if tb else "NN"
    for window in range(8):
        d.synchronize()
        var start = perf_counter_ns()
        for _ in range(reps if window else 3):
            comptime if mixed:
                if not bf16_gemm[ta, tb](d, a, b, c, m, n, k, 1):
                    raise Error("unsupported BF16 product")
            else:
                _ = gpu_gemm[ta, tb](d, a, b, c, m, n, k)
        d.synchronize()
        var us = Float64(perf_counter_ns() - start) / 1000 / Float64(reps)
        if window:
            print(m, n, k, layout, window, us, sep=",")
        else:
            with c.map_to_host() as actual:
                with check.map_to_host() as expected:
                    for i in range(m * n):
                        assert_equal(actual[i], expected[i])


def main() raises:
    var args = argv()
    var reps = Int(args[1]) if len(args) > 1 else 28
    var group = String(args[2]) if len(args) > 2 else "partial"
    var mixed = group in ["bf16-partial", "bf16-aligned", "bf16-odd"]
    var patches = group in ["fp32-partial", "fp32-aligned", "fp32-odd"]
    var reduction = group in ["reduction", "reduction-edges", "reduction-long"]
    var general = group in ["partial", "aligned", "narrow", "ragged"]
    if len(args) > 3 or reps < 1 or not (mixed or patches or reduction or general):
        raise Error("expected positive reps and a group from run_rectangles.py")
    var rows: List[Int] = [207, 253, 301, 345, 434, 492, 575, 721, 831, 1001, 1287, 1667, 1899, 2111, 2753]
    var axes: List[Tuple[Int, Int]] = [(256, 256), (320, 640), (640, 320)]
    if group == "aligned":
        rows = [256, 384, 512, 768, 896, 1024, 1152, 1536, 2048]
        axes = [(256, 512), (512, 256)]
    if group == "ragged":
        rows = [17, 31, 43, 69, 117, 127, 253, 511, 911, 1537]
        axes = [
            (33, 17), (97, 67), (207, 145), (254, 129), (257, 513),
            (513, 255), (515, 257), (586, 767), (769, 515),
        ]
    elif reduction:
        rows = [
            63, 64, 65, 98, 128, 191, 196, 254, 294, 387, 392, 512,
            513, 588, 701, 769, 784, 1023, 1176, 1218, 1510, 1839, 2047, 2049,
        ]
        axes = [
            (256, 256), (256, 512), (320, 640), (384, 384), (384, 768), (768, 384),
            (768, 768), (1536, 768), (768, 1536), (1024, 1024), (644, 388), (704, 592),
        ]
        if group == "reduction-edges":
            axes = [
                (128, 128), (192, 256), (192, 320), (192, 384), (288, 224), (384, 160),
                (456, 248), (388, 644), (592, 704), (1280, 1152), (1536, 1536), (384, 48),
            ]
        elif group == "reduction-long":
            # Activation rows from local and global crops, plus nearby
            # incomplete K slices and grids on either side of one wave.
            rows = [
                896, 1024, 1025, 1176, 1536, 1960, 2048, 2049, 3072, 3456, 4096, 4237,
                6144, 8127, 8192, 9216, 12288, 16384, 19456, 32768, 49159, 65536, 98304, 131072,
            ]
            axes = [
                (64, 64), (128, 128), (128, 256), (256, 128), (256, 256), (128, 384), (384, 128),
                (128, 192), (192, 320), (64, 512), (192, 384), (128, 640), (256, 384), (192, 252),
            ]
    elif mixed or patches:
        rows = [196, 392, 588, 784, 1176, 1568, 2352, 3136]
        if group in ["bf16-aligned", "fp32-aligned"]:
            rows = [128, 256, 384, 512, 768, 1152, 2304, 3456]
        if group in ["bf16-odd", "fp32-odd"]:
            rows = [171, 273, 515, 1047, 1361, 2021]
        axes = [
            (192, 192), (192, 384), (384, 384), (384, 768), (768, 384),
            (768, 768), (1536, 768), (768, 1536), (384, 48), (768, 48),
        ]
    elif group == "narrow":
        rows = [1, 3, 7, 9, 16, 27, 31, 34, 63, 79, 113, 127, 129, 161]
        axes = [(256, 320), (1024, 384), (4096, 256), (8192, 128), (8192, 1024), (16384, 1024), (32768, 256)]
    else:
        axes.extend([
            (384, 384), (768, 768), (1024, 1024), (1536, 768), (768, 1536),
            (704, 592), (1160, 624), (1152, 256), (1536, 512),
        ])
    var d = Device.gpu(cache_bytes=512 << 20)
    with d.gpu_context().push_context() as _:
        for m in rows:
            for n, k in axes:
                if reduction:
                    measure[True, False](d, k, n, m, reps)
                    continue
                if mixed:
                    measure[False, False, True](d, m, n, k, reps)
                    measure[False, True, True](d, m, n, k, reps)
                    if m % 4 == 0:
                        measure[True, False, True](d, k, n, m, reps)
                    continue
                measure[False, False](d, m, n, k, reps)
                measure[False, True](d, m, n, k, reps)
                if group == "ragged" or m % (4 if patches else 16) == 0:
                    measure[True, False](d, k, n, m, reps)
