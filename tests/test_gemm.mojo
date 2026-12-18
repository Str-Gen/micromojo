"""Check GEMM against scalar products in storage order."""

from std.sys import has_accelerator
from std.testing import assert_equal
from micromojo import Device
from micromojo._gemm import gemm, gpu_gemm


def check[ta: Bool, tb: Bool](
    device: Device, m: Int, n: Int, k: Int, batches: Int, beta: Float32, alpha: Float32 = 0.5
) raises:
    # Small integers and binary fractions make the oracle exact in FP32.
    var a = [Float32(i % 13 - 6) for i in range(batches * m * k)]
    var b = [Float32(i % 17 - 8) for i in range(batches * k * n)]
    var c = [Float32(i % 7 - 3) for i in range(batches * m * n)]
    var x = device.upload(a)
    var y = device.upload(b)
    var z = device.upload(c)
    if device.is_gpu:
        comptime if has_accelerator():
            gpu_gemm[ta, tb](device.ctx[], x, y, z, m, n, k, batches, alpha, beta)
    else:
        gemm[ta, tb](device, x, y, z, m, n, k, batches)
    var result = device.download(z, len(c))
    for batch in range(batches):
        for row in range(m):
            for col in range(n):
                var dot: Float32 = 0
                for d in range(k):
                    var ai = d * m + row if ta else row * k + d
                    var bi = col * k + d if tb else d * n + col
                    dot += a[batch * m * k + ai] * b[batch * k * n + bi]
                var i = (batch * m + row) * n + col
                assert_equal(result[i], alpha * dot + beta * c[i] if device.is_gpu else dot)


def run(device: Device) raises:
    comptime for ta in range(2):
        comptime for tb in range(2):
            check[Bool(ta), Bool(tb)](device, 37, 67, 19, 3, -0.25)
            check[Bool(ta), Bool(tb)](device, 64, 32, 16, 2, 0)
            # A second K panel, the last column panel and partial six-row tile.
            check[Bool(ta), Bool(tb)](device, 101, 80, 256, 1, -0.5)
            check[Bool(ta), Bool(tb)](device, 1, 5, 1, 1, 0)
            check[Bool(ta), Bool(tb)](device, 1, 255, 257, 3, 0)
    # Cross a 16-tile row group and exercise a long, uneven reduction.
    check[False, True](device, 517, 35, 7, 2, 0)
    check[True, False](device, 7, 11, 1031, 2, 0.25)
    check[True, False](device, 7, 13, 8193, 1, 0)
    check[True, False](device, 27, 16, 4096, 1, 0)
    check[True, False](device, 67, 65, 3, 1, 0)
    check[True, False](device, 129, 35, 177, 1, 0)
    check[False, False](device, 129, 1, 257, 1, 0)
    check[False, False](device, 1, 1031, 517, 1, 0)
    check[True, False](device, 1, 307, 271, 1, 0)
    check[False, True](device, 79, 63, 581, 2, -0.5)
    check[True, False](device, 64, 72, 1024, 1, 0.25)
    check[False, False](device, 128, 96, 768, 1, 0)
    check[True, True](device, 64, 68, 640, 1, -0.25)
    if not device.is_gpu:
        # A packed left panel with incomplete final row and column tiles.
        check[True, False](device, 1032, 1552, 128, 1, 0)
        check[True, True](device, 1024, 1040, 256, 1, 0)
    print("GEMM PASS", device.name())


def main() raises:
    run(Device())
    comptime if has_accelerator():
        run(Device.gpu())
