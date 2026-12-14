"""Check the GPU GEMM contract against scalar products in storage order."""

from std.testing import assert_equal
from micromojo import Device
from micromojo._gemm import gpu_gemm


def check[ta: Bool, tb: Bool](
    device: Device, m: Int, n: Int, k: Int, batches: Int, beta: Float32
) raises:
    # Small integers and binary fractions make the oracle exact in FP32.
    var a = [Float32(i % 13 - 6) for i in range(batches * m * k)]
    var b = [Float32(i % 17 - 8) for i in range(batches * k * n)]
    var c = [Float32(i % 7 - 3) for i in range(batches * m * n)]
    var x = device.upload(a)
    var y = device.upload(b)
    var z = device.upload(c)
    gpu_gemm[ta, tb](device.ctx[], x, y, z, m, n, k, batches, 0.5, beta)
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
                assert_equal(result[i], 0.5 * dot + beta * c[i])


def main() raises:
    var device = Device.gpu()
    comptime for ta in range(2):
        comptime for tb in range(2):
            check[Bool(ta), Bool(tb)](device, 37, 67, 19, 3, -0.25)
            check[Bool(ta), Bool(tb)](device, 64, 32, 16, 2, 0)
            check[Bool(ta), Bool(tb)](device, 1, 5, 1, 1, 0)
    # Cross a 16-tile row group and exercise a long, uneven reduction.
    check[False, True](device, 517, 35, 7, 2, 0)
    check[True, False](device, 7, 11, 1031, 2, 0.25)
    print("GEMM PASS", device.name())
