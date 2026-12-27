"""Check GEMM against scalar products in storage order."""

from micromojo import gpu_target_available
from std.testing import assert_equal
from micromojo import Device, Tensor
from micromojo._gemm import gemm, gpu_gemm
from max.gpu.host.info import default_accelerator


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
        comptime if gpu_target_available():
            _ = gpu_gemm[ta, tb](device, x, y, z, m, n, k, batches, alpha, beta)
    else:
        _ = gemm[ta, tb](device, x, y, z, m, n, k, batches)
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
            # Aligned small tiles before and after the pipeline fills.
            check[Bool(ta), Bool(tb)](device, 64, 96, 32, 1, 0)
            check[Bool(ta), Bool(tb)](device, 64, 96, 64, 1, -0.5)
            # Sixteen-wide tiles with eight teams, including a partial ring.
            check[Bool(ta), Bool(tb)](device, 112, 48, 192, 1, 0.25)
            check[Bool(ta), Bool(tb)](device, 64, 48, 128, 2, -0.5)
            check[Bool(ta), Bool(tb)](device, 116, 124, 1024, 2, 0.25)
            # Mask all three axes and include idle teams on the final K slice.
            check[Bool(ta), Bool(tb)](device, 31, 127, 33, 2, -0.25)
            check[Bool(ta), Bool(tb)](device, 127, 257, 511, 1, 0.5)
            check[Bool(ta), Bool(tb)](device, 16, 16, 11, 1, -0.25)
            check[Bool(ta), Bool(tb)](device, 128, 64, 128, 2, 0)
            check[Bool(ta), Bool(tb)](device, 96, 64, 224, 2, 0.25)
            # Both axes have partial tiles. The last team can have one
            # fewer 16-deep slice, including after the ring wraps around.
            check[Bool(ta), Bool(tb)](device, 68, 68, 144, 2, -0.5)
            check[Bool(ta), Bool(tb)](device, 156, 524, 272, 1, 0.25)
            check[Bool(ta), Bool(tb)](device, 76, 84, 128, 1, 0.25)
            check[Bool(ta), Bool(tb)](device, 73, 92, 48, 1, -0.25)
            # A second K panel, the last column panel and partial six-row tile.
            check[Bool(ta), Bool(tb)](device, 101, 80, 256, 1, -0.5)
            check[Bool(ta), Bool(tb)](device, 1, 5, 1, 1, 0)
            check[Bool(ta), Bool(tb)](device, 1, 255, 257, 3, 0)
            # Enough independent work for pipelined scalar and vector copies.
            check[Bool(ta), Bool(tb)](device, 65, 131, 19, 48, -0.25)
            check[Bool(ta), Bool(tb)](device, 68, 132, 20, 48, 0)
            # Full K slices with vector-aligned tails on one or both outer axes.
            check[Bool(ta), Bool(tb)](device, 128, 68, 24, 64, 0.25)
            check[Bool(ta), Bool(tb)](device, 68, 128, 24, 64, -0.5)
            check[Bool(ta), Bool(tb)](device, 128, 68, 48, 64, 0.25)
            check[Bool(ta), Bool(tb)](device, 68, 128, 48, 64, -0.5)
            # Complete 32×64 panels, then one short row or column.
            check[Bool(ta), Bool(tb)](device, 96, 128, 48, 48, 0.25)
            check[Bool(ta), Bool(tb)](device, 95, 128, 32, 48, -0.25)
            check[Bool(ta), Bool(tb)](device, 96, 127, 32, 48, -0.5)
            # The intermediate tile with partial rows, columns and K.
            check[Bool(ta), Bool(tb)](device, 68, 68, 268, 56, -0.25)
            # Unit scaling enables the SIMD-group kernel. Exercise both
            # padded operands, a single transpose and the aligned path.
            check[Bool(ta), Bool(tb)](device, 67, 65, 113, 1, 0, 1)
            check[Bool(ta), Bool(tb)](device, 35, 91, 48, 1, 0, 1)
            check[Bool(ta), Bool(tb)](device, 65, 128, 64, 1, 0, 1)
    # Cross a 16-tile row group and exercise a long, uneven reduction.
    check[True, False](device, 68, 68, 264, 56, -0.25)
    check[False, True](device, 517, 35, 7, 2, 0)
    check[True, False](device, 7, 11, 1031, 2, 0.25)
    check[True, False](device, 7, 13, 8193, 1, 0)
    check[True, False](device, 27, 16, 4096, 1, 0)
    # Small XᵀY with nonzero beta, multiple batches and an uneven final group.
    check[True, False](device, 16, 24, 129, 2, 0.25)
    check[True, False](device, 64, 64, 1152, 1, -0.5)
    check[True, False](device, 48, 128, 393, 1, 0.5)
    check[True, False](device, 96, 112, 2561, 1, -0.25)
    comptime F = Tensor[.float32]
    var left = F.full([2, 257, 16], 1, device)
    var right = F.full([2, 257, 24], -0.5, device)
    var bias = F([Float32(i) for i in range(24)], [24], device)
    var biased = left.matmul(right, transpose_a=True, bias=bias.copy())
    assert_equal(biased.values(), [Float32(i % 24) - 128.5 for i in range(2 * 16 * 24)])
    var u = F.full([2, 69, 144], 1, device)
    var w = F.full([2, 76, 144], 0.25, device)
    var offset = F([Float32(i) for i in range(76)], [76], device)
    var tail = u.matmul(w, transpose_b=True, bias=offset.copy())
    assert_equal(tail.values(), [Float32(i % 76) + 36 for i in range(2 * 69 * 76)])
    # Two local slices on a partial tile, alone and within a longer split.
    check[True, False](device, 513, 257, 127, 1, -0.5)
    if device.is_gpu:
        # Both sides of the SM120 handoff between 16 and 32 rows,
        # and a complete wave of rectangular panels with a nonunit alpha.
        check[False, False](device, 127, 257, 513, 1, 0.25)
        check[False, True](device, 127, 513, 257, 1, -0.5)
        check[False, False](device, 1024, 256, 128, 1, -0.25, 0.75)
    check[True, True](device, 53, 117, 401, 2, 0.25)
    check[True, False](device, 67, 65, 3, 1, 0)
    check[True, False](device, 129, 35, 177, 1, 0)
    check[False, False](device, 129, 1, 257, 1, 0)
    check[False, False](device, 1, 1031, 517, 1, 0)
    # A full vector–matrix tile, strided tails and a transposed vector.
    check[False, False](device, 1, 1024, 1024, 1, 0, 1)
    check[False, False](device, 1, 513, 256, 1, 0, 1)
    check[False, False](device, 1, 256, 513, 1, 0, 1)
    check[True, False](device, 1, 320, 192, 1, 0, 1)
    check[True, False](device, 1, 307, 271, 1, 0)
    # Teams of adjacent outputs. Include masked lanes, nonunit scaling,
    # multiple rows and batches, and a single row stored as a column.
    check[False, False](device, 1, 257, 513, 1, -0.5)
    check[True, False](device, 1, 35, 177, 2, 0.25)
    check[False, False](device, 4, 67, 255, 2, 0.5)
    check[False, False](device, 2, 17, 2048, 3, 0)
    var row = F.full([1, 255], 0.5, device)
    var matrix = F.full([255, 513], 1, device)
    var columns = F([Float32(i) for i in range(513)], [513], device)
    var shifted = row.matmul(matrix, bias=columns.copy())
    assert_equal(shifted.values(), [Float32(i) + 127.5 for i in range(513)])
    if device.is_gpu:
        # Partial row and column tiles on a 32-wide schedule. The last
        # 16-deep slice belongs to only one of the block's two teams.
        check[False, True](device, 397, 772, 48, 2, -0.5)
        check[True, False](device, 388, 644, 80, 2, 0.25)
        # A partial reduction with both output edges, then a split
        # reduction with full 64² panels on a large Ampere GPU.
        check[True, False](device, 132, 260, 197, 5, -0.5)
        check[True, False](device, 128, 128, 787, 9, 0.25)
        check[True, False](device, 192, 320, 197, 1, -0.5)
        check[True, False](device, 144, 248, 787, 6, 0.25)
        # A single valid row in the last 64² panel of a split
        # input gradient. Include the old value exactly once.
        check[False, True](device, 385, 512, 784, 1, -0.5)
        # On an 82-SM GPU use incomplete 32×64 panels, then 128²
        # tiles with a nonuniform prior and K slices on the last wave.
        check[False, False](device, 205, 512, 80, 3, 0.25)
        check[False, True](device, 205, 512, 80, 3, -0.5)
        check[False, True](device, 391, 768, 592, 2, 0.25)
        # One and two waves of 64×128 on SM120. The last row
        # tile contains a single valid row in either case.
        check[False, False](device, 129, 128, 528, 24, -0.5)
        var columns = F.full([768, 1536], -0.5, device)
        var patches = F.full([769, 768], 0.25, device)
        var skip = F.full([769, 1536], 0.125, device)
        var added = patches.matmul(columns, bias=skip.copy())
        assert_equal(added.values(), List[Float32](length=769 * 1536, fill=-95.875))
        var partial = F.full([785, 1536], 0.25, device)
        var wide = F.full([1536, 772], -0.5, device)
        assert_equal((partial @ wide).values(), List[Float32](length=785 * 772, fill=-192))
        # Two equal K splits would leave a partial 16-wide slice. The
        # rounded split must neither duplicate nor omit the middle entries.
        var a = F.full([768, 528], 0.25, device)
        var b = F.full([528, 768], -0.5, device)
        assert_equal((a @ b).values(), List[Float32](length=768 * 768, fill=-66))
        var features = F.full([4608, 128], 0.125, device)
        var seed = F.full([4608, 256], -0.5, device)
        var grad = features.matmul(seed, transpose_a=True)
        assert_equal(grad.values(), List[Float32](length=128 * 256, fill=-288))
        # Two split weight gradients with incomplete output panels and
        # one value in the final K slice. Add the prior only at the merge.
        check[True, False](device, 120, 124, 2305, 2, -0.5)
        var samples = F.full([2, 12289, 120], 0.125, device)
        var upstream = F.full([2, 12289, 124], -0.5, device)
        var offset = F([Float32(i) for i in range(124)], [124], device)
        var long = samples.matmul(upstream, transpose_a=True, bias=offset.copy())
        assert_equal(long.values(), [Float32(i % 124) - 768.0625 for i in range(2 * 120 * 124)])
        # Two blocks per SM on a wide GPU. Exercise an 8×16 register
        # tile with a partial last column, then both axes and a K split.
        var x = F.full([2048, 128], 0.25, device)
        var y = F.full([128, 2044], -0.5, device)
        var residual = F.full([2048, 2044], 0.125, device)
        var z = x.matmul(y, bias=residual.copy())
        assert_equal(z.values(), List[Float32](length=2048 * 2044, fill=-15.875))
        var lhs = F.full([2, 784, 1020], 0.25, device)
        var rhs = F.full([2, 784, 2172], -0.5, device)
        var add = F([Float32(i) for i in range(2172)], [2172], device)
        var out = lhs.matmul(rhs, transpose_a=True, bias=add.copy())
        assert_equal(out.values(), [Float32(i % 2172) - 98 for i in range(2 * 1020 * 2172)])
    check[False, True](device, 79, 63, 581, 2, -0.5)
    check[True, False](device, 64, 72, 1024, 1, 0.25)
    check[True, False](device, 128, 256, 2048, 1, -0.5)
    check[False, False](device, 128, 96, 768, 1, 0)
    check[True, True](device, 64, 68, 640, 1, -0.25)
    check[False, True](device, 65, 131, 581, 12, 0.25)
    if not device.is_gpu:
        # Single-row stripes split across workers, including scalar tails.
        check[False, False](device, 1, 1024, 1024, 1, 0)
        check[True, False](device, 1, 515, 1023, 1, 0)
        # Short projections with a final single vector and partial row groups.
        check[False, False](device, 43, 144, 37, 1, 0)
        check[False, False](device, 133, 16, 97, 1, 0)
        # A packed left panel with incomplete final row and column tiles.
        check[True, False](device, 1032, 1552, 128, 1, 0)
        check[True, True](device, 1024, 1040, 256, 1, 0)
    print("GEMM PASS", device.name())


def main() raises:
    run(Device())
    comptime if gpu_target_available():
        var d = Device.gpu(cache_bytes=8 << 20)
        run(d)
        # Reorienting K-contiguous inputs must preserve the nonunit
        # product scale, the prior output and both rectangular strides.
        comptime side = 2048 if default_accelerator()._is_sm_120x() else 1024
        check[False, True](d, side, side + 128, 128, 1, -0.5)
        check[False, False](d, side + 128, side, 160, 1, 0.25)
