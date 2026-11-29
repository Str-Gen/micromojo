"""FP32 GEMM backends: a register-blocked GPU kernel and MAX's CPU matmul.

Every variant computes `C[b] = op(A[b]) @ op(B[b])` for row-major batches where
`op` is the identity or a transpose, matching the `MAT`, `MAT_AT` and `MAT_BT`
storage conventions in `storage.mojo`:

| variant | A storage   | B storage   |
|---------|-------------|-------------|
| `MAT`   | `[b, m, k]` | `[b, k, n]` |
| `MAT_AT`| `[b, k, m]` | `[b, k, n]` |
| `MAT_BT`| `[b, m, k]` | `[b, n, k]` |

No vendor BLAS is involved on either backend.
"""

from max.algorithm import sync_parallelize
from std.math import ceildiv
from std.sys import num_logical_cores, simd_width_of
from std.memory import stack_allocation
from max.gpu import block_idx, global_idx, thread_idx
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier
from max.gpu.host import DeviceBuffer, DeviceContext
from layout import TileTensor, row_major
from linalg.matmul import matmul as _cpu_matmul

# Block tile: BM x BN outputs per block, BK-deep shared slices, TM x TN per thread.
comptime BM = 128
comptime BN = 128
comptime BK = 16
comptime TM = 8
comptime TN = 8
comptime GEMM_THREADS = (BM // TM) * (BN // TN)  # 256
comptime _A_LOADS = BM * BK // GEMM_THREADS  # 8
comptime _B_LOADS = BN * BK // GEMM_THREADS  # 8


def _gemm_kernel[
    transpose_a: Bool, transpose_b: Bool
](
    a: ImmPointer[Float32, ImmUntrackedOrigin],
    b: ImmPointer[Float32, ImmUntrackedOrigin],
    c: MutPointer[Float32, MutUntrackedOrigin],
    m: Int64,
    n: Int64,
    k: Int64,
    alpha: Float32,
    beta: Float32,
    batches: Int64,
    k_chunk: Int64,
):
    var rows = Int(m)
    var cols = Int(n)
    var depth = Int(k)
    # Grid z enumerates (split, batch). Split s covers depth
    # [s * k_chunk, (s + 1) * k_chunk) and writes its own partial product.
    var split = block_idx.z // Int(batches)
    var batch = block_idx.z - split * Int(batches)
    var k_start = split * Int(k_chunk)
    var k_stop = min(depth, k_start + Int(k_chunk))
    var a_base = batch * rows * depth
    var b_base = batch * depth * cols
    var c_base = block_idx.z * rows * cols
    var row0 = block_idx.y * BM
    var col0 = block_idx.x * BN
    var tid = thread_idx.x
    var ty = tid // (BN // TN)
    var tx = tid % (BN // TN)

    # K-major shared tiles: As[kk, i] and Bs[kk, j]; +4 padding breaks bank
    # conflicts on the transposed store path while keeping 16-byte alignment.
    comptime A_STRIDE = BM + 4
    comptime B_STRIDE = BN + 4
    var As = stack_allocation[
        BK * A_STRIDE, Float32, address_space=AddressSpace.SHARED
    ]()
    var Bs = stack_allocation[
        BK * B_STRIDE, Float32, address_space=AddressSpace.SHARED
    ]()

    var acc = SIMD[DType.float32, TM * TN](0)

    for k0 in range(k_start, k_stop, BK):
        # Cooperative global -> shared loads. Consecutive threads touch
        # consecutive global addresses for whichever axis is contiguous.
        comptime for l in range(_A_LOADS):
            var e = tid + l * GEMM_THREADS
            var i: Int
            var kk: Int
            comptime if transpose_a:
                # storage [k, m]: m contiguous
                kk = e // BM
                i = e % BM
            else:
                # storage [m, k]: k contiguous
                i = e // BK
                kk = e % BK
            var gr = row0 + i
            var gk = k0 + kk
            var value: Float32 = 0
            if gr < rows and gk < k_stop:
                comptime if transpose_a:
                    value = a[unsafe_offset=a_base + gk * rows + gr]
                else:
                    value = a[unsafe_offset=a_base + gr * depth + gk]
            As[unsafe_offset=kk * A_STRIDE + i] = value
        comptime for l in range(_B_LOADS):
            var e = tid + l * GEMM_THREADS
            var j: Int
            var kk: Int
            comptime if transpose_b:
                # storage [n, k]: k contiguous
                j = e // BK
                kk = e % BK
            else:
                # storage [k, n]: n contiguous
                kk = e // BN
                j = e % BN
            var gc = col0 + j
            var gk = k0 + kk
            var value: Float32 = 0
            if gc < cols and gk < k_stop:
                comptime if transpose_b:
                    value = b[unsafe_offset=b_base + gc * depth + gk]
                else:
                    value = b[unsafe_offset=b_base + gk * cols + gc]
            Bs[unsafe_offset=kk * B_STRIDE + j] = value
        barrier()

        comptime for kk in range(BK):
            # Rows/cols are split into two strided halves so a warp's shared
            # reads hit distinct banks: thread rows ty*4 and 64 + ty*4.
            var a_lo = As.unsafe_offset(kk * A_STRIDE + ty * 4).unsafe_load[
                width=4
            ]()
            var a_hi = As.unsafe_offset(
                kk * A_STRIDE + BM // 2 + ty * 4
            ).unsafe_load[width=4]()
            var b_lo = Bs.unsafe_offset(kk * B_STRIDE + tx * 4).unsafe_load[
                width=4
            ]()
            var b_hi = Bs.unsafe_offset(
                kk * B_STRIDE + BN // 2 + tx * 4
            ).unsafe_load[width=4]()
            var a_frag = a_lo.join(a_hi)
            var b_frag = b_lo.join(b_hi)
            comptime for i in range(TM):
                comptime for j in range(TN):
                    acc[i * TN + j] = a_frag[i].fma(
                        b_frag[j], acc[i * TN + j]
                    )
        barrier()

    comptime for i in range(TM):
        var r = row0 + (ty * 4 + i if i < 4 else BM // 2 + ty * 4 + (i - 4))
        if r < rows:
            comptime for j in range(TN):
                var col = col0 + (
                    tx * 4 + j if j < 4 else BN // 2 + tx * 4 + (j - 4)
                )
                if col < cols:
                    var index = c_base + r * cols + col
                    var value = alpha * acc[i * TN + j]
                    if beta != 0:
                        value += beta * c[unsafe_offset=index]
                    c[unsafe_offset=index] = value


# Split the reduction when the output tiles alone cannot fill the GPU.
comptime _SPLIT_TARGET_BLOCKS = 256
comptime _SPLIT_MIN_DEPTH = 512


def _split_sum_kernel(
    partial: ImmPointer[Float32, ImmUntrackedOrigin],
    c: MutPointer[Float32, MutUntrackedOrigin],
    size: Int64,
    splits: Int64,
    alpha: Float32,
    beta: Float32,
):
    var i = global_idx.x
    if i < Int(size):
        var total: Float32 = 0
        for s in range(Int(splits)):
            total += partial[unsafe_offset=s * Int(size) + i]
        var value = alpha * total
        if beta != 0:
            value += beta * c[unsafe_offset=i]
        c[unsafe_offset=i] = value


def _split_count(m: Int, n: Int, k: Int, batches: Int) -> Int:
    var tiles = ceildiv(n, BN) * ceildiv(m, BM) * batches
    if tiles * 2 > _SPLIT_TARGET_BLOCKS or k < _SPLIT_MIN_DEPTH:
        return 1
    return max(
        1, min(ceildiv(_SPLIT_TARGET_BLOCKS, tiles), k // (_SPLIT_MIN_DEPTH // 2))
    )


def gpu_gemm[
    transpose_a: Bool, transpose_b: Bool
](
    ctx: DeviceContext,
    a: DeviceBuffer[DType.float32],
    b: DeviceBuffer[DType.float32],
    c: DeviceBuffer[DType.float32],
    m: Int,
    n: Int,
    k: Int,
    batches: Int = 1,
    alpha: Float32 = 1,
    beta: Float32 = 0,
) raises:
    """Enqueue `c = alpha * op(a) @ op(b) + beta * c` on `ctx`'s stream.

    Deep products with few output tiles (weight gradients over a large batch)
    split the reduction across blocks and sum the partials in a second pass.
    """
    comptime kernel = _gemm_kernel[transpose_a, transpose_b]
    var splits = _split_count(m, n, k, batches)
    var k_chunk = ceildiv(ceildiv(k, splits), BK) * BK
    splits = ceildiv(k, k_chunk)
    if splits == 1:
        ctx.enqueue_function[kernel](
            a,
            b,
            c,
            Int64(m),
            Int64(n),
            Int64(k),
            alpha,
            beta,
            Int64(batches),
            Int64(k),
            grid_dim=(ceildiv(n, BN), ceildiv(m, BM), batches),
            block_dim=GEMM_THREADS,
        )
        return
    var size = batches * m * n
    var partial = ctx.enqueue_create_buffer[DType.float32](splits * size)
    ctx.enqueue_function[kernel](
        a,
        b,
        partial,
        Int64(m),
        Int64(n),
        Int64(k),
        Float32(1),
        Float32(0),
        Int64(batches),
        Int64(k_chunk),
        grid_dim=(ceildiv(n, BN), ceildiv(m, BM), splits * batches),
        block_dim=GEMM_THREADS,
    )
    ctx.enqueue_function[_split_sum_kernel](
        partial,
        c,
        Int64(size),
        Int64(splits),
        alpha,
        beta,
        grid_dim=ceildiv(size, 256),
        block_dim=256,
    )
    _ = partial^


def _transpose_into(
    src: ImmPointer[Float32, _],
    dst: MutPointer[Float32, _],
    rows: Int,
    cols: Int,
):
    """Write the `[cols, rows]` transpose of row-major `src[rows, cols]`."""
    comptime TILE = 32
    var row_tiles = ceildiv(rows, TILE)

    def tile(t: Int) {imm}:
        var r0 = t * TILE
        for c0 in range(0, cols, TILE):
            for r in range(r0, min(r0 + TILE, rows)):
                for col in range(c0, min(c0 + TILE, cols)):
                    dst[unsafe_offset=col * rows + r] = src[
                        unsafe_offset=r * cols + col
                    ]

    sync_parallelize(tile, row_tiles)


def _cpu_one[
    transpose_b: Bool
](
    a: ImmPointer[Float32, _],
    b: ImmPointer[Float32, _],
    c: MutPointer[Float32, _],
    m: Int,
    n: Int,
    k: Int,
) raises:
    var a_tile = TileTensor(a, row_major(Int64(m), Int64(k)))
    var c_tile = TileTensor(c, row_major(Int64(m), Int64(n)))
    comptime if transpose_b:
        var b_tile = TileTensor(b, row_major(Int64(n), Int64(k)))
        _cpu_matmul[target="cpu", transpose_b=True](
            c_tile, a_tile.as_imm(), b_tile.as_imm(), None
        )
    else:
        var b_tile = TileTensor(b, row_major(Int64(k), Int64(n)))
        _cpu_matmul[target="cpu"](
            c_tile, a_tile.as_imm(), b_tile.as_imm(), None
        )


def cpu_gemm[
    transpose_a: Bool, transpose_b: Bool
](
    a: ImmPointer[Float32, _],
    b: ImmPointer[Float32, _],
    c: MutPointer[Float32, _],
    m: Int,
    n: Int,
    k: Int,
    batches: Int = 1,
) raises:
    """Compute `c = op(a) @ op(b)` with MAX's multithreaded CPU matmul.

    MAX supports a transposed right operand natively; a transposed left
    operand is materialized once per batch into a scratch buffer.
    """
    var scratch = List[Float32](length=m * k if transpose_a else 0, fill=0)
    for batch in range(batches):
        var a_ptr = a.unsafe_offset(batch * m * k)
        var b_ptr = b.unsafe_offset(batch * k * n)
        var c_ptr = c.unsafe_offset(batch * m * n)
        comptime if transpose_a:
            _transpose_into(a_ptr, scratch.unsafe_ptr(), k, m)
            _cpu_one[transpose_b](scratch.unsafe_ptr(), b_ptr, c_ptr, m, n, k)
        else:
            _cpu_one[transpose_b](a_ptr, b_ptr, c_ptr, m, n, k)
    _ = scratch^


# Skinny outputs with a deep reduction (weight gradients over a large batch)
# leave MAX's output-tiled CPU matmul with only a few tiles to spread across
# cores. These shapes split the reduction across threads instead.
comptime _DEEP_MAX_OUTPUT = 1 << 15
comptime _DEEP_MIN_DEPTH = 1 << 13
comptime _DEEP_MIN_SPAN = 1 << 10


def cpu_deep_gemm_shape(m: Int, n: Int, k: Int, batches: Int) -> Bool:
    return batches == 1 and m * n <= _DEEP_MAX_OUTPUT and k >= _DEEP_MIN_DEPTH


def cpu_deep_gemm_at(
    a: ImmPointer[Float32, _],
    b: ImmPointer[Float32, _],
    c: MutPointer[Float32, _],
    m: Int,
    n: Int,
    k: Int,
):
    """`c[m, n] = a[k, m].T @ b[k, n]` as per-thread outer-product partials
    over slices of `k`, summed in slice order."""
    comptime W = simd_width_of[DType.float32]()
    var chunks = max(1, min(num_logical_cores(), k // _DEEP_MIN_SPAN))
    var span = ceildiv(k, chunks)
    var size = m * n
    var partial = List[Float32](length=chunks * size, fill=0)
    var acc_base = partial.unsafe_ptr()

    def work(t: Int) {imm}:
        var acc = acc_base.unsafe_offset(t * size)
        for kk in range(t * span, min(k, (t + 1) * span)):
            var a_row = a.unsafe_offset(kk * m)
            var b_row = b.unsafe_offset(kk * n)
            for i in range(m):
                var av = a_row[unsafe_offset=i]
                var c_row = acc.unsafe_offset(i * n)
                var j = 0
                while j + W <= n:
                    var cv = c_row.unsafe_offset(j).unsafe_load[width=W]()
                    var bv = b_row.unsafe_offset(j).unsafe_load[width=W]()
                    c_row.unsafe_offset(j).unsafe_store(
                        bv.fma(SIMD[DType.float32, W](av), cv)
                    )
                    j += W
                while j < n:
                    c_row[unsafe_offset=j] += av * b_row[unsafe_offset=j]
                    j += 1

    sync_parallelize(work, chunks)
    var stride = ceildiv(size, num_logical_cores())

    def reduce(r: Int) {imm}:
        for e in range(r * stride, min(size, (r + 1) * stride)):
            var total: Float32 = 0
            for t in range(chunks):
                total += acc_base[unsafe_offset=t * size + e]
            c[unsafe_offset=e] = total

    sync_parallelize(reduce, ceildiv(size, stride))
    _ = partial^
