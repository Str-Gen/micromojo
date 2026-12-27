"""GPU operand packing, row products and BF16 Tensor Core products with FP32 accumulation."""

from .device import Device, Ptr, _merge, ptr
from max.gpu.compute.mma import mma
from std.memory import ArcPointer
from std.math import align_up, ceildiv
from std.utils import StaticTuple
from max.gpu import MAX_THREADS_PER_BLOCK_METADATA, WARP_SIZE, block_idx, grid_dim, lane_id, thread_idx
from max.gpu.host import DeviceAttribute, DeviceBuffer, DeviceContext
from max.gpu.host.info import default_accelerator
from max.gpu.memory import external_memory
from max.gpu.sync import barrier
from layout import Coord, Idx, row_major, stack_allocation
from layout.tile_iterator import TileTensorIter
from layout.layout import Layout as TileLayout
from linalg.matmul.gpu._multistage_gemm_gpu import multistage_mma

comptime _BF = DType.bfloat16
comptime _BLOCK, _PACK = 64, 32
comptime _K, _STAGES, _THREADS = 64, 3, 128

comptime _Input = ImmPointer[Float32, ImmUntrackedOrigin]
comptime _Packed = ArcPointer[DeviceBuffer[.float32]]


def _stride(bias: Optional[_Packed], n: Int) -> Int64:
    """A missing addend has stride -1. A column bias repeats on every row."""
    if not bias:
        return -1
    return 0 if len(bias.value()[]) == n else Int64(n)


@inline(.always)
def _pack[dt: DType, whole: Bool](
    src: _Input, dst: MutPointer[Scalar[dt], MutUntrackedOrigin],
    r: Int, k: Int, stride: Int, i: Int, transpose: Bool, padded: Int,
):
    """Round, optionally transpose, and zero-pad one operand in a single pass."""
    var j = block_idx.x * _PACK
    var x, y = thread_idx.x, thread_idx.y
    var base = block_idx.z * r * k
    # Extra column keeps transposed reads in distinct shared memory banks.
    var tile = stack_allocation[dtype=.float32, address_space=.shared](row_major[_PACK, _PACK + 1]())
    comptime if dt == _BF:
        if not transpose and (whole or (k == stride and r == padded)):
            # Without a transpose the whole operand is contiguous.
            var block = i // _PACK * grid_dim.x + block_idx.x
            var off = base + block * (_PACK * _PACK) + (y * _PACK + x) * 4
            var v = src.unsafe_offset(off).unsafe_load[width=4, alignment=16]()
            dst.unsafe_offset(off).unsafe_store[alignment=8](v.cast[dt]())
            return
    comptime if whole or (dt == _BF and default_accelerator()._is_sm_120x()):
        # A partial tile can still use eight vector loads per row. A
        # multiple of four along the contiguous axis keeps each row
        # and batch aligned even if the other dimension is odd.
        if whole or (r if transpose else k) % 4 == 0:
            var row, col = y * 4 + x // 8, x % 8 * 4
            var v = SIMD[DType.float32, 4](0)
            if transpose:
                if whole or (j + row < k and i + col < r):
                    v = src.unsafe_offset(base + (j + row) * r + i + col).unsafe_load[width=4, alignment=16]()
                comptime for p in range(4):
                    tile[row, col + p] = v[p]
                barrier()
                comptime for p in range(4):
                    v[p] = tile[col + p, row]
            elif whole or (i + row < r and j + col < k):
                v = src.unsafe_offset(base + (i + row) * k + j + col).unsafe_load[width=4, alignment=16]()
            var off = (block_idx.z * padded + i + row) * stride + j + col
            dst.unsafe_offset(off).unsafe_store[alignment=8](v.cast[dt]())
            return
    if transpose:
        comptime for t in range(0, _PACK, 8):
            var value: Float32 = 0
            if i + x < r and j + y + t < k:
                # SAFETY: transposed storage is [batch, depth, rows].
                value = src.unsafe_offset(base + (j + y + t) * r + i + x)[]
            tile[y + t, x] = value
        barrier()
    var start = block_idx.z * padded + i + y
    comptime for t in range(0, _PACK, 8):
        var value: Float32 = 0
        if transpose:
            value = tile[x, y + t]
        elif i + y + t < r and j + x < k:
            # SAFETY: contiguous storage is [batch, rows, depth].
            value = src.unsafe_offset(base + (i + y + t) * k + j + x)[]
        dst.unsafe_offset((start + t) * stride + j + x)[] = value.cast[dt]()


@__llvm_metadata(MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](256))
def _operands[dt: DType, whole: Bool](
    a: _Input, b: _Input, scratch: MutPointer[Float32, MutUntrackedOrigin],
    m: Int64, n: Int64, k: Int64, stride: Int64, ta: Int32, tb: Int32, padded: Int64,
):
    # All threads in a block prepare the same operand, including at the boundary.
    var i, split = block_idx.y * _PACK, Int(padded)
    # SAFETY: both padded spans fit in the shared FP32 allocation.
    var x = scratch.unsafe_bitcast[Scalar[dt]]()
    if i < split:
        _pack[dt, whole](a, x, Int(m), Int(k), Int(stride), i, Bool(ta), split)
    else:
        var y = x.unsafe_offset(grid_dim.z * split * Int(stride))
        _pack[dt, whole](b, y, Int(n), Int(k), Int(stride), i - split, not Bool(tb), grid_dim.y * _PACK - split)


@__llvm_metadata(MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(_THREADS)))
def _mma[bm: Int, bk: Int, stages: Int, full_rows: Bool, full_cols: Bool](
    scratch: _Input, bias: _Input, stride: Int64,
    c: MutPointer[Float32, MutUntrackedOrigin],
    rows: Int64, cols: Int64, depth: Int64,
):
    var m, n, k = Int(rows), Int(cols), Int(depth)
    var a = scratch.unsafe_bitcast[Scalar[_BF]]()
    var rm, rn = grid_dim.y * bm, grid_dim.x * bm
    var b = a.unsafe_offset(grid_dim.z * rm * k)
    var row, col = block_idx.y * bm, block_idx.x * bm
    var layout = TileLayout(Coord(Idx[bm], Idx[bk]), Coord(k, Idx[1]))
    comptime Global = TileTensorIter[_BF, type_of(layout), ImmUntrackedOrigin]
    # SAFETY: both operands have whole tiles and K is contiguous in both.
    var left = Global(a.unsafe_offset((block_idx.z * rm + row) * k),
                      layout, bound=bm * k, stride=bk)
    var right = Global(b.unsafe_offset((block_idx.z * rn + col) * k),
                       layout, bound=bm * k, stride=bk)
    comptime stage = row_major[bm, bk]()
    comptime size = bm * bk * stages
    var sm = external_memory[Scalar[_BF], address_space=.shared, alignment=16]()
    comptime Shared = TileTensorIter[_BF, type_of(stage), MutUntrackedOrigin, address_space=.shared, circular=True]
    var xs, ys = Shared(sm, stage, bound=size), Shared(sm.unsafe_offset(size), stage, bound=size)
    comptime side = bm // 2
    comptime assert _THREADS == 4 * WARP_SIZE
    var acc = stack_allocation[dtype=.float32, address_space=.local](
        row_major[(side // 16) * (side // 8), 4]()).fill(0)
    multistage_mma[bm, bm, bk, side, side, _THREADS, stages, True](
        acc, left, right, xs, ys, k // bk)

    # m16n8k16 fragments are column-major in the warp tile. Each lane
    # holds two adjacent columns on two rows separated by eight.
    var warp = thread_idx.x // WARP_SIZE
    row += warp // 2 * side + lane_id() // 4
    col += warp % 2 * side + lane_id() % 4 * 2
    comptime for i in range(side // 8):
        comptime for j in range(side // 8):
            var r, s = row + i * 8, col + j * 8
            if (full_rows or r < m) and (full_cols or s < n):
                comptime frag = j * (side // 16) + i // 2
                var pair = acc.load[width=2]((frag, (i % 2) * 2))
                var index = (block_idx.z * m + r) * n
                var start = index if stride > 0 else 0
                var out = c.unsafe_offset(index + s)
                if full_cols or n % 2 == 0:
                    if stride >= 0:
                        pair += bias.unsafe_offset(start + s).unsafe_load[width=2, alignment=8]()
                    out.unsafe_store[alignment=8](pair)
                else:
                    # Dynamic indexing of the last pair puts every fragment
                    # on the stack. Keep the two lanes statically indexed.
                    comptime for lane in range(2):
                        if s + lane < n:
                            var value = pair[lane]
                            if stride >= 0:
                                value += bias[unsafe_offset=start + s + lane]
                            out[unsafe_offset=lane] = value


def _row_kernel[team: Int, mixed: Bool = False, threads: Int = 512, w: Int = 1](
    a: _Input, b: _Input, c: Ptr[.float32], m: Int64, n: Int64, k: Int64,
    alpha: Float32, beta: Float32, prior: Ptr[.float32],
):
    """Use adjacent columns of B when a warp per dot would stride through rows."""
    comptime groups = threads // team
    var rows, cols, depth = Int(m), Int(n), Int(k)
    var group, lane = divmod(thread_idx.x, team)
    var row = block_idx.z * rows + block_idx.y
    var col = (block_idx.x * team + lane) * w
    var acc = SIMD[DType.float32, w](0)
    if col < cols:
        for t in range(group, depth, groups):
            var x = a[unsafe_offset=row * depth + t]
            var off = (block_idx.z * depth + t) * cols + col
            var y = b.unsafe_offset(off).unsafe_load[width=w, alignment=w * 4]()
            comptime if mixed:
                x = x.cast[_BF]().cast[DType.float32]()
                y = y.cast[_BF]().cast[DType.float32]()
            acc += x * y
    var total = _merge[groups, team, w](acc)
    if not group and col < cols:
        var index = row * cols + col
        var add = SIMD[DType.float32, w](0)
        if beta != 0:
            add = beta * prior.unsafe_offset(index).unsafe_load[width=w]()
        elif prior != c:
            add = prior.unsafe_offset(col).unsafe_load[width=w]()
        c.unsafe_offset(index).unsafe_store[alignment=w * 4](alpha * total + add)


def _direct[ta: Bool, tb: Bool](
    a: _Input, b: _Input, bias: _Input, c: MutPointer[Float32, MutUntrackedOrigin],
    rows: Int64, cols: Int64, depth: Int64, stride: Int64,
):
    """Load FP32 into m16n8k16 fragments and divide the dot product across warps."""
    var m, n, k = Int(rows), Int(cols), Int(depth)
    var group, member = divmod(lane_id(), 4)
    var row, col = block_idx.y * 16, block_idx.x * 16
    var acc = StaticTuple[SIMD[.float32, 4], 2](fill=0)
    for j in range(16 * (thread_idx.x // WARP_SIZE) + member * 2, k, 8 * 16):
        def pair(x: _Input, r: Int, size: Int, offset: Int, along: Bool) {imm} -> SIMD[_BF, 2]:
            var p = x.unsafe_offset(block_idx.z * size * k)
            var outer, inner = r + group, j + offset
            if along:
                return p.unsafe_offset(outer * k + inner).unsafe_load[width=2, alignment=8]().cast[_BF]()
            var ptr = p.unsafe_offset(inner * size + outer)
            return SIMD[.float32, 2](ptr[], ptr[unsafe_offset=size]).cast[_BF]()

        var lhs = SIMD[_BF, 8](0)
        comptime for i in range(4):
            lhs = lhs.insert[offset=i * 2](pair(a, row + i % 2 * 8, m, i // 2 * 8, not ta))
        comptime for i in range(2):
            var s = col + i * 8
            var rhs = pair(b, s, n, 0, tb).join(pair(b, s, n, 8, tb))
            var prev = acc[i]
            mma(acc[i], lhs, rhs, prev)
    var result = _merge[8, WARP_SIZE, 8](acc[0].join(acc[1]))
    if thread_idx.x < WARP_SIZE:
        comptime for i in range(4):
            var r, s = row + group + i % 2 * 8, col + member * 2 + i // 2 * 8
            var y = result.slice[2, offset=i * 2]()
            var index = block_idx.z * m + r
            if stride >= 0:
                y += bias.unsafe_offset(index * Int(stride) + s).unsafe_load[width=2, alignment=8]()
            c.unsafe_offset(index * n + s).unsafe_store[alignment=8](y)


def _tile(m: Int, n: Int, batches: Int, *, allow_large: Bool = True) -> Int:
    """Compare the work per SM including the last, possibly incomplete wave."""
    comptime sms = DeviceContext[].default_device_info.sm_count
    var tiles = ceildiv(m, 64) * ceildiv(n, 64) * batches
    if 2 * tiles <= sms:
        return 32
    # Keep both operands unpadded for the optional 128² kernel.
    comptime if default_accelerator()._is_sm_120x():
        if allow_large and m % 128 == n % 128 == 0:
            return 64
    var wide = ceildiv(m, 96) * ceildiv(n, 96) * batches
    return 96 if 9 * ceildiv(wide, sms) <= 4 * ceildiv(tiles, sms) else 64


def _pack_pair[dt: DType = _BF](
    d: Device, a: DeviceBuffer[.float32], b: DeviceBuffer[.float32],
    ta: Bool, tb: Bool, m: Int, n: Int, k: Int, depth: Int, batches: Int, tile: Int = _BLOCK,
) raises -> _Packed:
    var rows, cols = ceildiv(m, tile) * tile, ceildiv(n, tile) * tile
    comptime assert dt == _BF or dt == .float32
    comptime slots = 2 if dt == _BF else 1
    var pair = d._storage[.float32](batches * (rows + cols) * depth // slots)
    # Specialize once per pair to keep the masked path's registers out
    # of the unpadded kernel.
    def enqueue[whole: Bool]() raises {imm}:
        d.gpu_context().enqueue_function[_operands[dt, whole]](
            a, b, pair[], Int64(m), Int64(n), Int64(k), Int64(depth), Int32(ta), Int32(tb), Int64(rows),
            grid_dim=(depth // _PACK, (rows + cols) // _PACK, batches), block_dim=(_PACK, 8),
        )
    if (dt == _BF or default_accelerator()._is_sm_8x()) and m == rows and n == cols and k == depth:
        enqueue[True]()
    else:
        enqueue[False]()
    return pair^


def _product(
    ctx: DeviceContext[], pair: _Packed, c: DeviceBuffer[.float32],
    m: Int, n: Int, depth: Int, batches: Int, tile: Int, bias: Optional[_Packed] = None,
) raises:
    from ._hopper import hopper
    var extra = bias.value().copy() if bias else pair.copy()
    var stride = _stride(bias, n)

    comptime if default_accelerator()._is_sm_9x():
        # One warp group loads and two compute. Use whole output tiles
        # only when they cover at least half the multiprocessors.
        if (batches == 1 and depth >= 512 and m % 128 == 0 and n % 256 == 0
            and 2 * (m // 128) * (n // 256) >= DeviceContext[].default_device_info.sm_count):
            hopper(ctx, pair[], c, extra[], stride, m, n, depth, ceildiv(m, tile) * tile)
            return

    def issue[side: Int, full_rows: Bool, full_cols: Bool = full_rows]() raises {imm}:
        # Two three-stage 128² blocks use 96 KiB of a 100 KiB SM.
        comptime wide_stages = 3 if side == 128 and default_accelerator()._is_sm_120x() else 4
        comptime chunk, stages = (32, wide_stages) if side >= 96 else (_K, _STAGES)
        ctx.enqueue_function[_mma[side, chunk, stages, full_rows, full_cols]](
            pair[], extra[], stride, c, Int64(m), Int64(n), Int64(depth),
            grid_dim=(ceildiv(n, side), ceildiv(m, side), batches), block_dim=_THREADS,
            shared_mem_bytes=4 * side * chunk * stages,
        )

    def launch[side: Int]() raises {imm}:
        if m % side == n % side == 0:
            issue[side, True]()
        else:
            comptime if default_accelerator()._is_sm_120x():
                # Patch counts can leave a partial row panel even when
                # every output feature pair is present and aligned.
                if n % side == 0:
                    return issue[side, False, True]()
            issue[side, False]()

    comptime info = DeviceContext[].default_device_info
    comptime if default_accelerator()._is_sm_8x() and info.shared_memory_per_multiprocessor >= 128 * 1024:
        # Two four-stage 128² blocks fit per SM. Only change the tile when
        # neither operand has padding so the packed batch strides agree.
        if m % 128 == n % 128 == m % tile == n % tile == 0:
            var blocks = m // 128 * (n // 128) * batches
            if (depth >= 1024 and 2 * blocks >= 3 * info.sm_count) or (depth >= 512 and blocks >= 5 * info.sm_count):
                return issue[128, True]()
    elif default_accelerator()._is_sm_120x():
        if depth >= 512 and m % 128 == n % 128 == 0:
            var blocks = m // 128 * (n // 128) * batches
            if 2 * blocks >= ctx.device().get_attribute(DeviceAttribute.MULTIPROCESSOR_COUNT):
                return issue[128, True]()
    comptime for side in range(32, 97, 32):
        if tile == side:
            return launch[side]()


def bf16_gemm[ta: Bool, tb: Bool](
    d: Device, a: DeviceBuffer[.float32], b: DeviceBuffer[.float32], c: DeviceBuffer[.float32],
    m: Int, n: Int, k: Int, batches: Int, bias: Optional[_Packed] = None,
) raises -> Bool:
    """Return False if padding or the launch grid makes this schedule unsuitable."""
    var depth = max((_STAGES - 1) * _K, align_up(k, _K))
    var tile = _tile(m, n, batches, allow_large=depth >= 512)
    var rows = (ceildiv(m, tile) + ceildiv(n, tile)) * tile
    if batches * depth * rows > max(1 << 20, 4 * batches * k * (m + n)):
        return False
    var ctx = d.gpu_context()
    if batches > ctx.device().get_attribute(DeviceAttribute.MAX_GRID_DIM_Z) or (
        rows // _PACK > ctx.device().get_attribute(DeviceAttribute.MAX_GRID_DIM_Y)
    ):
        return False
    comptime if not tb:
        # A single left row is contiguous in either orientation. Round
        # operands as they arrive, without packing a mostly empty tile.
        # For a few rows, keep the repeated reads of B bounded. Four
        # adjacent columns per lane amortize each scalar load from A.
        var vec = n % 4 == 0 and n >= 128 and k >= 128
        var short = vec and m * n * k <= (4 << 20) and m <= 8 and k <= 1024
        if m == 1 or (not ta and ((m == 2 and k <= 512) or short)):
            def rows_kernel[team: Int, threads: Int = 512, w: Int = 1]() raises {imm}:
                ctx.enqueue_function[_row_kernel[team, True, threads, w]](
                    a, b, c, Int64(m), Int64(n), Int64(k), Float32(1), Float32(Int(_stride(bias, n) > 0)),
                    ptr(bias.value()) if bias else ptr(c),
                    grid_dim=(ceildiv(n, team * w), m, batches), block_dim=threads,
                )

            comptime sms = DeviceContext[].default_device_info.sm_count
            if vec:
                if n <= 3 * sms or (n <= 8 * sms and k > 4096):
                    rows_kernel[2, 512, 4]()
                else:
                    rows_kernel[4, 512, 4]()
            elif m * n * batches <= 3 * sms or k > 2048:
                rows_kernel[4]()
            elif m * n * batches <= 8 * sms:
                rows_kernel[8]()
            else:
                rows_kernel[16, 1024]()
            return True
    # Up to two waves of 16x16 blocks. Avoid the packing launch for short products.
    var small = m * n * batches <= 2 * 16 * 16 * DeviceContext[].default_device_info.sm_count
    if small and k <= 256 and m % 16 == n % 16 == k % 16 == 0:
        ctx.enqueue_function[_direct[ta, tb]](
            a, b, bias.value()[] if bias else b, c, Int64(m), Int64(n), Int64(k), _stride(bias, n),
            grid_dim=(n // 16, m // 16, batches), block_dim=8 * WARP_SIZE,
        )
        return True
    var pair = _pack_pair(d, a, b, ta, tb, m, n, k, depth, batches, tile)
    _product(ctx, pair, c, m, n, depth, batches, tile, bias)
    return True
