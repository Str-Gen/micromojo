"""FP32 GEMM backends: register-blocked GPU kernels and MAX's CPU matmul.

Compute C = op(A) @ op(B) for row-major batches. A transposed operand
has its two stored dimensions exchanged. MAX may select a platform library.
"""

from std.math import ceildiv
from std.algorithm import tile
from std.sys import has_accelerator, simd_width_of
from std.runtime import parallelism_level
from std.sys.info import default_accelerator
from std.memory import stack_allocation
from std.utils import StaticTuple
from max.gpu import block_idx, global_idx, thread_idx
from max.gpu.memory import (
    AddressSpace,
    async_copy,
    async_copy_commit_group,
    async_copy_wait_group,
    external_memory,
)
from max.gpu.sync import barrier
from max.gpu.host import (
    DeviceAttribute,
    DeviceBuffer,
    DeviceContext,
    FuncAttribute,
)
from layout import TileTensor, row_major
from .device import Device, ptr
from linalg.bmm import batched_matmul
from linalg.matmul import matmul
from linalg.transpose import _process_tile

# In the NVIDIA pipeline a block computes a BM x BN output tile from BK-deep slices of A and B, with
# STAGES slices in flight. Warps tile the block in 64 x 64 pieces and each lane
# owns an 8 x 16 sub-tile (two 4-row and four 4-column runs). Two shapes are
# instantiated:
#
# | config | BM x BN   | threads | stages | blocks/SM | used for          |
# |--------|-----------|---------|--------|-----------|-------------------|
# | small  | 128 x 128 | 128     | 4      | 2         | few output tiles  |
# | large  | 256 x 128 | 256     | 4      | 1         | many output tiles |
#
# The large tile moves 25% less data from L2 per FMA. On a power-capped GPU
# that energy turns directly into clock speed.
comptime BK = 8
comptime TM = 8
comptime TN = 16
comptime _WARP_M = 64
comptime _WARP_N = 64


@always_inline
def _threads[bm: Int, bn: Int]() -> Int:
    return (bm // _WARP_M) * (bn // _WARP_N) * 32


@fieldwise_init
struct _Loader[k_contig: Bool, vec: Bool, outer: Int, threads: Int](
    TrivialRegisterPassable
):
    """One thread's share of the copies for one operand slice.

    The slice is `outer` wide (BM for A, BN for B) and BK deep, stored K-major
    in shared memory with rows of `outer + 4` floats: the padding keeps rows
    16-byte aligned and puts the 8 k rows of a transposing copy in distinct
    banks.

    Every copy a thread issues is affine in k, so the loader keeps one source
    pointer that advances a slice per tile, a mask of in-range outer indices,
    and the thread's first k row. A k-contiguous operand (`[outer, k]`
    storage) is transposed element by element: thread t copies k row t % 8 of
    outer indices t // 8 + (threads / 8) l, so a warp reads whole 32-byte
    sectors. An outer-contiguous operand (`[k, outer]`) copies 16-byte runs
    when `vec` promises the outer extent is a multiple of 4, and single
    elements otherwise. Out-of-range elements are zero-filled.
    """

    var src: Pointer[
        Float32, ImmUntrackedOrigin, address_space=AddressSpace.GLOBAL
    ]
    # 32-bit fields: two loaders stay live across the k loop, and 64-bit
    # integers would cost a register pair each.
    var step: Int32  # elements between consecutive slices
    var stride: Int32  # elements between a thread's copies within a slice
    var dst: Int32
    var mask: UInt32
    var k_first: Int32

    comptime STRIDE = Self.outer + 4
    comptime SLICE = BK * Self.STRIDE
    comptime WIDE = Self.vec and not Self.k_contig
    comptime BYTES = 16 if Self.WIDE else 4
    # Threads per k row of an outer-contiguous slice.
    comptime ROW_THREADS = Self.outer // 4 if Self.WIDE else Self.outer
    comptime COPIES = Self.outer * BK // (
        Self.threads * (4 if Self.WIDE else 1)
    )
    # k-row spacing of a thread's copies (outer-contiguous operands only).
    comptime K_STRIDE = Self.threads // Self.ROW_THREADS
    comptime DST_STRIDE = (Self.threads // BK) if Self.k_contig else (
        Self.K_STRIDE * Self.STRIDE
    )

    @staticmethod
    @always_inline
    def make(
        src: ImmPointer[Float32, ImmUntrackedOrigin],
        base: Int,
        outer0: Int,
        outer_size: Int,
        depth: Int,
        k0: Int,
        tid: Int,
    ) -> Self:
        comptime assert Self.threads % BK == 0
        comptime assert Self.threads % Self.ROW_THREADS == 0
        var g = src.unsafe_address_space_cast[AddressSpace.GLOBAL]()
        var mask: UInt32 = 0
        comptime if Self.k_contig:
            var o = tid // BK
            comptime for l in range(Self.COPIES):
                if outer0 + o + l * Self.DST_STRIDE < outer_size:
                    mask |= UInt32(1) << UInt32(l)
            return Self(
                g.unsafe_offset(base + (outer0 + o) * depth + k0 + tid % BK),
                Int32(BK),
                Int32(Self.DST_STRIDE * depth),
                Int32((tid % BK) * Self.STRIDE + o),
                mask,
                Int32(tid % BK),
            )
        else:
            var o = (tid % Self.ROW_THREADS) * (4 if Self.WIDE else 1)
            var kk = tid // Self.ROW_THREADS
            if outer0 + o < outer_size:
                mask = 1
            return Self(
                g.unsafe_offset(base + (k0 + kk) * outer_size + outer0 + o),
                Int32(BK * outer_size),
                Int32(Self.K_STRIDE * outer_size),
                Int32(kk * Self.STRIDE + o),
                mask,
                Int32(kk),
            )

    @always_inline
    def issue[
        checked: Bool = True, pipelined: Bool = True
    ](mut self, dst: _SharedPtr, k_left: Int):
        """Copy the current slice into `dst`, then advance one slice.
        `k_left` is the number of k rows remaining from this slice on;
        `checked=False` promises a full slice inside the operand."""
        comptime assert pipelined or (checked and not Self.WIDE)
        var out = dst.unsafe_offset(Int(self.dst))
        var left = Int32(k_left)
        comptime for l in range(Self.COPIES):
            var from_ = self.src.unsafe_offset(Int(Int32(l) * self.stride))
            var to = out.unsafe_offset(l * Self.DST_STRIDE)
            comptime if not checked:
                async_copy[Self.BYTES](from_, to)
            else:
                var ok: Bool
                comptime if Self.k_contig:
                    ok = self.k_first < left and (
                        self.mask >> UInt32(l)
                    ) & 1 != 0
                else:
                    ok = self.mask != 0 and self.k_first + Int32(
                        l * Self.K_STRIDE
                    ) < left
                comptime if pipelined:
                    async_copy[Self.BYTES, fill = Float32(0)](
                        from_, to, src_size=Int32(Self.BYTES) if ok else Int32(0)
                    )
                else:
                    to[] = from_[] if ok else Float32(0)
        self.src = self.src.unsafe_offset(Int(self.step))


@fieldwise_init
struct _Frags(TrivialRegisterPassable):
    """One k step of a lane's operands: 8 A rows and 16 B columns."""

    var a: SIMD[DType.float32, TM]
    var b: SIMD[DType.float32, TN]


comptime _SharedPtr = MutPointer[
    Float32, MutUntrackedOrigin, address_space=AddressSpace.SHARED
]


@always_inline
def _ld4(p: _SharedPtr, offset: Int) -> SIMD[DType.float32, 4]:
    return p.unsafe_offset(offset).unsafe_load[width=4, alignment=16]()


@always_inline
def _load_frags[
    a_stride: Int, b_stride: Int
](a_tile: _SharedPtr, b_tile: _SharedPtr, kk: Int) -> _Frags:
    var ra = kk * a_stride
    var rb = kk * b_stride
    return _Frags(
        _ld4(a_tile, ra).join(_ld4(a_tile, ra + 32)),
        _ld4(b_tile, rb).join(_ld4(b_tile, rb + 16)).join(
            _ld4(b_tile, rb + 32).join(_ld4(b_tile, rb + 48))
        ),
    )


# Output tiles are visited in groups of _GROUP_M tile rows, column by column,
# so concurrently resident blocks share A row panels and B column panels in L2
# (worth ~2% once operands outgrow the L2).
comptime _GROUP_M = 16


@always_inline
def _tile_coords(tile: Int, tiles_m: Int, tiles_n: Int) -> Tuple[Int, Int, Int]:
    """Map a linear tile index to (batch, tile row, tile column)."""
    var per_batch = tiles_m * tiles_n
    var batch = tile // per_batch
    var t = tile - batch * per_batch
    var group_size = _GROUP_M * tiles_n
    var first = (t // group_size) * _GROUP_M
    var height = min(tiles_m - first, _GROUP_M)
    var within = t % group_size
    return (batch, first + within % height, within // height)


# `maxntid` lets ptxas use up to 255 registers per thread: two 128-thread
# blocks or one 256-thread block still fit an SM's register file.
@__llvm_metadata(
    `nvvm.maxntid`=StaticTuple[Int32, 1](Int32(_threads[bm, bn]()))
)
def _gemm_kernel[
    transpose_a: Bool,
    transpose_b: Bool,
    vec: Bool,
    bm: Int,
    bn: Int,
    stages: Int,
](
    a: ImmPointer[Float32, ImmUntrackedOrigin],
    b: ImmPointer[Float32, ImmUntrackedOrigin],
    c: MutPointer[Float32, MutUntrackedOrigin],
    partial: MutPointer[Float32, MutUntrackedOrigin],
    m: Int64,
    n: Int64,
    k: Int64,
    alpha: Float32,
    beta: Float32,
    dp_tiles: Int64,
    tail_tiles: Int64,
    k_chunk: Int64,
):
    """One block per output tile, or per (tail tile, k split).

    Blocks below `dp_tiles` compute whole tiles and write `c`. The rest split
    the last `tail_tiles` tiles along k into `k_chunk`-deep pieces and write
    dense bm x bn partials, which `_tail_sum_kernel` reduces in split order.
    """
    comptime threads = _threads[bm, bn]()
    comptime LoadA = _Loader[not transpose_a, vec, bm, threads]
    comptime LoadB = _Loader[transpose_b, vec, bn, threads]
    var rows = Int(m)
    var cols = Int(n)
    var depth = Int(k)
    var block = block_idx.x
    var tile = block
    var k_start = 0
    var k_stop = depth
    var tail = block >= Int(dp_tiles)
    var piece = 0
    if tail:
        var u = block - Int(dp_tiles)
        var slot = u % Int(tail_tiles)
        var split = u // Int(tail_tiles)
        tile = Int(dp_tiles) + slot
        piece = split * Int(tail_tiles) + slot
        k_start = split * Int(k_chunk)
        k_stop = min(depth, k_start + Int(k_chunk))
    var coords = _tile_coords(tile, ceildiv(rows, bm), ceildiv(cols, bn))
    var batch = coords[0]
    var a_base = batch * rows * depth
    var b_base = batch * depth * cols
    var c_base = batch * rows * cols
    var row0 = coords[1] * bm
    var col0 = coords[2] * bn
    var tid = thread_idx.x
    var warp = tid // 32
    var lane = tid % 32
    # Lane bits b4..b0 pick its rows from (b0, b1, b4) and columns from
    # (b2, b3). Each quarter-warp then reads 4 A runs and 2 B runs, shared
    # pairwise with another quarter-warp, which merges their wavefronts.
    var lane_r = (lane & 3) | ((lane >> 2) & 4)
    var lane_c = (lane >> 2) & 3
    var a_off = (warp // (bn // _WARP_N)) * _WARP_M + lane_r * 4
    var b_off = (warp % (bn // _WARP_N)) * _WARP_N + lane_c * 4

    # Dynamic shared memory: the large tile's four stages exceed the 48 KiB
    # static limit. B's stages follow A's.
    var As = external_memory[
        Float32,
        address_space=AddressSpace.SHARED,
        alignment=16,
        name="micromojo_gemm_smem",
    ]()
    var Bs = As.unsafe_offset(stages * LoadA.SLICE)

    var tiles = ceildiv(k_stop - k_start, BK)
    # Whole output tile inside C: only the k extent needs bounds checks.
    var interior = row0 + bm <= rows and col0 + bn <= cols
    var load_a = LoadA.make(a, a_base, row0, rows, depth, k_start, tid)
    var load_b = LoadB.make(b, b_base, col0, cols, depth, k_start, tid)

    # Prologue: put stages - 1 slices in flight. Every step commits a group,
    # even an empty one, so `wait_group` counts stay uniform.
    comptime for s in range(stages - 1):
        if s < tiles:
            var k_left = k_stop - k_start - s * BK
            load_a.issue(As.unsafe_offset(s * LoadA.SLICE), k_left)
            load_b.issue(Bs.unsafe_offset(s * LoadB.SLICE), k_left)
        async_copy_commit_group()

    # Scalar accumulators: a 128-wide vector made ptxas permute registers
    # with ~100 MOVs at every loop back-edge.
    var acc = StaticTuple[Float32, TM * TN](fill=0)
    for t in range(tiles):
        async_copy_wait_group(Int32(stages - 2))
        # Slice t is visible to every thread, and every thread is done with
        # slice t - 1, whose stage the next issue reuses.
        barrier()
        var ahead = t + stages - 1
        var stage = ahead % stages
        var k_left = k_stop - k_start - ahead * BK
        var fast = interior and k_left >= BK
        var a_tile = As.unsafe_offset((t % stages) * LoadA.SLICE + a_off)
        var b_tile = Bs.unsafe_offset((t % stages) * LoadB.SLICE + b_off)
        # Fragments are double-buffered in registers. The next slice's copies
        # are issued after the first fragment loads and split across two k
        # steps, so they don't queue ahead of the loads the FMAs wait on.
        var frag = _load_frags[LoadA.STRIDE, LoadB.STRIDE](a_tile, b_tile, 0)
        comptime for kk in range(BK):
            var next = frag
            comptime if kk + 1 < BK:
                next = _load_frags[LoadA.STRIDE, LoadB.STRIDE](
                    a_tile, b_tile, kk + 1
                )
            comptime if kk == 0:
                if ahead < tiles:
                    var dst = As.unsafe_offset(stage * LoadA.SLICE)
                    if fast:
                        load_a.issue[False](dst, k_left)
                    else:
                        load_a.issue(dst, k_left)
            comptime if kk == 1:
                if ahead < tiles:
                    var dst = Bs.unsafe_offset(stage * LoadB.SLICE)
                    if fast:
                        load_b.issue[False](dst, k_left)
                    else:
                        load_b.issue(dst, k_left)
                async_copy_commit_group()
            comptime for i in range(TM):
                var av = frag.a[i]
                comptime for j in range(TN):
                    acc[i * TN + j] = av.fma(frag.b[j], acc[i * TN + j])
            frag = next

    if tail:
        # Dense partial tile; out-of-range entries are zero and ignored.
        var out = partial.unsafe_offset(piece * bm * bn)
        comptime for i in range(TM):
            var r = a_off + (i % 4) + (i // 4) * 32
            comptime for g in range(TN // 4):
                out.unsafe_offset(r * bn + b_off + g * 16).unsafe_store[
                    alignment=16
                ](
                    SIMD[DType.float32, 4](
                        acc[i * TN + g * 4],
                        acc[i * TN + g * 4 + 1],
                        acc[i * TN + g * 4 + 2],
                        acc[i * TN + g * 4 + 3],
                    )
                )
        return

    comptime for i in range(TM):
        var r = row0 + a_off + (i % 4) + (i // 4) * 32
        if r < rows:
            comptime for g in range(TN // 4):
                var col = col0 + b_off + g * 16
                var index = c_base + r * cols + col
                var value = SIMD[DType.float32, 4](
                    acc[i * TN + g * 4],
                    acc[i * TN + g * 4 + 1],
                    acc[i * TN + g * 4 + 2],
                    acc[i * TN + g * 4 + 3],
                ) * alpha
                comptime if vec:
                    if col < cols:
                        if beta != 0:
                            value += beta * c.unsafe_offset(index).unsafe_load[
                                width=4, alignment=16
                            ]()
                        c.unsafe_offset(index).unsafe_store[alignment=16](value)
                else:
                    comptime for q in range(4):
                        if col + q < cols:
                            var v = value[q]
                            if beta != 0:
                                v += beta * c[unsafe_offset=index + q]
                            c[unsafe_offset=index + q] = v


# A k split is at least this deep, so its pipeline amortizes its prologue.
comptime _MIN_SPLIT_DEPTH = 256


def _tail_sum_kernel[
    bm: Int, bn: Int, vec: Bool
](
    partial: ImmPointer[Float32, ImmUntrackedOrigin],
    c: MutPointer[Float32, MutUntrackedOrigin],
    m: Int64,
    n: Int64,
    dp_tiles: Int64,
    tail_tiles: Int64,
    splits: Int64,
    alpha: Float32,
    beta: Float32,
):
    """Sum the k-split partials of the tail tiles into `c`, in split order.

    Each thread owns 4 consecutive columns of a tile row; with `vec` (n a
    multiple of 4) they are read and written as float4."""
    var e = global_idx.x * 4
    if e >= Int(tail_tiles) * bm * bn:
        return
    var rows = Int(m)
    var cols = Int(n)
    var slot = e // (bm * bn)
    var local = e % (bm * bn)
    var coords = _tile_coords(
        Int(dp_tiles) + slot, ceildiv(rows, bm), ceildiv(cols, bn)
    )
    var r = coords[1] * bm + local // bn
    var col = coords[2] * bn + local % bn
    if r >= rows or col >= cols:
        return
    var total = SIMD[DType.float32, 4](0)
    for s in range(Int(splits)):
        total += partial.unsafe_offset(
            (s * Int(tail_tiles) + slot) * bm * bn + local
        ).unsafe_load[width=4, alignment=16]()
    var index = coords[0] * rows * cols + r * cols + col
    var value = alpha * total
    comptime if vec:
        if beta != 0:
            value += beta * c.unsafe_offset(index).unsafe_load[
                width=4, alignment=16
            ]()
        c.unsafe_offset(index).unsafe_store[alignment=16](value)
    else:
        comptime for q in range(4):
            if col + q < cols:
                var v = value[q]
                if beta != 0:
                    v += beta * c[unsafe_offset=index + q]
                c[unsafe_offset=index + q] = v


def _tail_splits(tiles: Int, slots: Int, k: Int) -> Int:
    """Pick how many k splits the last partial wave of tiles gets.

    Whole waves run unsplit. The `tail` tiles left over would otherwise leave
    most slots idle in the final wave, so they are cut into `s` k pieces,
    minimizing the waves they take (in units of a full-depth wave) plus a
    small charge for writing and re-reading the partials.
    """
    var tail = tiles % slots
    if tail == 0:
        return 1
    var best = 1
    var best_cost = 1.0
    for s in range(2, max(1, k // _MIN_SPLIT_DEPTH) + 1):
        var waves = ceildiv(tail * s, slots)
        var cost = Float64(waves) / Float64(s) + 0.05 * Float64(waves)
        if cost < best_cost:
            best = s
            best_cost = cost
    return best


# Large tiles once they fill this many waves; below that the small tile's
# finer granularity loses less to partially filled waves.
comptime _LARGE_MIN_WAVES = 2


# One 4x4 register tile per thread, with a single static shared slice.
# No warp-size assumptions, asynchronous copies or dynamic shared memory.
comptime _TILE = 32
comptime _SIDE = _TILE // 4


def _tiled_gemm[transpose_a: Bool, transpose_b: Bool](
    a: ImmPointer[Float32, ImmUntrackedOrigin],
    b: ImmPointer[Float32, ImmUntrackedOrigin],
    c: MutPointer[Float32, MutUntrackedOrigin],
    m: Int64,
    n: Int64,
    k: Int64,
    alpha: Float32,
    beta: Float32,
):
    var batch, tile_m, tile_n = _tile_coords(
        block_idx.x, ceildiv(Int(m), _TILE), ceildiv(Int(n), _TILE)
    )
    _multiply_tile[transpose_a, transpose_b](
        a, b, c, batch * Int(m * k), batch * Int(k * n), batch * Int(m * n),
        Int(m), Int(n), Int(k), tile_m, tile_n, alpha, beta,
    )


@always_inline
def _multiply_tile[transpose_a: Bool, transpose_b: Bool](
    a: ImmPointer[Float32, ImmUntrackedOrigin],
    b: ImmPointer[Float32, ImmUntrackedOrigin],
    c: MutPointer[Float32, _],
    base_a: Int, base_b: Int, base_c: Int,
    rows: Int, cols: Int, depth: Int, tile_m: Int, tile_n: Int,
    alpha: Float32, beta: Float32,
):
    comptime threads = _SIDE * _SIDE
    comptime LoadA = _Loader[not transpose_a, False, _TILE, threads]
    comptime LoadB = _Loader[transpose_b, False, _TILE, threads]
    var tid = thread_idx.x
    var row = tile_m * _TILE
    var col = tile_n * _TILE
    var load_a = LoadA.make(a, base_a, row, rows, depth, 0, tid)
    var load_b = LoadB.make(b, base_b, col, cols, depth, 0, tid)
    var sa = stack_allocation[
        LoadA.SLICE, Float32, address_space=AddressSpace.SHARED, alignment=16
    ]()
    var sb = stack_allocation[
        LoadB.SLICE, Float32, address_space=AddressSpace.SHARED, alignment=16
    ]()
    var local_row = tid // _SIDE * 4
    var local_col = tid % _SIDE * 4
    comptime Vec = SIMD[.float32, 4]
    var acc = StaticTuple[Vec, 4](fill=Vec(0))
    for start in range(0, depth, BK):
        load_a.issue[pipelined=False](sa, depth - start)
        load_b.issue[pipelined=False](sb, depth - start)
        barrier()
        comptime for kk in range(BK):
            var av = _ld4(sa, kk * LoadA.STRIDE + local_row)
            var bv = _ld4(sb, kk * LoadB.STRIDE + local_col)
            comptime for i in range(4):
                acc[i] = Vec(av[i]).fma(bv, acc[i])
        barrier()

    comptime for i in range(4):
        var y = row + local_row + i
        comptime for j in range(4):
            var x = col + local_col + j
            if y < rows and x < cols:
                var index = base_c + y * cols + x
                var value = alpha * acc[i][j]
                if beta != 0:
                    value += beta * c[unsafe_offset=index]
                c[unsafe_offset=index] = value


@always_inline
def _group[weight_grad: Bool](
    offsets: ImmPointer[Int32, _], e: Int, width: Int, n: Int, total: Int,
) -> Tuple[Int, Int, Int, Int, Int]:
    """A/B/C bases, M and K. The packed axis becomes K for Xᵀ @ dY."""
    # SAFETY: the schedule visits one range per adjacent pair of offsets.
    var start = Int(offsets[unsafe_offset=e])
    var end = Int(offsets[unsafe_offset=e + 1])
    if start < 0 or end > total or end <= start:
        return 0, 0, 0, 0, 0
    comptime if weight_grad:
        return start * width, start * n, e * width * n, width, end - start
    else:
        return start * width, e * width * n, start * n, end - start, width


def _grouped_kernel[ta: Bool, tb: Bool](
    a: ImmPointer[Float32, ImmUntrackedOrigin],
    b: ImmPointer[Float32, ImmUntrackedOrigin],
    c: MutPointer[Float32, MutUntrackedOrigin],
    offsets: ImmPointer[Int32, ImmUntrackedOrigin],
    total: Int64, width: Int64, n: Int64, row_tiles: Int64,
):
    var cols = Int(n)
    var tiles_n = ceildiv(cols, _TILE)
    var strip = block_idx.x // tiles_n
    var e = strip // Int(row_tiles)
    var x, y, z, m, k = _group[ta](offsets, e, Int(width), cols, Int(total))
    # Each expert gets its share of blocks. Busy experts loop over extra tiles.
    for tile in range(strip % Int(row_tiles), ceildiv(m, _TILE), Int(row_tiles)):
        _multiply_tile[ta, tb](a, b, c, x, y, z, m, cols, k, tile, block_idx.x % tiles_n, 1, 0)


def grouped_gemm[ta: Bool, tb: Bool](
    device: Device, a: DeviceBuffer[.float32], b: DeviceBuffer[.float32],
    c: DeviceBuffer[.float32], offsets: DeviceBuffer[.int32],
    groups: Int, total: Int, width: Int, n: Int,
) raises:
    """Multiply packed ranges. For dW the caller zeroes C for empty groups."""
    if total == 0:
        return
    if device.is_gpu:
        comptime if has_accelerator():
            var rows = width if ta else ceildiv(total, groups)
            var tiles = ceildiv(rows, _TILE)
            device.ctx[].enqueue_function[_grouped_kernel[ta, tb]](
                a, b, c, offsets, Int64(total), Int64(width), Int64(n), Int64(tiles),
                grid_dim=groups * tiles * ceildiv(n, _TILE), block_dim=_SIDE * _SIDE,
            )
        else:
            raise Error("grouped GEMM requires an accelerator")
        return
    for e in range(groups):
        var x, y, z, m, k = _group[ta](ptr(offsets), e, width, n, total)
        if m:
            # SAFETY: _group bounds the row span, and each weight has width * n elements.
            cpu_gemm[ta, tb](
                device, ptr(a).unsafe_offset(x), ptr(b).unsafe_offset(y), ptr(c).unsafe_offset(z), m, n, k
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

    The portable schedule uses one block per tile. The NVIDIA pipeline can
    split a partial final wave across blocks and sum in a fixed order.
    """
    # Keep the NVVM kernel and its dynamic shared-memory opt-in out of
    # other targets at compile time.
    comptime if not default_accelerator().is_nvidia_gpu():
        ctx.enqueue_function[_tiled_gemm[transpose_a, transpose_b]](
            a, b, c, Int64(m), Int64(n), Int64(k), alpha, beta,
            grid_dim=ceildiv(m, _TILE) * ceildiv(n, _TILE) * batches,
            block_dim=_SIDE * _SIDE,
        )
    else:
        var sms = ctx.get_attribute(DeviceAttribute.MULTIPROCESSOR_COUNT)
        var large = ceildiv(m, 256) * ceildiv(n, 128) * batches >= (
            _LARGE_MIN_WAVES * sms
        )
        if m % 4 == 0 and n % 4 == 0 and k % 4 == 0:
            if large:
                _launch[transpose_a, transpose_b, True, 256, 128, 4, 1](
                    ctx, a, b, c, m, n, k, batches, alpha, beta, sms
                )
            else:
                _launch[transpose_a, transpose_b, True, 128, 128, 4, 2](
                    ctx, a, b, c, m, n, k, batches, alpha, beta, sms
                )
        else:
            _launch[transpose_a, transpose_b, False, 128, 128, 4, 2](
                ctx, a, b, c, m, n, k, batches, alpha, beta, sms
            )


def _launch[
    transpose_a: Bool,
    transpose_b: Bool,
    vec: Bool,
    bm: Int,
    bn: Int,
    stages: Int,
    blocks_per_sm: Int,
](
    ctx: DeviceContext,
    a: DeviceBuffer[DType.float32],
    b: DeviceBuffer[DType.float32],
    c: DeviceBuffer[DType.float32],
    m: Int,
    n: Int,
    k: Int,
    batches: Int,
    alpha: Float32,
    beta: Float32,
    sms: Int,
) raises:
    comptime kernel = _gemm_kernel[
        transpose_a, transpose_b, vec, bm, bn, stages
    ]
    comptime smem = stages * BK * ((bm + 4) + (bn + 4)) * 4
    var tiles = ceildiv(m, bm) * ceildiv(n, bn) * batches
    var slots = blocks_per_sm * sms
    var splits = _tail_splits(tiles, slots, k)
    var k_chunk = ceildiv(ceildiv(k, splits), BK) * BK
    splits = ceildiv(k, k_chunk)
    var tail_tiles = tiles % slots if splits > 1 else 0
    var dp_tiles = tiles - tail_tiles
    var partial = ctx.enqueue_create_buffer[DType.float32](
        max(1, splits * tail_tiles * bm * bn)
    )
    ctx.enqueue_function[kernel](
        a,
        b,
        c,
        partial,
        Int64(m),
        Int64(n),
        Int64(k),
        alpha,
        beta,
        Int64(dp_tiles),
        Int64(max(1, tail_tiles)),
        Int64(k_chunk),
        grid_dim=dp_tiles + tail_tiles * splits,
        block_dim=_threads[bm, bn](),
        shared_mem_bytes=smem,
        func_attribute=FuncAttribute.MAX_DYNAMIC_SHARED_SIZE_BYTES(
            UInt32(smem)
        ),
    )
    if tail_tiles > 0:
        var size = tail_tiles * bm * bn // 4
        ctx.enqueue_function[_tail_sum_kernel[bm, bn, vec]](
            partial,
            c,
            Int64(m),
            Int64(n),
            Int64(dp_tiles),
            Int64(tail_tiles),
            Int64(splits),
            alpha,
            beta,
            grid_dim=ceildiv(size, 256),
            block_dim=256,
        )
    _ = partial^


def _transpose_into(
    device: Device, src: ImmPointer[Float32, _], dst: MutPointer[Float32, _], rows: Int, cols: Int,
) raises:
    """Use MAX's SIMD transpose tile, with scalar cleanup of either dimension."""
    comptime w = max(8, simd_width_of[DType.float32]())
    var span = max(rows, 1) if rows * cols <= 1 << 16 else 64

    def stripe(t: Int) {imm}:
        def work[x: Int, y: Int](col: Int, row: Int) {imm}:
            _process_tile[x, y, .float32](col, row, cols, rows, dst, src)

        tile[[w, 1], [w, 1]](0, t * span, cols, min((t + 1) * span, rows), work)

    device._parallel(stripe, ceildiv(rows, span))


def _max_one[tb: Bool, target: StaticString = "cpu"](
    a: ImmPointer[Float32, _], b: ImmPointer[Float32, _], c: MutPointer[Float32, _],
    m: Int, n: Int, k: Int, ctx: Optional[DeviceContext] = None,
) raises:
    var x = TileTensor(a, row_major(Int64(m), Int64(k))).as_imm()
    var y = TileTensor(b, row_major(Int64(n if tb else k), Int64(k if tb else n))).as_imm()
    var z = TileTensor(c, row_major(Int64(m), Int64(n)))
    matmul[target=target, transpose_b=tb](z, x, y, ctx)


def _panels[ta: Bool, tb: Bool, pack_a: Bool = False](
    device: Device, a: ImmPointer[Float32, _], b: ImmPointer[Float32, _], c: MutPointer[Float32, _],
    m: Int, n: Int, k: Int,
) raises:
    """Reuse 8 KiB of B across rows. For large AᵀB also pack A across columns."""
    comptime V = SIMD[.float32, 16]
    comptime unroll = 1 if ta and not pack_a else 4
    var scale = 2 if min(m, n) >= 1024 else 1
    var mb, nb = 96 * scale, 128 if pack_a and n >= 1536 else 32 * scale
    var across = ceildiv(n, nb)

    def task(t: Int) {imm}:
        var ii, jj = t // across * mb, t % across * nb
        var tmp = stack_allocation[16 * 128, Float32, alignment=64]()
        var left = stack_allocation[192 * 128, Float32, alignment=64]()
        for p in range(0, k, 128):
            comptime if pack_a:
                var src = a.unsafe_offset(p * m + ii)
                for i in range(0, 128, 8):
                    for j in range(0, min(m - ii, mb), 8):
                        _process_tile[8, 8, .float32](j, i, m, 128, left, src)
            for j in range(jj, min(n, jj + nb), 16):
                comptime if tb:
                    var src = b.unsafe_offset(j * k + p)
                    for i in range(0, 128, 8):
                        comptime for y in range(0, 16, 8):
                            _process_tile[8, 8, .float32](i, y, k, 16, tmp, src)
                else:
                    for i in range(128):
                        var v = b.unsafe_offset((p + i) * n + j).unsafe_load[width=16]()
                        tmp.unsafe_offset(i * 16).unsafe_store[alignment=64](v)

                def work[h: Int](r: Int) {imm}:
                    var acc = StaticTuple[V, h](fill=V(0))
                    if p:
                        comptime for u in range(h):
                            acc[u] = c.unsafe_offset((r + u) * n + j).unsafe_load[width=16]()
                    for inner in range(0, 128, unroll):
                        comptime for s in range(unroll):
                            var i = inner + s
                            var row = tmp.unsafe_offset(i * 16).unsafe_load[width=16, alignment=64]()
                            comptime for u in range(h):
                                var off = (p + i) * m + r + u if ta else (r + u) * k + p + i
                                var x = left[unsafe_offset=(r + u - ii) * 128 + i] if pack_a else a[unsafe_offset=off]
                                acc[u] = row.fma(V(x), acc[u])
                    comptime for u in range(h):
                        c.unsafe_offset((r + u) * n + j).unsafe_store(acc[u])

                tile[[6, 1]](ii, min(m, ii + mb), work)

    device._parallel(task, ceildiv(m, mb) * across)


def _outer[single: Bool](
    device: Device, a: ImmPointer[Float32, _], b: ImmPointer[Float32, _], c: MutPointer[Float32, _],
    m: Int, n: Int, k: Int,
) raises:
    """AᵀB for tall A. With one output row the left operand is just a vector."""
    comptime w = simd_width_of[DType.float32]()
    var stride = 128 if single and n * k >= 1 << 19 else n
    var rows = 4 if m < 64 else 12

    def stripe(t: Int) {imm}:
        def work[width: Int, height: Int](col: Int, row: Int) {imm}:
            comptime Vec = SIMD[.float32, width]
            var acc = StaticTuple[Vec, height](fill=Vec(0))
            for p in range(k):
                var v = b.unsafe_offset(p * n + col).unsafe_load[width=width]()
                comptime for j in range(height):
                    acc[j] = v.fma(Vec(a[unsafe_offset=p * m + row + j]), acc[j])
            comptime for j in range(height):
                c.unsafe_offset((row + j) * n + col).unsafe_store(acc[j])

        comptime if single:
            tile[[8 * w, w, 1], [1]](t * stride, 0, min(n, (t + 1) * stride), 1, work)
        else:
            tile[[2 * w, w, 2, 1], [6, 4, 1]](0, t * rows, n, min(m, (t + 1) * rows), work)

    device._parallel(stripe, ceildiv(n, stride) if single else ceildiv(m, rows))


def cpu_gemm[transpose_a: Bool, transpose_b: Bool](
    device: Device, a: ImmPointer[Float32, _], b: ImmPointer[Float32, _], c: MutPointer[Float32, _],
    m: Int, n: Int, k: Int, batches: Int = 1,
) raises:
    """Compute `c = op(a) @ op(b)` with MAX's matmul or a direct VJP tile."""
    comptime if simd_width_of[DType.float32]() < 8:
        # Keep a single query on the library GEMM path, including a batch of one.
        if m == 1 and 16384 <= n * k < 1 << 22:
            var x = TileTensor(a, row_major(batches, 1, k))
            var y = TileTensor(b, row_major(batches, n if transpose_b else k, k if transpose_b else n))
            var z = TileTensor(c, row_major(batches, 1, n))
            batched_matmul[transpose_b=transpose_b](z, x.as_imm(), y.as_imm())
            return
    comptime if not transpose_b:
        if batches == m == 1 and n and k:
            return _outer[True](device, a, b, c, 1, n, k)
    comptime if simd_width_of[DType.float32]() == 8:
        if batches == 1 and min(m, n) >= 64 and k % 128 == 0 and n % 16 == 0 and k:
            # Large panels need enough workers to reuse the packed tiles.
            if m * n < 1 << 20 or parallelism_level() >= 8:
                if transpose_a and m % 8 == 0 and min(m, n) >= 1024:
                    return _panels[True, transpose_b, True](device, a, b, c, m, n, k)
                return _panels[transpose_a, transpose_b](device, a, b, c, m, n, k)
    comptime if transpose_a and not transpose_b:
        # A long reduction, or small cache-resident work with wide vectors.
        comptime wide = simd_width_of[DType.float32]() >= 8
        if batches == 1 and (
            (k >= 2048 and m * n <= 32768) or (wide and 1 << 18 <= m * n * k <= 1 << 25)
        ):
            return _outer[False](device, a, b, c, m, n, k)
    # MAX accepts a transposed right operand. For a transposed left operand
    # the tile loop initializes every scratch element before the multiply.
    var scratch = List[Float32](unsafe_uninit_length=m * k if transpose_a else 0)
    for batch in range(batches):
        var a_ptr = a.unsafe_offset(batch * m * k)
        var b_ptr = b.unsafe_offset(batch * k * n)
        var c_ptr = c.unsafe_offset(batch * m * n)
        comptime if transpose_a:
            _transpose_into(device, a_ptr, scratch.unsafe_ptr(), k, m)
            _max_one[transpose_b](scratch.unsafe_ptr(), b_ptr, c_ptr, m, n, k)
        else:
            _max_one[transpose_b](a_ptr, b_ptr, c_ptr, m, n, k)
    _ = scratch^


def gemm[
    transpose_a: Bool, transpose_b: Bool
](
    device: Device,
    a: DeviceBuffer[DType.float32],
    b: DeviceBuffer[DType.float32],
    c: DeviceBuffer[DType.float32],
    m: Int,
    n: Int,
    k: Int,
    batches: Int = 1,
) raises:
    """`c = op(a) @ op(b)` on `device`: our SGEMM on GPU, MAX's matmul on CPU."""
    if m * n * batches == 0:
        return
    if device.is_gpu:
        comptime if has_accelerator():
            gpu_gemm[transpose_a, transpose_b](device.ctx[], a, b, c, m, n, k, batches)
        return
    cpu_gemm[transpose_a, transpose_b](device, ptr(a), ptr(b), ptr(c), m, n, k, batches)
