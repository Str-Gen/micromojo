"""FP32 GEMM backends: register-blocked GPU kernels and MAX's CPU matmul.

Compute C = op(A) @ op(B) for row-major batches. A transposed operand
has its two stored dimensions exchanged. MAX may select a platform library.
"""

from std.math import align_up, ceildiv
from std.algorithm import tile
from std.sys import simd_width_of
from std.sys.compile import optimization_level
from std.runtime import parallelism_level
from max.gpu.host.info import default_accelerator
from std.memory import ArcPointer, stack_allocation
from std.utils import StaticTuple
from max.gpu import MAX_THREADS_PER_BLOCK_METADATA, block_idx, global_idx, thread_idx
from max.gpu.memory import AddressSpace, async_copy, async_copy_commit_group, async_copy_wait_group
from max.gpu.sync import barrier
from max.gpu.primitives import warp
from max.gpu.host import DeviceAttribute, DeviceBuffer, DeviceContext
from layout import Coord, TileTensor, row_major
from .device import Device, _ada, _large_ampere, _load, _merge, _store, gpu_target_available, ptr
from ._mma import _BLOCK, _PACK, _pack_pair, _row_kernel
from linalg.bmm import batched_matmul
from linalg.gemv import gevm_kernel
from linalg.matmul import matmul
from linalg.transpose import _process_tile

comptime _Buffer = DeviceBuffer[.float32]
comptime _Read = ImmPointer[Float32, ImmUntrackedOrigin]
comptime _Write = MutPointer[Float32, MutUntrackedOrigin]
comptime _SharedPtr = MutPointer[Float32, MutUntrackedOrigin, address_space=AddressSpace.shared]
comptime _Vec = SIMD[.float32, 4]

# The tile parameter is its column count. Two warps cover 32×64
# with 4×8 outputs per lane, four cover 64×128 with 8×8.
comptime BK = 8
comptime _TILE = 32
comptime _height[size: Int] = 32 if size == 64 else size
# Both teams in a 32² block can keep three 16-deep slices in flight.
# Tail splits and the vector dispatcher must use the same granularity.
comptime _depth[size: Int, vec: Bool] = 16 if (
    (size >= 64 and vec)
    or ((size == _TILE or (size == 16 and not vec)) and default_accelerator()._is_sm_8x_or_newer())
) else BK
comptime _threads[size: Int, vec: Bool, ta: Bool, wide: Bool = False, height: Int = _height[size]] = (
    (128 if vec or ta or default_accelerator()._is_sm_8x_or_newer() else 64)
    if size <= _TILE else (128 if wide else 2 * height)
)


@inline(.always)
def _load_frags[edge: Int, span: Int](
    a: _SharedPtr, b: _SharedPtr, offset: Int,
) -> Tuple[SIMD[.float32, edge], SIMD[.float32, span]]:
    """One K step of a lane's operands."""
    var left, right = SIMD[.float32, edge](0), SIMD[.float32, span](0)
    comptime for i in range(edge // 4):
        left = left.insert[offset=i * 4](_load[4, True](a.unsafe_offset(offset), i, 32, 0))
    comptime for i in range(span // 4):
        right = right.insert[offset=i * 4](_load[4, True](b.unsafe_offset(offset), i, 16, 0))
    return left, right


@inline(.always)
def _tile_coords(tile: Int, tiles_m: Int, tiles_n: Int) -> Tuple[Int, Int, Int]:
    """Visit columns within a strip of tile rows to share A and B panels in L2."""
    comptime strip = 16
    var batch, t = divmod(tile, tiles_m * tiles_n)
    var group, within = divmod(t, strip * tiles_n)
    var first = group * strip
    var height = min(tiles_m - first, strip)
    return (batch, first + within % height, within // height)


@inline(.always)
def _store4[vec: Bool](c: _Write, index: Int, col: Int, remaining: Int, var value: _Vec, beta: Float32, prior: _Write):
    """The vector variant has four valid columns. Mask the last scalar group."""
    var dst = c.unsafe_offset(index)
    if beta != 0:
        value += beta * _load[4, vec](prior.unsafe_offset(index), 0, remaining, 0)
    elif prior != c:
        value += _load[4, vec](prior.unsafe_offset(col), 0, remaining, 0)
    comptime if vec:
        dst.unsafe_store[alignment=16](value)
    else:
        _store[4](dst, 0, remaining, 0, value)


def _outer_kernel(
    a: _Read, b: _Read, c: _Write, m: Int64, n: Int64, k: Int64, alpha: Float32, beta: Float32, prior: _Write,
):
    """Reduce XᵀY in 8×8 tiles. Both operands have contiguous rows along the output axes."""
    var rows, cols, depth = Int(m), Int(n), Int(k)
    var batch, tile = divmod(block_idx.x, rows * cols // 64)
    var i, j = divmod(tile, cols // 8)
    var group, lane = divmod(thread_idx.x, 4)
    var r, col = 8 * i + 4 * (lane // 2), 8 * j + 4 * (lane % 2)
    var acc = StaticTuple[_Vec, 4](fill=0)
    # Four lanes form an outer product of two 8-element spans. A single
    # block owns the output tile, including the final uneven K slice.
    for t in range(group, depth, 128):
        var x = _load[4, True](a, batch * depth + t, rows, r)
        var y = _load[4, True](b, batch * depth + t, cols, col)
        comptime for p in range(4):
            acc[p] = y.fma(_Vec(x[p]), acc[p])
    # Reduce within each warp first. Each of the 16 output vectors
    # then needs one lane and one read from each warp, with one barrier
    # for the whole tile. The per-warp layout keeps stores contiguous.
    var sums = stack_allocation[16 * 64, Float32, address_space=.shared, alignment=16]()
    var wid, local = divmod(thread_idx.x, 32)
    comptime for p in range(4):
        var sum = _Vec(0)
        comptime for q in range(4):
            sum[q] = warp.lane_group_sum[num_lanes=8, stride=4](acc[p][q])
        if local < 4:
            sums.unsafe_offset(wid * 64 + p * 16 + lane * 4).unsafe_store[alignment=16](sum)
    barrier()
    if thread_idx.x < 16:
        var value = _Vec(0)
        comptime for w in range(16):
            value += sums.unsafe_offset(w * 64 + thread_idx.x * 4).unsafe_load[width=4, alignment=16]()
        var index = (batch * rows + r + group) * cols + col
        _store4[True](c, index, col, 4, value * alpha, beta, prior)


@__llvm_metadata(MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(_threads[size, vec, transpose_a, wide, height])))
def _gemm_kernel[transpose_a: Bool, transpose_b: Bool, vec: Bool, size: Int, wide: Bool, height: Int, bounded: Bool](
    a: _Read, b: _Read, c: _Write, partial: _Write,
    m: Int64, n: Int64, k: Int64, alpha: Float32, beta: Float32, prior: _Write,
    dp_tiles: Int64, tail_tiles: Int64, k_chunk: Int64,
):
    """One block per output tile, or per (tail tile, k split).

    Blocks below `dp_tiles` compute whole tiles and write `c`. The rest split
    the last `tail_tiles` tiles along k into `k_chunk`-deep pieces and write
    dense height × size partials, reduced in a fixed order on the same stream.
    """
    var rows, cols, depth = Int(m), Int(n), Int(k)
    var tile = block_idx.x
    var k_start, k_stop = 0, depth
    # Rectangular panels never split K.
    var piece = -1 if height != size else tile - Int(dp_tiles)
    if piece >= 0:
        var split, slot = divmod(piece, Int(tail_tiles))
        tile = Int(dp_tiles) + slot
        k_start = split * Int(k_chunk)
        k_stop = min(depth, k_start + Int(k_chunk))
    var batch, tile_m, tile_n = _tile_coords(tile, ceildiv(rows, height), ceildiv(cols, size))
    var a_base, b_base, c_base = batch * rows * depth, batch * depth * cols, batch * rows * cols
    var row0, col0 = tile_m * height, tile_n * size
    _multiply_tile[transpose_a, transpose_b, vec, size, wide, height, bounded](
        a, b, c, partial, a_base, b_base, c_base, rows, cols, depth, row0, col0, k_start, k_stop, piece, alpha, beta, prior,
    )


@inline(.always)
def _multiply_tile[
    transpose_a: Bool, transpose_b: Bool, vec: Bool = False, size: Int = _TILE,
    wide: Bool = False, height: Int = _height[size], bounded: Bool = False,
](
    a: _Read, b: _Read, c: _Write, partial: _Write, a_base: Int, b_base: Int, c_base: Int,
    rows: Int, cols: Int, depth: Int, row0: Int, col0: Int, var k_start: Int, k_stop: Int,
    piece: Int, alpha: Float32, beta: Float32, prior: _Write,
):
    # Teams share small tiles, splitting K and merging within the block.
    comptime step = _depth[size, vec]
    comptime small = size <= _TILE
    # An incomplete row panel can keep the vector loads of B.
    # The 8×16 register tile still requires full rows for contiguous A.
    comptime tail_rows = (
        (default_accelerator()._is_sm_120x() or _ada() or _large_ampere())
        and not transpose_a and not wide and (size == 128 or bounded)
    )
    comptime tail_depth = bounded and transpose_a and not transpose_b
    comptime edge = 8 if size == 128 else 4
    comptime pipelined = default_accelerator()._is_sm_8x_or_newer()
    # The wide schedule doubles the thread tile from 8×8 to 8×16.
    # Four warps then cover the same 128² outputs as eight warps.
    comptime assert not wide or (vec and size == 128 and not transpose_b)
    comptime cols_per_lane = 16 if wide else (4 if small else 8)
    comptime threads = height * size // (edge * cols_per_lane)
    comptime groups = _threads[size, vec, transpose_a, wide, height] // threads
    comptime assert groups >= 1
    # Eight teams of scalar loads need a shorter ring to fit in 48 KiB.
    comptime double = size == 128 or (size == 16 and not vec) or (size == 64 and not transpose_a and not transpose_b)
    comptime stages = (2 if double else 3) if pipelined else 1
    var part, tid = divmod(thread_idx.x, threads)
    var tiles = ceildiv(k_stop - k_start, step * groups)
    k_start += part * tiles * step
    var warp, lane = divmod(tid, 32)
    # Lanes in each pair share B. Adjacent pairs share A.
    var lane_r, lane_c = lane % 2 + lane // 8 * 2, lane // 2 % 4
    comptime warp_cols = 64 if wide else 32
    var a_off = tid // (size // 4) * 4 if small else warp // (size // warp_cols) * (8 * edge) + lane_r * 4
    var b_off = tid % (size // 4) * 4 if small else warp % (size // warp_cols) * warp_cols + lane_c * 4

    # Shift successive K rows to spread stores across shared banks.
    comptime pitch = size + (4 if step == 16 and (small or not transpose_a) else 8)
    comptime slice_size = step * pitch
    comptime plane = stages * slice_size
    var shared = stack_allocation[2 * groups * plane, Float32, address_space=.shared, alignment=16]()
    var As, Bs = shared.unsafe_offset(part * plane), shared.unsafe_offset((part + groups) * plane)
    var x0 = a.unsafe_offset(a_base + (k_start * rows + row0 if transpose_a else row0 * depth + k_start))
    var y0 = b.unsafe_offset(b_base + (col0 * depth + k_start if transpose_b else k_start * cols + col0))

    def issue[left: Bool](tile: Int, stage: Int) {mut x0, mut y0, imm}:
        # Both inputs land in K-major shared slices. Transpose scalar copies
        # when K is contiguous. Otherwise a lane can load four neighbors.
        comptime along_k = not transpose_a if left else transpose_b
        comptime width = 4 if vec and not along_k else 1
        comptime lanes = (height if left else size) // width
        var start, extent = (row0, rows) if left else (col0, cols)
        var row_step, k_step = (depth, 1) if along_k else (1, extent)
        var src = (x0 if left else y0).unsafe_address_space_cast[AddressSpace.global]()
        var dst = (As if left else Bs).unsafe_offset(stage)
        comptime if left:
            x0 = x0.unsafe_offset(step * k_step)
        else:
            y0 = y0.unsafe_offset(step * k_step)
        comptime for i in range(lanes * step // threads):
            var index = tid + i * threads
            var outer = index // step if along_k else index % lanes * width
            var inner = index % step if along_k else index // lanes
            var x = src.unsafe_offset(outer * row_step + inner * k_step)
            var y = dst.unsafe_offset(inner * pitch + outer)
            var fits = start + outer < extent
            # The last team of a 32² block can have one less K slice.
            # A bounded TN panel can also end inside the last K slice.
            var valid = fits or (along_k and not small and not (left and tail_rows))
            comptime if not vec or tail_depth:
                valid = fits and k_start + tile * step + inner < k_stop
            elif size == _TILE:
                valid = fits and k_start + tile * step < k_stop
            comptime if size == 64 and not tail_depth and not (left and tail_rows):
                comptime assert vec and pipelined
                async_copy[4 * width](x, y)
            elif pipelined:
                async_copy[4 * width, fill=Float32(0)](x, y, src_size=Int32(4 * width) if valid else Int32(0))
            else:
                y[] = x[] if valid else Float32(0)

    # Prologue: put stages - 1 slices in flight. Every step commits a group,
    # even an empty one, so `wait_group` counts stay uniform.
    comptime for s in range(stages - 1):
        if s < tiles:
            issue[True](s, s * slice_size)
            issue[False](s, s * slice_size)
        async_copy_commit_group()

    # Independent scalars keep the compiler from permuting a wide vector on each step.
    var acc = StaticTuple[Float32, edge * cols_per_lane](fill=0)
    var read, write = 0, plane - slice_size
    for t in range(tiles):
        comptime if pipelined:
            async_copy_wait_group(Int32(stages - 2))
        else:
            issue[True](t, 0)
            issue[False](t, 0)
        barrier()
        var ahead = t + stages - 1
        var a_tile = As.unsafe_offset(read + a_off)
        var b_tile = Bs.unsafe_offset(read + b_off)
        # Double-buffer the fragments. Start both copies after the first
        # K step so they don't queue ahead of its shared memory reads.
        var frag = _load_frags[edge, cols_per_lane](a_tile, b_tile, 0)
        comptime for kk in range(step):
            var next = frag
            comptime if kk + 1 < step:
                next = _load_frags[edge, cols_per_lane](a_tile, b_tile, (kk + 1) * pitch)
            comptime if pipelined and kk == 1:
                if ahead < tiles:
                    issue[True](ahead, write)
                    issue[False](ahead, write)
                async_copy_commit_group()
            comptime for i in range(edge):
                var av = frag[0][i]
                comptime for j in range(cols_per_lane):
                    acc[i * cols_per_lane + j] = av.fma(frag[1][j], acc[i * cols_per_lane + j])
            frag = next
        # Refill the slice this step just consumed.
        write, read = read, read + slice_size if read + slice_size < plane else 0
        comptime if not pipelined:
            barrier()

    # Write each extra team's four rows together. Adjacent lanes
    # exchange aligned vectors and all four rows share one barrier.
    var sums = stack_allocation[max(1, (groups - 1) * size * size), Float32, address_space=.shared, alignment=16]()
    comptime if groups > 1:
        comptime assert edge == cols_per_lane == 4
        if part:
            comptime for i in range(4):
                comptime p = i * 4
                var value = _Vec(acc[p], acc[p + 1], acc[p + 2], acc[p + 3])
                var at = (part - 1) * size * size + (i * threads + tid) * 4
                sums.unsafe_offset(at).unsafe_store[alignment=16](value)
        barrier()
        if part:
            return

    # The tail writes dense zero-padded partials. Other blocks apply
    # alpha and beta directly to the valid region of their output tile.
    comptime for i in range(edge):
        var r = a_off + i % 4 + (i // 4) * 32
        comptime for g in range(cols_per_lane // 4):
            var col = b_off + g * 16
            comptime p = i * cols_per_lane + g * 4
            var value = _Vec(acc[p], acc[p + 1], acc[p + 2], acc[p + 3])
            comptime for j in range(groups - 1):
                var at = j * size * size + (i * threads + tid) * 4
                value += sums.unsafe_offset(at).unsafe_load[width=4, alignment=16]()
            if piece >= 0:
                var index = (piece * height + r) * size + col
                partial.unsafe_offset(index).unsafe_store[alignment=16](value)
            elif ((size == 64 and not tail_depth) or col0 + col < cols) and (
                (size == 64 and not tail_rows and not tail_depth) or row0 + r < rows
            ):
                var index = c_base + (row0 + r) * cols + col0 + col
                _store4[vec](c, index, col0 + col, cols - col0 - col, value * alpha, beta, prior)


def _tail_splits(tiles: Int, slots: Int, k: Int, grain: Int) -> Int:
    """Split only the final wave. Charge each split for reading and writing its partials."""
    var tail = tiles % slots
    if tail == 0:
        return 1
    var best, best_cost = 1, 1.0
    for s in range(2, min(slots, k // grain) + 1):
        var waves = ceildiv(tail * s, slots)
        var cost = Float64(waves) / Float64(s) + 0.05 * Float64(waves)
        if cost < best_cost:
            best, best_cost = s, cost
    return best


@inline(.always)
def _group[weight_grad: Bool](
    offsets: ImmPointer[Int32, _], e: Int, width: Int, n: Int, total: Int,
) -> Tuple[Int, Int, Int, Int, Int]:
    """A/B/C bases, M and K. The packed axis becomes K for Xᵀ @ dY."""
    # SAFETY: the schedule visits one range per adjacent pair of offsets.
    var start, end = Int(offsets[unsafe_offset=e]), Int(offsets[unsafe_offset=e + 1])
    if start < 0 or end > total or end <= start:
        return 0, 0, 0, 0, 0
    comptime if weight_grad:
        return start * width, start * n, e * width * n, width, end - start
    else:
        return start * width, e * width * n, start * n, end - start, width


def _grouped_kernel[ta: Bool, tb: Bool](
    a: _Read, b: _Read, c: _Write,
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
        _multiply_tile[ta, tb](
            a, b, c, c, x, y, z, m, cols, k, tile * _TILE, (block_idx.x % tiles_n) * _TILE,
            0, k, -1, 1, 0, c,
        )
        barrier()  # Finish every shared read before a busy expert reuses the tile.


def grouped_gemm[ta: Bool, tb: Bool](
    device: Device, a: _Buffer, b: _Buffer, c: _Buffer, offsets: DeviceBuffer[.int32],
    groups: Int, total: Int, width: Int, n: Int,
) raises:
    """Multiply packed ranges. For dW the caller zeroes C for empty groups."""
    if total == 0:
        return
    if device.is_gpu:
        comptime if gpu_target_available():
            var rows = width if ta else ceildiv(total, groups)
            var tiles = ceildiv(rows, _TILE)
            device.gpu_context().enqueue_function[_grouped_kernel[ta, tb]](
                a, b, c, offsets, Int64(total), Int64(width), Int64(n), Int64(tiles),
                grid_dim=groups * tiles * ceildiv(n, _TILE), block_dim=_threads[_TILE, False, ta],
            )
            return
        raise Error("grouped GEMM requires an accelerator")
    for e in range(groups):
        var x, y, z, m, k = _group[ta](ptr(offsets), e, width, n, total)
        if m:
            # SAFETY: _group bounds the row span, and each weight has width * n elements.
            cpu_gemm[ta, tb](
                device, ptr(a).unsafe_offset(x), ptr(b).unsafe_offset(y), ptr(c).unsafe_offset(z), m, n, k
            )


def gpu_gemm[ta: Bool, tb: Bool](
    device: Device, a: _Buffer, b: _Buffer, c: _Buffer,
    m: Int, n: Int, k: Int, batches: Int = 1, alpha: Float32 = 1, var beta: Float32 = 0,
    bias: Optional[ArcPointer[_Buffer]] = None,
) raises -> Bool:
    """Return whether the kernel included the requested addend."""
    var ctx = device.gpu_context()
    # Ada and SM120 share the small output grids and the packing
    # threshold. They differ on wide tiles for transposed A below.
    comptime compact = default_accelerator()._is_sm_120x() or _ada()
    comptime large_ampere = _large_ampere()
    comptime if not ta and (large_ampere or compact):
        # Each panel sees the same K-contiguous input many times. Pack it
        # once so both loaders can issue 16-byte copies to shared memory.
        var workspace = k * (m + n if tb else m)
        if (batches == 1 and workspace <= device._state[].capacity and min(m, n) >= (2048 if compact else 1024)
            and 128 <= k <= min(m, n) and m % 128 == n % 128 == k % _PACK == 0):
            var left = _pack_pair[.float32](device, a, b, True, False, k, 0, m, m, 1, _PACK)
            comptime if tb:
                var right = _pack_pair[.float32](device, b, a, True, False, k, 0, n, n, 1, _PACK)
                return gpu_gemm[True, False](device, left[], right[], c, m, n, k, 1, alpha, beta, bias)
            else:
                return gpu_gemm[True, False](device, left[], b, c, m, n, k, 1, alpha, beta, bias)
    # Without a separate addend, beta scales C. With one, read a full
    # residual at the output index or broadcast a vector by column.
    var prior = ptr(c)
    if case .some(extra) = bias:
        if len(extra[]) != n and len(extra[]) != m * n * batches:
            raise Error("GEMM addend must cover one row or the whole output")
        prior = ptr(extra)
        beta = 1 if len(extra[]) > n else 0
    var sms = max(ctx.device().get_attribute(DeviceAttribute.MULTIPROCESSOR_COUNT), 1)
    comptime if not tb and default_accelerator()._is_sm_8x_or_newer():
        # A transposed single row also stores its K entries consecutively.
        # Leave long aligned vectors on MAX's full-warp schedule.
        var aligned_vector = m == 1 and n >= 128 and k > 512 and n % 32 == k % 32 == 0
        var outputs = m * n * batches
        if ((not ta or m == 1) and m <= 16 and n >= 4 and 128 <= k <= 2048
            and outputs <= min(8 * sms, 4096) and not aligned_vector):
            def small[team: Int]() raises {imm}:
                device.gpu_context().enqueue_function[_row_kernel[team]](
                    a, b, c, Int64(m), Int64(n), Int64(k), alpha, beta, prior,
                    grid_dim=(ceildiv(n, team), m, batches), block_dim=512,
                )

            if outputs <= 2 * sms or k >= 512:
                small[4]()
            else:
                small[8]()
            return Bool(bias)
    comptime if not tb:
        # MAX gives adjacent lanes adjacent outputs, with no tail masks.
        comptime lanes = DeviceContext[].default_device_info.warp_size
        if (m == batches == 1 and alpha == 1 and beta == 0 and min(n, k) >= 128
            and n % lanes == k % lanes == 0 and n * k <= Int(Int32.max)
            and ctx.device().get_attribute(DeviceAttribute.MAX_THREADS_PER_BLOCK) >= 1024):
            comptime kernel = gevm_kernel[.float32, .float32, .float32, tile_size=1024]
            ctx.enqueue_function[kernel](c, a, b, Int32(1), Int32(n), Int32(k), grid_dim=n // lanes, block_dim=1024)
            return False
    # MAX dispatches full-precision SIMD-group products on Metal. Its
    # general FP32 GPU entry point allows TF32 on other accelerators.
    comptime if default_accelerator().is_apple_gpu():
        # A long reduction with few outputs needs split K to fill the device.
        if (batches == 1 and alpha == 1 and beta == 0 and min(m, n) > 1
            and k and (k % 16 == 0 or min(m, n, k) >= _PACK)
            and (m * n > 1024 or k <= 1024)):
            if ta or k % 16:
                # The SIMD-group kernel reads contiguous K tiles. A left
                # transpose alone needs no copy of B when K already fits.
                var depth = align_up(k, _PACK)
                var pair = _pack_pair[.float32](device, a, b, ta, tb, m, n if depth != k else 0, k, depth, 1)
                if depth != k:
                    var right = ptr(pair).unsafe_offset(align_up(m, _BLOCK) * depth)
                    _max_one[True, "gpu"](ptr(pair), right, ptr(c), m, n, depth, ctx)
                else:
                    _max_one[tb, "gpu"](ptr(pair), ptr(b), ptr(c), m, n, k, ctx)
                _ = pair^
            else:
                _max_one[tb, "gpu"](ptr(a), ptr(b), ptr(c), m, n, k, ctx)
            return False
    comptime if ta and not tb and default_accelerator()._is_sm_8x_or_newer():
        # A warp per dot product would stride through both inputs. Use up to
        # two 8×8 blocks per SM, keeping short, wide products on the pipeline.
        var outputs = m * n * batches
        var max_depth = 4096 if outputs > 64 * sms else 2048
        if (m % 8 == n % 8 == 0 and 512 <= outputs <= 128 * sms
            and 128 <= k <= max_depth and (k > 256 or outputs <= 4096)):
            ctx.enqueue_function[_outer_kernel](
                a, b, c, Int64(m), Int64(n), Int64(k), alpha, beta, prior, grid_dim=outputs // 64, block_dim=512,
            )
            return Bool(bias)
    # A full output tile wastes most lanes on vector and very small products.
    if m * n * batches <= 4096 and k <= 2048 and (k >= 32 or min(m, n) <= 16):
        var pa, pb, pc = ptr(a), ptr(b), ptr(c)

        def dot[lanes: Int](index: Int, lane: Int) {var}:
            var batch, rc = divmod(index, m * n)
            var row, col = divmod(rc, n)
            var total = Float32(0)
            for t in range(lane, k, lanes):
                var x = pa[unsafe_offset=batch * m * k + (t * m + row if ta else row * k + t)]
                var y = pb[unsafe_offset=batch * k * n + (col * k + t if tb else t * n + col)]
                total += x * y
            comptime if lanes > 1:
                total = warp.sum(total)
            if lane == 0:
                var add = beta * prior[unsafe_offset=index] if beta != 0 else Float32(0)
                if beta == 0 and prior != pc:
                    add = prior[unsafe_offset=col]
                pc[unsafe_offset=index] = alpha * total + add

        device.rows(m * n * batches, k, dot)
        return Bool(bias)
    var tiles = ceildiv(m, _TILE) * ceildiv(n, _TILE) * batches

    def launch[vec: Bool, size: Int, wide: Bool = False, height: Int = _height[size], bounded: Bool = False]() raises {imm} -> Bool:
        comptime kernel = _gemm_kernel[ta, tb, vec, size, wide, height, bounded]
        comptime threads = _threads[size, vec, ta, wide, height]
        var blocks = ceildiv(m, height) * ceildiv(n, size) * batches
        # Split the last partial wave. Larger blocks use more registers per SM.
        comptime span = max(size, threads // 2)
        comptime one_per_sm = (size == 128 and not wide) or (
            default_accelerator()._is_sm_120x() and ta and not tb and size == height == 64
        )
        var slots = sms if one_per_sm else (256 // span) * sms
        # On SM120 the regular tile can keep a ragged reduction local
        # once at least half the SMs have their own output block.
        var short = k <= 256 and default_accelerator()._is_sm_8x_or_newer()
        var regular = vec or short or (compact and k <= 1024 and 2 * blocks > sms)
        var local = size == 16 or height != size or (size == _TILE and regular)
        var splits = 1 if local else _tail_splits(blocks, slots, k, 3 * span // 2)
        comptime step = _depth[size, vec]
        var k_chunk = max(step, ceildiv(ceildiv(k, splits), step) * step)
        splits = ceildiv(k, k_chunk)
        var tail_tiles = blocks % slots if splits > 1 else 0
        var dp_tiles = blocks - tail_tiles
        var scratch = device._storage[.float32](splits * tail_tiles * height * size) if tail_tiles else ArcPointer(c.copy())
        ref partial = scratch[]
        device.gpu_context().enqueue_function[kernel](
            a, b, c, partial, Int64(m), Int64(n), Int64(k), alpha, beta, prior,
            Int64(dp_tiles), Int64(max(1, tail_tiles)), Int64(k_chunk),
            grid_dim=dp_tiles + tail_tiles * splits,
            block_dim=threads,
        )
        if tail_tiles > 0:
            var groups = tail_tiles * height * size // 4
            var src, dst = ptr(partial), ptr(c)

            def reduce[lanes: Int](i: Int, lane: Int) {var}:
                var slot, local = divmod(i * 4, height * size)
                var batch, tile_m, tile_n = _tile_coords(dp_tiles + slot, ceildiv(m, height), ceildiv(n, size))
                var r, col = tile_m * height + local // size, tile_n * size + local % size
                if r >= m or col >= n:
                    return
                var total = _Vec(0)
                for s in range(lane, splits, lanes):
                    total += src.unsafe_offset((s * groups + i) * 4).unsafe_load[width=4, alignment=16]()
                comptime if lanes > 1:
                    comptime for j in range(4):
                        total[j] = warp.sum(total[j])
                if lane == 0:
                    _store4[vec](dst, (batch * m + r) * n + col, col, n - col, total * alpha, beta, prior)

            # Share long reductions across a warp when the tail leaves most SMs idle.
            if splits >= 16 and groups <= sms * 16:
                device.rows(groups, splits, reduce)
            else:
                def single[w: Int, al: Int = 1](start: Coord) {var}:
                    comptime for j in range(w):
                        reduce[1](Int(start[0]) + j, 0)
                device.launch(groups, single)
        _ = scratch^
        return Bool(bias)

    comptime if default_accelerator()._is_sm_8x_or_newer():
        comptime if ta and not tb and default_accelerator()._is_sm_120x():
            # Long weight gradients can amortize a split-K merge even
            # with few outputs. Reuse both input rows across larger tiles,
            # keeping at least 3/4 of a 64² grid or 7/8 of a 128² grid.
            # Count K elements per SM across the original 32² tiles.
            if k >= 1024 and m % 4 == n % 4 == 0 and (tiles <= sms or k % _depth[128, True]):
                var work = tiles * k
                if work >= 4608 * sms and 8 * m * n >= 7 * align_up(m, 128) * align_up(n, 128):
                    return launch[True, 128, bounded=True]()
                if tiles <= sms and work >= 640 * sms and 4 * m * n >= 3 * align_up(m, 64) * align_up(n, 64):
                    return launch[True, 64, height=64, bounded=True]()
        comptime if large_ampere:
            # In a weight gradient both operands have four contiguous
            # output features, even with an incomplete K slice.
            comptime if ta and not tb:
                # Only a complete 64² grid can split a long reduction.
                # Otherwise keep enough independent blocks to hide it.
                var full = m % 64 == n % 64 == 0
                var minimum = sms // 2 if k <= 768 else sms if full else 2 * sms
                if (64 <= k <= 2048 and k % _depth[_TILE, True] and m % 4 == n % 4 == 0
                    and minimum < tiles <= 24 * sms):
                    if k > 768 and full:
                        return launch[True, 64, height=64, bounded=True]()
                    return launch[True, _TILE, bounded=True]()
            var partial = not ta and m % 128 != 0
            # With transposed B, both inputs have contiguous K and
            # larger tiles amortize their scalar copies sooner.
            if partial and m >= 384 and n % 64 == 0 and k % _depth[64, True] == 0 and 768 <= k <= 2048:
                var squares = ceildiv(m, 64) * (n // 64) * batches
                if 2 * squares >= (1 if tb else 4) * sms:
                    return launch[True, 64, height=64, bounded=True]()
            # Keep complete 32×64 panels on short TN reductions
            # through four blocks per SM. A partial panel or a larger
            # grid can expose more parallel work with 32² tiles.
            var panels_fit = m % _height[64] == n % 64 == 0 and tiles <= 8 * sms
            var small_tiles = partial or (ta and not tb and k <= 512 and not panels_fit)
            if (sms < tiles <= (12 if small_tiles else 6) * sms and 32 <= k <= (1536 if partial else 1024)
                and k % _depth[_TILE, True] == m % (4 if ta else 1) == n % 4 == 0):
                return launch[True, _TILE]()
        comptime if compact and not ta and not tb:
            # Halving the rows fills a wave without a split-K reduction.
            # Keep long products on square tiles if two splits already fit.
            if m >= 64 and k >= 512 and k % _depth[128, True] == n % 128 == 0:
                var columns = (n // 128) * batches
                var halves = ceildiv(m, 64) * columns
                var squares = ceildiv(m, 128) * columns
                if (7 * sms <= 8 * halves <= 8 * sms and (k <= 1024 or 2 * squares > sms)) or (
                    15 * sms <= 8 * halves <= 16 * sms and squares > sms
                ):
                    return launch[True, 128, height=64]()
        # A long reduction needs a nearly full wave of 32×64 panels.
        # Beyond the first wave a transposed right operand benefits
        # from splitting K on larger tiles sooner.
        var panels = tiles // 2
        comptime tail_rows = (large_ampere or compact) and not ta
        var aligned = (tail_rows or m % _height[64] == 0) and n % 64 == k % _depth[64, True] == 0
        var short = k <= 256 or (k <= 512 and (not tb or panels > 4 * sms))
        var filled = panels <= 2 * sms or (not tb and 7 * sms <= 2 * panels <= 8 * sms)
        comptime minimum = 6 if compact else 7
        if aligned and minimum * sms <= 4 * panels <= 24 * sms and 32 <= k <= 1024 and (short or filled):
            # Keep unconditional async copies for complete 32×64 panels.
            comptime if tail_rows:
                if m % _height[64]:
                    return launch[True, 64, bounded=True]()
            return launch[True, 64]()
        if k and (tiles > 4 * sms or (k > 1024 and tiles > sms)):
            comptime row_alignment = 1 if tail_rows else (4 if ta else 128)
            if k % _depth[128, True] == m % row_alignment == n % (128 if tb else 4) == 0:
                # On SM120, transposed left panels stay faster with
                # the regular tile, including the freshly packed inputs.
                comptime if not tb and not (default_accelerator()._is_sm_120x() and ta):
                    # The 8×16 register tile needs two blocks per SM.
                    # Fill at least 7/8 of the last wave, or split a
                    # smaller tail when K can pay for its partials.
                    var blocks = ceildiv(m, 128) * ceildiv(n, 128) * batches
                    var tail = blocks % (2 * sms)
                    if (ta or m % 128 == 0) and k >= 128 and (not tail or 4 * tail >= 7 * sms or (
                        blocks > 2 * sms and tail < sms and k >= 768
                    )):
                        return launch[True, 128, True]()
                return launch[True, 128]()
            return launch[False, 128]()
        # With at most half a wave of 32² blocks, use eight complete
        # K slices per 16² block. Transposed B needs scalar copies and
        # benefits from the wider tile sooner.
        if 32 <= k and k % _depth[_TILE, True] == m % (4 if ta else 1) == n % 4 == 0:
            var small = 2 * tiles <= sms
            var limit = (256 if 4 * tiles > sms else 1024) if tb else 2048
            if small and k <= limit and k % (8 * BK) == 0:
                return launch[True, 16]()
            if k <= (256 if small else 1024):
                return launch[True, _TILE]()
        # A partial wave of ragged products can expose four times as
        # many blocks without a separate split-K reduction.
        if tiles <= (sms // 2 if compact else sms) and 32 <= k <= (1024 if compact else 512):
            return launch[False, 16]()
    return launch[False, _TILE]()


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
    m: Int, n: Int, k: Int, ctx: DeviceContext.Optional = DeviceContext.NoneValue,
) raises:
    var x = TileTensor(a, row_major(Int64(m), Int64(k))).as_imm()
    var y = TileTensor(b, row_major(Int64(n if tb else k), Int64(k if tb else n))).as_imm()
    var z = TileTensor(c, row_major(Int64(m), Int64(n)))
    comptime if target == "gpu" and default_accelerator().is_apple_gpu():
        from linalg.matmul.gpu.apple import gemm_kernel_apple_8x8
        from linalg.utils import no_compute_fn, no_epilogue_fn

        # MAX's 8x8 SIMD-group kernel. Favor contiguous columns in B,
        # keeping the strided fragment loads short for transposed B.
        def launch[bm: Int, bn: Int]() raises {imm}:
            comptime kernel = gemm_kernel_apple_8x8[
                z.dtype, x.dtype, y.dtype, type_of(z).LayoutType, type_of(x).LayoutType, type_of(y).LayoutType,
                type_of(z).Engine, type_of(x).Engine, type_of(y).Engine, tb, BLOCK_M=bm, BLOCK_N=bn,
            ]
            ctx.value().enqueue_function[kernel](
                z, x, y, Int32(m), Int32(n), Int32(k), no_epilogue_fn, no_compute_fn,
                grid_dim=(ceildiv(n, bn), ceildiv(m, bm)), block_dim=128,
            )

        comptime if tb:
            launch[64, 32]()
        else:
            if m * n < 8 * 64 * 64 * DeviceContext[].default_device_info.sm_count:
                return launch[32, 64]()
            launch[64, 64]()
    else:
        matmul[transpose_b=tb](z, x, y, ctx)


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


def _outer[single: Bool, transpose_a: Bool = True](
    device: Device, a: ImmPointer[Float32, _], b: ImmPointer[Float32, _], c: MutPointer[Float32, _],
    m: Int, n: Int, k: Int,
) raises:
    """Reuse each row of B across a small group of output rows."""
    comptime w = simd_width_of[DType.float32]()
    var stride = n
    if single and n * k >= 1 << 19:
        # Give each wide-SIMD worker one contiguous stripe where possible.
        # Keep at least one full register tile per task.
        stride = max(128, align_up(ceildiv(n, parallelism_level()), w)) if w == 16 else 128
    var rows = 4 if transpose_a and m < 64 else 12
    comptime if not transpose_a:
        stride = 64 if n >= 128 and m <= 128 else n
    var across = ceildiv(n, stride)

    def stripe(t: Int) {imm}:
        def work[width: Int, height: Int](col: Int, row: Int) {imm}:
            comptime Vec = SIMD[.float32, width]
            var acc = StaticTuple[Vec, height](fill=Vec(0))
            for p in range(k):
                var v = b.unsafe_offset(p * n + col).unsafe_load[width=width]()
                comptime for j in range(height):
                    var index = p * m + row + j if transpose_a else (row + j) * k + p
                    acc[j] = v.fma(Vec(a[unsafe_offset=index]), acc[j])
            comptime for j in range(height):
                c.unsafe_offset((row + j) * n + col).unsafe_store(acc[j])

        comptime if single:
            tile[[8 * w, 4 * w, w, 1], [1]](t * stride, 0, min(n, (t + 1) * stride), 1, work)
        elif not transpose_a:
            var i, j = divmod(t, across)
            tile[[2 * w, w, 1], [12, 6, 1]](
                j * stride, i * rows, min(n, (j + 1) * stride), min(m, (i + 1) * rows), work
            )
        else:
            tile[[2 * w, w, 2, 1], [6, 4, 1]](0, t * rows, n, min(m, (t + 1) * rows), work)

    device._parallel(stripe, ceildiv(m, rows) * across)


def cpu_gemm[transpose_a: Bool, transpose_b: Bool](
    device: Device, a: ImmPointer[Float32, _], b: ImmPointer[Float32, _], c: MutPointer[Float32, _],
    m: Int, n: Int, k: Int, batches: Int = 1,
) raises:
    """Compute `c = op(a) @ op(b)` with MAX's matmul or a direct tile."""
    comptime if not gpu_target_available() and Int(optimization_level) == 0:
        # MAX 26.8's matmul resolves a default accelerator even on a CPU-only
        # debug build. Use the direct tile and only transpose B if needed.
        if n:
            var right = List[Float32](unsafe_uninit_length=n * k if transpose_b else 0)
            for i in range(batches):
                var src = b.unsafe_offset(i * k * n)
                comptime if transpose_b:
                    _transpose_into(device, src, right.unsafe_ptr(), n, k)
                _outer[False, transpose_a](
                    device, a.unsafe_offset(i * m * k), right.unsafe_ptr() if transpose_b else src,
                    c.unsafe_offset(i * m * n), m, n, k,
                )
            _ = right^
        return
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
    comptime if not transpose_a and not transpose_b and simd_width_of[DType.float32]() == 16:
        # Skip packing short projections. A full tile keeps 24 vectors live.
        if batches == 1 and m >= 12 and n % 16 == 0 and k <= 256 and 1 << 14 <= m * n * k <= 1 << 22:
            return _outer[False, False](device, a, b, c, m, n, k)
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


def gemm[transpose_a: Bool, transpose_b: Bool](
    device: Device, a: _Buffer, b: _Buffer, c: _Buffer,
    m: Int, n: Int, k: Int, batches: Int = 1, bias: Optional[ArcPointer[_Buffer]] = None,
) raises -> Bool:
    """Compute a row-major batch. Return whether the addend was applied."""
    if m * n * batches:
        if device.is_gpu:
            comptime if gpu_target_available():
                return gpu_gemm[transpose_a, transpose_b](device, a, b, c, m, n, k, batches, bias=bias)
        else:
            cpu_gemm[transpose_a, transpose_b](device, ptr(a), ptr(b), ptr(c), m, n, k, batches)
    return False
