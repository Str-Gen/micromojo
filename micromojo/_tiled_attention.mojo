"""Shared-memory tiles for full, causal and windowed FP32 attention on NVIDIA Ampere and newer."""

from std.bit import log2_floor
from std.math import ceildiv, exp, inf, sqrt
from std.memory import stack_allocation
from std.utils import StaticTuple
from max.gpu import barrier, block_idx, grid_dim, thread_idx
from max.gpu.memory import AddressSpace, async_copy, async_copy_commit_group, async_copy_wait_group
from max.gpu.primitives import warp
from max.gpu.sync import syncwarp
from max.gpu.host import DeviceAttribute
from max.gpu.host.info import default_accelerator
from .device import gpu_target_available
from .tensor import Tensor

comptime F = Tensor[.float32]
comptime _Read = ImmPointer[Float32, ImmUntrackedOrigin]
comptime _Write = MutPointer[Float32, MutUntrackedOrigin]
comptime _Tile = MutPointer[Float32, MutUntrackedOrigin, address_space=AddressSpace.shared]
comptime _Vec = SIMD[.float32, 4]


@inline(.always)
def _causal_range[by_key: Bool](pos: Int, outer: Int, inner: Int, window: Int, group: Int) -> Tuple[Int, Int]:
    # Q occupies the suffix of K. Every query in a time block can see
    # every key in that block, including a partial last block.
    var edge = pos + inner - outer
    comptime if by_key:
        var first = edge - pos % group if group > 1 else edge
        return max(0, first), edge + min(window, inner - edge) if window else inner
    else:
        var stop = edge + 1
        if group > 1:
            stop += min(inner - stop, group - 1 - edge % group)
        return max(0, stop - window) if window else 0, stop


@inline(.always)
def _load[height: Int, d: Int, threads: Int](x: _Read, tile: _Tile, base: Int, heads: Int, limit: Int):
    # Every active head starts on a 16-byte boundary. Repeat the last
    # valid row for the dot products, then mask its extra probabilities.
    comptime assert height * d % (4 * threads) == 0
    comptime for p in range(height * d // (4 * threads)):
        var row, col = divmod(thread_idx.x + p * threads, d // 4)
        var idx = (base + min(row, limit - 1) * heads) * d + col * 4
        var src = x.unsafe_offset(idx).unsafe_address_space_cast[AddressSpace.global]()
        async_copy[16](src, tile.unsafe_offset(row * (d + 4) + col * 4))


@inline(.always)
def _product[d: Int, r: Int](a: _Tile, b: _Tile, row: Int, lane: Int) -> StaticTuple[_Vec, r]:
    # The same serial FMA order in all three sweeps keeps score offsets
    # consistent in backward, even for large nearly equal dot products.
    var result = StaticTuple[_Vec, r](fill=0)
    comptime for col in range(0, d, 4):
        var keys = StaticTuple[_Vec, 4](fill=0)
        comptime for j in range(4):
            keys[j] = b.unsafe_offset((lane + j * (d // 4)) * (d + 4) + col).unsafe_load[width=4, alignment=16]()
        comptime for i in range(r):
            var x = a.unsafe_offset((row + i) * (d + 4) + col).unsafe_load[width=4, alignment=16]()
            comptime for j in range(4):
                comptime for p in range(4):
                    result[i][j] = x[p].fma(keys[j][p], result[i][j])
    return result


@inline(.always)
def _accumulate[d: Int, r: Int, reuse: Bool = True](
    mut acc: StaticTuple[_Vec, r], p: StaticTuple[_Vec, r], tmp: _Tile, b: _Tile, row: Int, lane: Int,
):
    # Exchange strided probabilities for consecutive columns within one
    # team. For eight lanes a shuffle saves the entire scratch tile.
    comptime team = d // 4
    comptime if d == 64:
        # Forward reuses K, which all warps have read.
        comptime if reuse:
            barrier()
        comptime for i in range(r):
            comptime for j in range(4):
                tmp[unsafe_offset=(row + i) * d + lane + j * team] = p[i][j]
        syncwarp()
    comptime for col in range(0, d, 4):
        var values = StaticTuple[_Vec, 4](fill=0)
        comptime for j in range(4):
            values[j] = b.unsafe_offset((col + j) * (d + 4) + lane * 4).unsafe_load[width=4, alignment=16]()
        comptime for i in range(r):
            var a = _Vec(0)
            comptime if d == 32:
                var first = thread_idx.x % 32 - lane
                comptime for j in range(4):
                    a[j] = warp.shuffle_idx(p[i][(col + j) // team], UInt32(first + (col + j) % team))
            else:
                a = tmp.unsafe_offset((row + i) * d + col).unsafe_load[width=4, alignment=16]()
            comptime for j in range(4):
                acc[i] = values[j].fma(_Vec(a[j]), acc[i])


def _kernel[d: Int, size: Int, r: Int, backward: Bool, by_key: Bool, masked: Bool](
    q: _Read, k: _Read, v: _Read, y: _Read, g: _Read, dst: _Write, dv: _Write, stats: _Write,
    t: Int64, s: Int64, h: Int64, kv: Int64, write: Int32, second: Int32, group: Int64, window: Int64,
):
    # A block owns size output rows of one head. A team of d/4 lanes
    # updates r rows of four output features per lane. The extra four
    # shared columns spread consecutive rows over different banks.
    comptime team, pitch = d // 4, d + 4
    comptime threads = size // r * team
    comptime scale = Float32(1 / sqrt(Float64(d)))
    var outer, inner = (Int(s), Int(t)) if by_key else (Int(t), Int(s))
    var sources, targets = (Int(kv), Int(h)) if by_key else (Int(h), Int(kv))
    var batch: Int
    var index: Int
    var head: Int
    var count = ceildiv(outer, size)
    comptime if masked:
        # Schedule the longest rows first across all batches and heads.
        # Keys visit the triangle in the opposite direction from queries.
        var span = grid_dim.x // count
        index = block_idx.x // span
        batch, head = divmod(block_idx.x % span, sources)
        comptime if not by_key:
            index = count - index - 1
    else:
        var tile: Int
        batch, tile = divmod(block_idx.x, count * sources)
        index, head = divmod(tile, sources)
    var start = index * size
    var base = (batch * outer + start) * sources + head
    var first = batch * inner * targets + head * targets // sources
    var row = thread_idx.x // team * r
    var lane = thread_idx.x % team
    var a = stack_allocation[size * pitch, Float32, address_space=.shared, alignment=16]()
    comptime stages = 2 if d == 32 else 1
    var bs = stack_allocation[stages * d * pitch, Float32, address_space=.shared, alignment=16]()
    var cs = stack_allocation[stages * d * pitch, Float32, address_space=.shared, alignment=16]()
    var local = stack_allocation[size * pitch if backward else 1, Float32, address_space=.shared, alignment=16]()
    var tmp = stack_allocation[size * d if backward and d == 64 else 1, Float32, address_space=.shared, alignment=16]()
    comptime if backward and not by_key:
        comptime for i in range(r):
            # All lanes participate in the shuffle, including padded rows.
            var idx = base + min(row + i, outer - start - 1) * sources
            var z = y.unsafe_offset(idx * d + lane * 4).unsafe_load[width=4, alignment=16]()
            var dy = g.unsafe_offset(idx * d + lane * 4).unsafe_load[width=4, alignment=16]()
            var delta = warp.lane_group_sum[num_lanes=team]((dy * z).reduce_add())
            if lane == 0 and start + row + i < outer:
                stats[unsafe_offset=idx * 3 + 2] = delta
        if not write:
            return

    # Each tile visits the union of its rows' intervals. A team's
    # individual bounds mask the partial tiles before online softmax.
    # The first slice intersects every query interval, even with a
    # narrow window. Key intervals can be empty for a short suffix.
    comptime assert size <= d
    var lo, hi = 0, inner
    var left = StaticTuple[Int, r](fill=0)
    var right = StaticTuple[Int, r](fill=inner)
    comptime if masked:
        lo, _ = _causal_range[by_key](start, outer, inner, Int(window), Int(group))
        _, hi = _causal_range[by_key](min(start + size, outer) - 1, outer, inner, Int(window), Int(group))
        comptime for i in range(r):
            var pos = min(start + row + i, outer - 1)
            left[i], right[i] = _causal_range[by_key](pos, outer, inner, Int(window), Int(group))

    # Keep (Q, dY) local for dQ or (K, V) for dK and dV. The latter
    # sweeps all the query heads sharing this head's keys and values.
    if not (masked and by_key) or lo < hi:
        _load[size, d, threads](k if by_key else q, a, base, sources, outer - start)
        comptime if backward:
            _load[size, d, threads](v if by_key else g, local, base, sources, outer - start)
        async_copy_commit_group()
    var m, total = SIMD[.float32, r](0), SIMD[.float32, r](0)
    var acc, av = StaticTuple[_Vec, r](fill=0), StaticTuple[_Vec, r](fill=0)
    for copy in range(targets // sources if by_key else 1):
        # A 32-wide head can prefetch the next pair of tiles. For 64,
        # keep one pair and overlap the V copy with the forward QK dots.
        comptime overlap_v = stages == 1 and not backward

        def read(at: Int, slot: Int) {imm}:
            var offset = first + copy + at * targets
            _load[d, d, threads](q if by_key else k, bs.unsafe_offset(slot), offset, targets, inner - at)
            comptime if overlap_v:
                async_copy_commit_group()
            _load[d, d, threads](g if by_key else v, cs.unsafe_offset(slot), offset, targets, inner - at)
            async_copy_commit_group()

        var stage = 0
        if stages == 2 and lo < hi:
            read(lo, stage)
        for begin in range(lo, hi, d):
            var src = first + copy + begin * targets
            var b, c = bs.unsafe_offset(stage), cs.unsafe_offset(stage)
            comptime if stages == 1:
                read(begin, stage)
            async_copy_wait_group(Int32(overlap_v))
            barrier()
            comptime if stages == 2:
                stage = d * pitch - stage
                if begin + d < hi:
                    read(begin + d, stage)
            var scores = _product[d, r](a, b, row, lane)
            comptime if backward:
                var dp = StaticTuple[_Vec, r](fill=0)
                if write:
                    dp = _product[d, r](local, c, row, lane)
                comptime for i in range(r):
                    comptime for j in range(4):
                        var col = lane + j * team
                        var idx = src + min(col, inner - begin - 1) * targets if by_key else (
                            base + min(row + i, outer - start - 1) * sources
                        )
                        var p = exp((scores[i][j] - stats[unsafe_offset=idx * 3]) * scale) * stats[unsafe_offset=idx * 3 + 1]
                        var keep = begin + col < right[i] and (not masked or begin + col >= left[i])
                        scores[i][j] = p if keep else Float32(0)
                        if write:
                            dp[i][j] = scores[i][j] * (dp[i][j] - stats[unsafe_offset=idx * 3 + 2]) * scale
                if write:
                    _accumulate[d, r, False](acc, dp, tmp, b, row, lane)
                if by_key and second:
                    comptime if d == 64:
                        syncwarp()
                    _accumulate[d, r, False](av, scores, tmp, c, row, lane)
            else:
                comptime for i in range(r):
                    comptime for j in range(4):
                        var col = begin + lane + j * team
                        if col >= right[i] or (masked and col < left[i]):
                            scores[i][j] = -inf[DType.float32]()
                    var peak = scores[i].reduce_max()
                    comptime for l in range(log2_floor(team)):
                        peak = max(peak, warp.shuffle_xor(peak, UInt32(1 << l)))
                    if begin != lo:
                        peak = max(m[i], peak)
                        var factor = exp((m[i] - peak) * scale)
                        acc[i] *= factor
                        total[i] *= factor
                    m[i] = peak
                    scores[i] = exp((scores[i] - peak) * scale)
                    total[i] += scores[i].reduce_add()
                comptime if overlap_v:
                    async_copy_wait_group(0)
                _accumulate[d, r](acc, scores, b, c, row, lane)
            comptime if stages == 1:
                barrier()
        comptime if stages == 2:
            barrier()
    comptime for i in range(r):
        var idx = base + (row + i) * sources
        comptime if not backward:
            var denom = warp.lane_group_sum[num_lanes=team](total[i])
            acc[i] /= denom
            if second and lane == 0 and start + row + i < outer:
                stats[unsafe_offset=idx * 3] = m[i]
                stats[unsafe_offset=idx * 3 + 1] = 1 / denom
        if start + row + i < outer:
            if write:
                dst.unsafe_offset(idx * d + lane * 4).unsafe_store[alignment=16](acc[i])
            if by_key and second:
                dv.unsafe_offset(idx * d + lane * 4).unsafe_store[alignment=16](av[i])


def _launch[d: Int, size: Int, r: Int, backward: Bool, by_key: Bool](
    q: F, k: F, v: F, y: F, g: F, dst: F, dv: F, stats: F, heads: Int,
    write: Bool, second: Bool, group: Int, window: Int,
) raises:
    ref shape = q.node[].shape
    var t, s = shape[1], k.node[].shape[1]
    var kv = k.node[].shape[2] // d
    var tiles = (ceildiv(s, size) * kv if by_key else ceildiv(t, size) * heads) * shape[0]
    comptime for masked in range(2):
        if Bool(group) == Bool(masked):
            q.device().gpu_context().enqueue_function[_kernel[d, size, r, backward, by_key, Bool(masked)]](
                q.node[].buf[], k.node[].buf[], v.node[].buf[], y.node[].buf[], g.node[].buf[], dst.node[].buf[],
                dv.node[].buf[], stats.node[].buf[], Int64(t), Int64(s), Int64(heads), Int64(kv), Int32(write), Int32(second),
                Int64(group), Int64(window),
                grid_dim=tiles, block_dim=size // r * (d // 4),
            )


def try_tiled[d: Int, backward: Bool, by_key: Bool = False](
    q: F, k: F, v: F, y: F, g: F, dst: F, dv: F, stats: F, heads: Int, *,
    causal: Bool, window: Int, group: Int, write: Bool, second: Bool,
) raises -> Bool:
    """Select the same score schedule for the forward pass and both VJPs.

    write enables Y, dQ or dK. The second output is the saved normalizer
    in forward and dV in the key sweep. Unused buffers are never touched.
    """
    comptime if d not in (32, 64) or not gpu_target_available():
        return False
    elif default_accelerator()._is_sm_8x_or_newer():
        if not q.node[].device.is_gpu or min(q.node[].shape[1], k.node[].shape[1]) < 128 or 0 < window < d:
            return False
        # A block consumes 16 rows. Keep independent rows when there
        # would be too little work to occupy the device.
        var sms = q.device().gpu_context().device().get_attribute(DeviceAttribute.MULTIPROCESSOR_COUNT)
        var rows = q.numel() // d
        if rows < (8 if d == 64 else 16) * sms or not rows:
            return False
        # Shorter blocks balance a causal triangle. Wide forward tiles
        # can amortize the same K/V reads for full or fixed windows.
        var block = group if causal else 0
        if not backward and rows > 32 * sms and (not causal or (window and d == 64)):
            _launch[d, 32, 4, False, False](q, k, v, y, g, dst, dv, stats, heads, write, second, block, window)
        else:
            _launch[d, 16, 2, backward, by_key](q, k, v, y, g, dst, dv, stats, heads, write, second, block, window)
        return True
    return False
