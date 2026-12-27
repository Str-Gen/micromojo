"""Shared-memory tiles for full, causal and windowed FP32 attention on NVIDIA Ampere and newer."""

from std.bit import log2_floor
from std.math import ceildiv, exp, inf, sqrt
from std.memory import stack_allocation
from std.utils import StaticTuple
from max.gpu import barrier, block_idx, grid_dim, thread_idx
from max.gpu.memory import AddressSpace, async_copy, async_copy_commit_group, async_copy_wait_group, external_memory
from max.gpu.primitives import warp
from max.gpu.sync import syncwarp
from max.gpu.host import DeviceAttribute
from max.gpu.host.info import default_accelerator
from .device import _ada, _large_ampere, gpu_target_available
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
def _product[d: Int, r: Int, columns: Int](a: _Tile, b: _Tile, row: Int, lane: Int) -> StaticTuple[SIMD[.float32, columns], r]:
    # The same serial FMA order in all three sweeps keeps score offsets
    # consistent in backward, even for large nearly equal dot products.
    var result = StaticTuple[SIMD[.float32, columns], r](fill=0)
    comptime for col in range(0, d, 4):
        var keys = StaticTuple[_Vec, columns](fill=0)
        comptime for j in range(columns):
            keys[j] = b.unsafe_offset((lane + j * (d // 4)) * (d + 4) + col).unsafe_load[width=4, alignment=16]()
        comptime for i in range(r):
            var x = a.unsafe_offset((row + i) * (d + 4) + col).unsafe_load[width=4, alignment=16]()
            comptime for j in range(columns):
                comptime for p in range(4):
                    result[i][j] = x[p].fma(keys[j][p], result[i][j])
    return result


@inline(.always)
def _accumulate[d: Int, r: Int, columns: Int](
    mut acc: StaticTuple[_Vec, r], p: StaticTuple[SIMD[.float32, columns], r], tmp: _Tile, b: _Tile, row: Int, lane: Int,
):
    # Exchange strided probabilities for consecutive columns within one
    # team. For eight lanes a shuffle saves the entire scratch tile.
    comptime team = d // 4
    comptime depth = team * columns
    comptime if d == 64:
        comptime for i in range(r):
            comptime for j in range(columns):
                tmp[unsafe_offset=(row + i) * depth + lane + j * team] = p[i][j]
        syncwarp()
    comptime for col in range(0, depth, 4):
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
                a = tmp.unsafe_offset((row + i) * depth + col).unsafe_load[width=4, alignment=16]()
            comptime for j in range(4):
                acc[i] = values[j].fma(_Vec(a[j]), acc[i])


def _kernel[d: Int, size: Int, r: Int, backward: Bool, by_key: Bool, masked: Bool, depth: Int = d](
    q: _Read, k: _Read, v: _Read, y: _Read, g: _Read, dst: _Write, dv: _Write, stats: _Write,
    t: Int64, s: Int64, stride: Int64, h: Int64, kv: Int64, write: Int32, second: Int32, group: Int64, window: Int64,
):
    # A block owns size output rows of one head. A team of d/4 lanes
    # updates r rows of four output features per lane. The extra four
    # shared columns spread consecutive rows over different banks.
    comptime team, pitch = d // 4, d + 4
    comptime columns = depth // team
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
    var first = batch * Int(t if by_key else stride) * targets + head * targets // sources
    var row = thread_idx.x // team * r
    var lane = thread_idx.x % team
    var a = stack_allocation[size * pitch, Float32, address_space=.shared, alignment=16]()
    # Two padded tiles for each streamed operand. Only the current
    # pair participates in the dot products and probability exchange.
    var bs = external_memory[Float32, address_space=.shared, alignment=16]()
    var cs = bs.unsafe_offset(2 * depth * pitch)
    var local = stack_allocation[size * pitch if backward else 1, Float32, address_space=.shared, alignment=16]()
    # Keep 128-row Q tiles below the 48 KiB static limit by putting
    # the probability exchange after the streamed panels on SM120.
    comptime dynamic = default_accelerator()._is_sm_120x()
    comptime scratch = size * depth if d == 64 and not dynamic else 1
    var tmp = stack_allocation[scratch, Float32, address_space=.shared, alignment=16]()
    comptime if dynamic and d == 64:
        tmp = bs.unsafe_offset(4 * depth * pitch)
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
    comptime assert not masked or size <= depth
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
    var m, total = StaticTuple[Float32, r](fill=0), StaticTuple[Float32, r](fill=0)
    var acc, av = StaticTuple[_Vec, r](fill=0), StaticTuple[_Vec, r](fill=0)
    for copy in range(targets // sources if by_key else 1):
        def read(at: Int, slot: Int) {imm}:
            var offset = first + copy + at * targets
            _load[depth, d, threads](q if by_key else k, bs.unsafe_offset(slot), offset, targets, inner - at)
            _load[depth, d, threads](g if by_key else v, cs.unsafe_offset(slot), offset, targets, inner - at)
            async_copy_commit_group()

        var stage = 0
        if lo < hi:
            read(lo, stage)
        for begin in range(lo, hi, depth):
            var src = first + copy + begin * targets
            var b, c = bs.unsafe_offset(stage), cs.unsafe_offset(stage)
            # A single barrier makes both operands visible and keeps
            # the prefetch from overwriting the previous iteration.
            async_copy_wait_group(0)
            barrier()
            stage = depth * pitch - stage
            if begin + depth < hi:
                read(begin + depth, stage)
            var scores = _product[d, r, columns](a, b, row, lane)
            comptime if backward:
                var dp = StaticTuple[SIMD[.float32, columns], r](fill=0)
                if write:
                    dp = _product[d, r, columns](local, c, row, lane)
                comptime for i in range(r):
                    comptime for j in range(columns):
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
                    _accumulate[d, r, columns](acc, dp, tmp, b, row, lane)
                if by_key and second:
                    comptime if d == 64:
                        syncwarp()
                    _accumulate[d, r, columns](av, scores, tmp, c, row, lane)
            else:
                comptime for i in range(r):
                    comptime for j in range(columns):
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
                _accumulate[d, r, columns](acc, scores, tmp, c, row, lane)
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


@inline(.always)
def _peer[mask: Int, w: Int](x: SIMD[.float32, w]) -> SIMD[.float32, w]:
    var y = x
    comptime if mask:
        comptime for i in range(w):
            y[i] = warp.shuffle_xor(x[i], UInt32(mask))
    return y


comptime warp_heads[d: Int] = d in (32, 64) and gpu_target_available() and default_accelerator()._is_sm_120x()


def warp_attention[d: Int, backward: Bool](
    q: F, k: F, v: F, g: F, dst: F, dk: F, dv: F,
    write: Bool = True, write_k: Bool = False, write_v: Bool = False,
) raises:
    """Keep a whole unmasked head in a warp, including its softmax and VJP."""
    comptime scale = Float32(1 / sqrt(Float64(d)))
    var heads = q.node[].shape[2] // d
    var pq, pk, pv, pg = q.unsafe_ptr(), k.unsafe_ptr(), v.unsafe_ptr(), g.unsafe_ptr()
    var out_q, out_k, out_v = dst.unsafe_ptr(), dk.unsafe_ptr(), dv.unsafe_ptr()

    def launch[length: Int]() raises {imm}:
        def apply[lanes: Int](pair: Int, lane: Int) {var}:
            comptime if lanes == 32:
                comptime group = lanes // length
                comptime w = d // group
                var batch, head = divmod(pair, heads)
                var row, part = divmod(lane, group)
                var idx = ((batch * length + row) * heads + head) * d + part * w
                var a = pq.unsafe_offset(idx).unsafe_load[width=w, alignment=16]()
                var b = pk.unsafe_offset(idx).unsafe_load[width=w, alignment=16]()
                var c = pv.unsafe_offset(idx).unsafe_load[width=w, alignment=16]()
                var seed = SIMD[.float32, w](0)
                comptime if backward:
                    seed = pg.unsafe_offset(idx).unsafe_load[width=w, alignment=16]()
                # Slot i of row r holds the score for key r XOR i. Exchanging
                # the same groups again transposes that slot for dK and dV.
                var scores = SIMD[.float32, length](0)
                var dp = SIMD[.float32, length](0)
                comptime for i in range(length):
                    scores[i] = warp.lane_group_sum[num_lanes=group]((a * _peer[i * group](b)).reduce_add())
                    comptime if backward:
                        dp[i] = warp.lane_group_sum[num_lanes=group]((seed * _peer[i * group](c)).reduce_add())
                var p = exp((scores - scores.reduce_max()) * scale)
                p /= p.reduce_add()
                var y, gk, gv = SIMD[.float32, w](0), SIMD[.float32, w](0), SIMD[.float32, w](0)
                comptime if backward:
                    var ds = p * (dp - (dp * p).reduce_add()) * scale
                    comptime for i in range(length):
                        comptime mask = i * group
                        y += ds[i] * _peer[mask](b)
                        gk += _peer[mask, 1](ds[i]) * _peer[mask](a)
                        gv += _peer[mask, 1](p[i]) * _peer[mask](seed)
                    if write_k:
                        out_k.unsafe_offset(idx).unsafe_store[alignment=16](gk)
                    if write_v:
                        out_v.unsafe_offset(idx).unsafe_store[alignment=16](gv)
                else:
                    comptime for i in range(length):
                        y += p[i] * _peer[i * group](c)
                if write:
                    out_q.unsafe_offset(idx).unsafe_store[alignment=16](y)

        q.device().rows(q.node[].shape[0] * heads, d * length, apply)

    comptime if d == 32:
        if q.node[].shape[1] == 8:
            launch[8]()
            return
    launch[4]()


def try_tiled[d: Int, backward: Bool, by_key: Bool = False](
    q: F, k: F, v: F, y: F, g: F, dst: F, dv: F, stats: F, heads: Int, *,
    causal: Bool, window: Int, group: Int, write: Bool, second: Bool, prefix: Int = 0,
) raises -> Bool:
    """Select a row tile while keeping the score reduction order in both VJPs.

    write enables Y, dQ or dK. The second output is the saved normalizer
    in forward and dV in the key sweep. Unused buffers are never touched.
    """
    comptime if d not in (32, 64) or not gpu_target_available():
        return False
    elif default_accelerator()._is_sm_8x_or_newer():
        var t, stride = q.node[].shape[1], k.node[].shape[1]
        var s = prefix if prefix else stride
        if not q.node[].device.is_gpu or 0 < window < d:
            return False
        comptime sm120 = default_accelerator()._is_sm_120x()
        comptime ampere_or_ada = _large_ampere() or _ada()
        var kv = k.node[].shape[2] // d
        # A short noncausal grid can still fill the device across images
        # and heads. Require enough rows to reuse a shared panel.
        var short = min(t, s) < 128
        var small = sm120 and (4 if d == 32 else 8) <= t <= s <= 16
        if short:
            if causal or heads != kv:
                return False
            if not small and not ((sm120 or ampere_or_ada) and 24 <= t <= s and s >= 32):
                return False
        var gpu = q.device().gpu_context().device()
        # Bound local tiles, both streamed pairs and the score
        # exchange together, including the 56-row forward tile on SM120.
        comptime if d == 64:
            comptime kib = 102 if default_accelerator()._is_sm_9x() else 97 if sm120 else 93
            if gpu.get_attribute(DeviceAttribute.MAX_SHARED_MEMORY_PER_BLOCK_OPTIN) < kib * 1024:
                return False
        var sms = gpu.get_attribute(DeviceAttribute.MULTIPROCESSOR_COUNT)
        var rows = q.numel() // d
        var min_rows = 8 if d == 64 else 16
        if short:
            comptime if ampere_or_ada:
                # With fewer than 64 keys, width-64 rows cannot
                # amortize the shared panel on a sparse grid.
                comptime if d == 32:
                    min_rows = 8 if _ada() else 10
                else:
                    min_rows = 6 if s >= 64 else 8
                    if _ada() and s >= max(64, 2 * t):
                        min_rows = 4
            else:
                min_rows //= 2
        comptime if default_accelerator()._is_sm_9x():
            # Full, unshared heads fill tiles earlier when K is at
            # least as long as Q. Long width-64 rows already reuse
            # keys across packed queries in the fallback.
            if not causal and heads == kv and t <= s and (d == 32 or t < 512):
                min_rows = 7 if d == 64 else 9
        if rows < min_rows * sms or not rows:
            return False
        var batch_heads = q.node[].shape[0] * (kv if by_key else heads)
        var length = s if by_key else t

        def tiles(size: Int) {imm} -> Int:
            return ceildiv(length, size) * batch_heads

        def launch[r: Int, masked: Bool = False, teams: Int = 8, depth: Int = d]() raises {imm}:
            comptime size = teams * r
            comptime exchange = size * depth if sm120 and d == 64 else 0
            q.device().gpu_context().enqueue_function[_kernel[d, size, r, backward, by_key, masked, depth]](
                q.node[].buf[], k.node[].buf[], v.node[].buf[], y.node[].buf[], g.node[].buf[], dst.node[].buf[],
                dv.node[].buf[], stats.node[].buf[], Int64(t), Int64(s), Int64(stride), Int64(heads), Int64(kv),
                Int32(write), Int32(second),
                Int64(group), Int64(window), grid_dim=tiles(size), block_dim=teams * (d // 4),
                shared_mem_bytes=16 * depth * (d + 4) + 4 * exchange,
            )

        comptime if sm120:
            # Share a single 16-key slice across the active queries. The
            # reverse sweep can have a longer outer axis than the forward.
            if small:
                comptime if d == 32:
                    if length <= 4:
                        launch[1, teams=4, depth=16]()
                        return True
                if length <= 8:
                    launch[1, depth=16]()
                else:
                    launch[2, depth=16]()
                return True

        comptime if (sm120 or ampere_or_ada) and d == 32 and not backward:
            # One query per team exposes more independent blocks. Keep
            # two queries per team if the smaller tiles add a wave.
            if short and tiles(16) <= sms:
                launch[1, teams=16]()
                return True

        comptime if default_accelerator()._is_sm_9x():
            if not causal:
                # The key sweep owns KV rows, which can differ from Q
                # on both the sequence and head axes. On Hopper a pair
                # of wide-head blocks fits beside each other on one SM.
                rows = batch_heads * length
                var waves = ceildiv(tiles(32), 2 * sms)
                comptime if d == 64:
                    var cost32 = 4 * waves
                    var cost40 = 5 * ceildiv(tiles(40), 2 * sms)
                    comptime if not backward:
                        # Cost per wave in units of one row per team.
                        # Sixteen teams share K/V on 64-row tiles. With
                        # half-length K/V tiles three blocks fit per SM.
                        if tiles(40) > 2 * sms:
                            var cost48 = 6 * ceildiv(tiles(48), 2 * sms)
                            var cost64 = 7 * ceildiv(tiles(64), 2 * sms)
                            var narrow = 8 * ceildiv(tiles(48), 3 * sms)
                            var best = min(cost32, cost40, cost48, cost64, narrow)
                            if best == narrow and narrow < cost32 and narrow < cost40:
                                launch[6, depth=32]()
                                return True
                            if best == cost48 and cost48 < cost40:
                                launch[6]()
                                return True
                            if best == cost64 and cost64 < cost40:
                                launch[4, teams=16]()
                                return True
                    if cost40 <= cost32:
                        launch[5]()
                        return True
                    if rows > 16 * sms and tiles(24) <= 2 * sms and (
                        tiles(24) <= sms or rows > 32 * sms
                    ):
                        launch[3]()
                        return True
                elif not by_key:
                    if ceildiv(tiles(24), 3 * sms) < waves:
                        launch[3]()
                        return True
        comptime if ampere_or_ada or sm120:
            def waves(size: Int) {imm} -> Int:
                return ceildiv(tiles(size), sms)

            if not causal:
                # Two pairs of 64-row panels can leave room for only one
                # block per SM. Halve the panels for larger output tiles.
                comptime if d == 64:
                    if tiles(16) > sms:
                        if tiles(24) <= sms:
                            launch[3, depth=32 if backward and (by_key or ampere_or_ada) else 64]()
                            return True
                        if sm120 and tiles(32) <= sms:
                            launch[4]()
                            return True
                        comptime if backward and ampere_or_ada:
                            var count = waves(32)
                            if waves(24) == count:
                                launch[3, depth=32]()
                            elif 5 * waves(40) < 4 * count:
                                launch[5, depth=32]()
                            else:
                                launch[4, depth=32]()
                        else:
                            # Weight whole waves by the work per team.
                            # Full-depth panels halve the team count.
                            var cost64 = 4 * waves(64)
                            var cost80 = 5 * waves(80)
                            var best = min(cost64, cost80)
                            comptime if backward:
                                if 5 * waves(40) < 2 * best:
                                    launch[5, depth=32]()
                                    return True
                            else:
                                var cost96 = 6 * waves(96)
                                best = min(best, cost96)
                                comptime if sm120:
                                    # Wider panels reuse each K/V pair across
                                    # more rows. Prefer them in a close race.
                                    if 7 * waves(128) <= best:
                                        launch[8, teams=16, depth=32]()
                                        return True
                                    if 7 * waves(56) < 2 * best:
                                        launch[7]()
                                        return True
                                comptime if ampere_or_ada:
                                    if 3 * waves(48) < best:
                                        launch[3, teams=16]()
                                        return True
                                if best < min(cost64, cost80):
                                    launch[6, teams=16, depth=32]()
                                    return True
                            if best == cost64:
                                launch[4, teams=16, depth=32]()
                            else:
                                launch[5, teams=16, depth=32]()
                        return True
                elif sm120 and backward:
                    if tiles(32) > sms:
                        launch[5]()
                        return True
                else:
                    if tiles(32) <= sms:
                        launch[2, teams=16]()
                    else:
                        launch[4 if sm120 else 3, teams=16]()
                    return True
        # Triangles need more independent blocks to balance unequal
        # row lengths. Narrow heads use half as many lanes per row.
        var triangle = causal and not window
        var threshold = 80 if triangle or (d == 32 and (backward or window)) else 32
        comptime for mask in range(2):
            if causal == Bool(mask):
                if rows > threshold * sms and (d == 64 or not triangle):
                    launch[4, Bool(mask)]()
                else:
                    launch[2, Bool(mask)]()
        return True
    return False
