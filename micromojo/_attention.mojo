"""Exact online attention with linear saved state and a recomputing VJP."""

from std.math import exp, sqrt
from std.memory import stack_allocation
from std.sys import simd_width_of
from std.utils import StaticTuple
from linalg.transpose import _process_tile
from max.gpu import WARP_SIZE
from max.gpu.primitives import block, warp
from .device import Ptr, _load, _merge, _store
from .tensor import CUSTOM, Tensor
from ._tiled_attention import _causal_range, try_tiled, warp_attention, warp_heads

comptime F = Tensor[.float32]
comptime _WIDE_CPU = simd_width_of[DType.float32]() >= 16


@inline(.always)
def _pair[pack: Int, lanes: Int, by_key: Bool = False](
    var row: Int, count: Int, outer: Int, heads: Int, inner: Int, other: Int, balance: Bool,
) -> Tuple[Int, Int, Int]:
    # Balance the causal triangle. Pair long and short rows in each CPU
    # chunk. Launch the longest GPU rows first (dK and dV already do so).
    if balance:
        comptime if lanes == 1:
            row = row // 2 if row % 2 == 0 else count - 1 - row // 2
        elif not by_key:
            row = count - 1 - row
    var tile, head = divmod(row, heads)
    var batch, pos = divmod(tile * pack, outer)
    return pos, tile * pack * heads + head, batch * inner * other + head * other // heads


@inline(.always)
def _dots[width: Int, team: Int, w: Int, depth: Int](
    x: SIMD[.float32, w], source: Ptr[.float32], rows: StaticTuple[Int, depth], d: Int, col: Int,
) -> SIMD[.float32, depth]:
    # Both sweeps use the forward reduction order. Subtract the raw
    # maximum before scaling so large, equal scores cancel exactly.
    comptime step = (16 if team == 1 and _WIDE_CPU else 8) if width else w
    var sums = StaticTuple[SIMD[.float32, step], depth](fill=0)
    comptime for j in range(0, w, step):
        var part = x.slice[step, offset=j]()
        comptime for i in range(depth):
            var z = _load[step, width > 0](source, rows[i], d, col + j)
            sums[i] = part.fma(z, sums[i])
    var result = SIMD[.float32, depth](0)
    comptime for i in range(depth):
        var s = sums[i].reduce_add()
        comptime if team > 1:
            s = warp.lane_group_sum[num_lanes=team](s)
        result[i] = s
    return result


def _panels(x: F) raises -> F:
    """Transpose groups of 16 tokens, keeping all heads of one group together."""
    # Both the head width and token count are multiples of 16. The
    # resulting temporary has exactly as many elements as the input.
    var cols = x.node[].shape[2]
    var y = F.unsafe_empty(x.device(), x.shape())
    var src, dst = x.unsafe_ptr(), y.unsafe_ptr()

    def task(i: Int) {imm}:
        var off = i * 16 * cols
        for j in range(0, cols, 16):
            _process_tile[16, 16, .float32](j, 0, cols, 16, dst.unsafe_offset(off), src.unsafe_offset(off))

    x.device()._parallel(task, x.numel() // (cols * 16))
    return y^


@inline(.always)
def _products[pack: Int, d: Int, tile: Int](
    x: Ptr[.float32], columns: Ptr[.float32], base: Int, first: Int, sources: Int, targets: Int,
) -> StaticTuple[SIMD[.float32, tile], pack]:
    # Each lane owns a dot product. The head offset in a transposed
    # group is 16 times the original offset. Keep the same FMA order
    # when exchanging Q and K during backward.
    comptime assert tile == 16 and d % 16 == 0
    comptime V = SIMD[.float32, tile]
    var even, odd = StaticTuple[V, pack](fill=0), StaticTuple[V, pack](fill=0)
    var a = x.unsafe_offset(base * d)
    var b = columns.unsafe_offset((first + first % targets * (tile - 1)) * d)
    for i in range(0, d, 4):
        comptime for j in range(4):
            var v = b.unsafe_offset((i + j) * tile).unsafe_load[width=tile]()
            comptime for p in range(pack):
                var u = V(a[unsafe_offset=p * sources * d + i + j])
                comptime if j % 2:
                    odd[p] = v.fma(u, odd[p])
                else:
                    even[p] = v.fma(u, even[p])
    comptime for p in range(pack):
        even[p] += odd[p]
    return even


@inline(.always)
def _weighted_sum[d: Int, pack: Int, block: Int, normalize: Bool](
    weights: MutPointer[Float32, _], values: Ptr[.float32], y: Ptr[.float32],
    base: Int, first: Int, heads: Int, kv: Int, length: Int, add: Bool, final: Bool,
    adjust: StaticTuple[Float32, pack], denom: StaticTuple[Float32, pack],
):
    comptime stripe, unroll = 32, 2
    comptime W = SIMD[.float32, stripe]
    # Keep two vector accumulators per row. Each task owns its
    # output rows, so it can store partial sums there between panels.
    comptime for col in range(0, d, stripe):
        var acc = StaticTuple[W, pack](fill=0)
        if add:
            comptime for p in range(pack):
                acc[p] = y.unsafe_offset((base + p * heads) * d + col).unsafe_load[width=stripe]() * adjust[p]
        for j in range(0, length, unroll):
            comptime for u in range(unroll):
                var row = first + (j + u) * kv
                var v = values.unsafe_offset(row * d + col).unsafe_load[width=stripe]()
                comptime for p in range(pack):
                    acc[p] = v.fma(W(weights[unsafe_offset=p * block + j + u]), acc[p])
        comptime for p in range(pack):
            if normalize and final:
                acc[p] *= 1 / denom[p]
            y.unsafe_offset((base + p * heads) * d + col).unsafe_store(acc[p])


@inline(.always)
def _host_forward[d: Int, pack: Int](
    q: Ptr[.float32], columns: Ptr[.float32], values: Ptr[.float32], y: Ptr[.float32], stats: Ptr[.float32],
    base: Int, first: Int, heads: Int, kv: Int, s: Int, tracked: Bool,
):
    """Normalize one panel at a time, keeping only the running output between panels."""
    comptime block = 512
    comptime V = SIMD[.float32, 16]
    comptime scale = Float32(1 / sqrt(Float64(d)))
    var weights = stack_allocation[block * pack, Float32, alignment=64]()
    var denom = StaticTuple[Float32, pack](fill=0)
    var maximum = StaticTuple[Float32, pack](fill=0)
    for begin in range(0, s, block):
        var length = min(block, s - begin)
        # Eight queries share transposed K. Both this panel and its
        # possible tail contain whole 16-key vectors.
        var hi = StaticTuple[V, pack](fill=0)
        for j in range(0, length, 16):
            var scores = _products[pack, d, 16](q, columns, base, first + (begin + j) * kv, heads, kv)
            comptime for p in range(pack):
                weights.unsafe_offset(p * block + j).unsafe_store[alignment=64](scores[p])
                hi[p] = max(hi[p], scores[p]) if j else scores[p]
        var adjust = StaticTuple[Float32, pack](fill=0)
        comptime for p in range(pack):
            var peak = hi[p].reduce_max()
            if begin:
                peak = max(peak, maximum[p])
                adjust[p] = exp((maximum[p] - peak) * scale)
            maximum[p] = peak
            var total = V(0)
            for j in range(0, length, 16):
                var ptr = weights.unsafe_offset(p * block + j)
                var probs = exp((ptr.unsafe_load[width=16, alignment=64]() - peak) * scale)
                ptr.unsafe_store[alignment=64](probs)
                total += probs
            denom[p] = denom[p] * adjust[p] + total.reduce_add()
        _weighted_sum[d, pack, block, True](
            weights, values, y, base, first + begin * kv, heads, kv, length,
            Bool(begin), begin + length == s, adjust, denom,
        )
    if tracked:
        comptime for p in range(pack):
            var row = base + p * heads
            stats[unsafe_offset=row * 3] = maximum[p]
            stats[unsafe_offset=row * 3 + 1] = 1 / denom[p]


def online[width: Int, pack: Int = 1, reverse_pack: Int = min(2, pack), host_panels: Bool = False](
    q: F, k: F, v: F, causal: Bool, window: Int, heads: Int, causal_block_size: Int, prefix: Int = 0,
) raises -> F:
    """Adjacent queries reuse keys and values on full, unmasked tiles."""
    var t, stride = q.node[].shape[1], k.node[].shape[1]
    var s = prefix if prefix else stride
    comptime capacity = width if width else 128
    var d = width if width else q.node[].shape[2] // heads
    var kv_heads, rows = k.node[].shape[2] // d, q.numel() // d
    var scale = Float32(1 / sqrt(Float64(d)))
    var tracked = q.node[].device.grad_enabled() and (q.requires_grad() or k.requires_grad() or v.requires_grad())
    var y = F.unsafe_empty(q.device(), q.shape())
    comptime if warp_heads[width]:
        if (q.node[].device.is_gpu and not causal and heads == kv_heads and t == s == stride
            and (t == 4 or (width == 32 and t == 8))):
            warp_attention[width, False](q, k, v, y, y, y, y)
            if not tracked:
                return y^
            # Recompute the entire short row in backward. No stats buffer.
            return q._result(
                y^, CUSTOM, [q.copy(), k.copy(), v.copy()], vjp=_backward[width, reverse_pack, host_panels],
            )
    # Save the maximum and reciprocal denominator separately for accuracy at
    # large score offsets. The third slot holds dot(dY,Y) during backward.
    var stats = F.unsafe_empty(q.device(), [rows, 3]) if tracked else y.copy()
    var pq, pk, pv = q.unsafe_ptr(), k.unsafe_ptr(), v.unsafe_ptr()
    var py, ps = y.unsafe_ptr(), stats.unsafe_ptr()

    def forward[lanes: Int](row: Int, lane: Int) {var}:
        comptime team = min(lanes, capacity // 8)
        comptime groups = lanes // team
        comptime w = capacity // team
        var group, rank = divmod(lane, team)
        comptime tile = 16 if lanes == 1 and width and (pack == 1 or _WIDE_CPU) else (8 if pack > 1 else 4)
        var col = rank * w
        var pos, base, first = _pair[pack, lanes](row, rows // pack, t, heads, stride, kv_heads, causal and not window)
        var lo, hi = 0, s
        if pack == 1 and causal:
            lo, hi = _causal_range[False](pos, t, s, window, causal_block_size)
        comptime Frag = StaticTuple[SIMD[.float32, w], pack]
        var query, acc = Frag(fill=0), Frag(fill=0)
        var m, denom = SIMD[.float32, pack](0), SIMD[.float32, pack](0)
        comptime for p in range(pack):
            query[p] = _load[w, width > 0](pq, base + p * heads, d, col)
        for start in range(lo, hi, groups * tile):
            var scores = StaticTuple[SIMD[.float32, tile], pack](fill=0)
            var positions = StaticTuple[Int, tile](fill=0)
            comptime for j in range(tile):
                var index = start + j * groups + group
                positions[j] = first + (index if pack > 1 else min(index, hi - 1)) * kv_heads
            comptime for p in range(pack):
                scores[p] = _dots[width, team](query[p], pk, positions, d, col)
                var peak = scores[p].reduce_max() if start == lo else max(m[p], scores[p].reduce_max())
                var correction = Float32(0) if start == lo else exp((m[p] - peak) * scale)
                acc[p] *= correction
                denom[p] *= correction
                m[p] = peak
                scores[p] = exp((scores[p] - peak) * scale)
            comptime for j in range(tile):
                var index = start + j * groups + group
                if pack > 1 or index < hi:
                    var val = _load[w, width > 0](pv, positions[j], d, col)
                    comptime for p in range(pack):
                        denom[p] += scores[p][j]
                        acc[p] += scores[p][j] * val
        # Align the independent normalizers before combining contributions.
        comptime for p in range(pack):
            comptime if groups > 1:
                var peak: Float32
                comptime if lanes > WARP_SIZE:
                    peak = block.max[block_size=lanes](m[p])
                else:
                    peak = warp.max(m[p])
                var weight = exp((m[p] - peak) * scale)
                acc[p] = _merge[groups, team](acc[p] * weight)
                denom[p] = _merge[groups, team, 1](denom[p] * weight)
                m[p] = peak
            var r = base + p * heads
            if group == 0:
                _store(py, r, d, col, acc[p] / denom[p])
                if tracked and lane == 0:
                    ps[unsafe_offset=r * 3] = m[p]
                    ps[unsafe_offset=r * 3 + 1] = 1 / denom[p]

    comptime if host_panels:
        var panel = _panels(k)
        var columns = panel.unsafe_ptr()

        def host(row: Int) {imm}:
            var _, base, first = _pair[pack, 1](row, rows // pack, t, heads, s, kv_heads, False)
            _host_forward[width, pack](pq, columns, pv, py, ps, base, first, heads, kv_heads, s, tracked)

        q.device()._parallel(host, rows // pack)
        _ = panel^
    else:
        if not try_tiled[width, False](
            q, k, v, y, y, y, y, stats, heads, causal=causal, window=window, group=causal_block_size,
            write=True, second=tracked, prefix=s,
        ):
            q.node[].device.rows[block_threshold=8192](rows // pack, d * (min(window, s) if window else s), forward)
    if not tracked:
        return y^
    return q._result(
        y^, CUSTOM, [q.copy(), k.copy(), v.copy(), stats^],
        [Int(causal), window, heads, causal_block_size], vjp=_backward[width, reverse_pack, host_panels],
    )


def _backward[width: Int, pack: Int, host_panels: Bool](y: F, dy: F, inputs: List[F]) raises -> List[Optional[F]]:
    ref q = inputs[0]
    ref k = inputs[1]
    ref v = inputs[2]
    ref parents = y.node[].parents
    var need_q, need_k, need_v = parents[0][].tracked, parents[1][].tracked, parents[2][].tracked
    var dq = F.unsafe_empty(q.device(), q.shape()) if need_q else q.copy()
    var dk = F.unsafe_empty(k.device(), k.shape()) if need_k else k.copy()
    var dv = F.unsafe_empty(v.device(), v.shape()) if need_v else v.copy()
    comptime if warp_heads[width]:
        if len(inputs) == 3:
            warp_attention[width, True](q, k, v, dy, dq, dk, dv, need_q, need_k, need_v)
            return [dq^, dk^, dv^]

    # One writer per gradient row. Revisit scores in the opposite direction
    # for dK and dV, avoiding atomics, partial buffers and ordering dependence.
    ref stats = inputs[3]
    var heads = y.node[].args[2]
    var causal_block_size = y.node[].args[3]
    var t, s = q.node[].shape[1], k.node[].shape[1]
    comptime capacity = width if width else 128
    var d = width if width else q.node[].shape[2] // heads
    var kv_heads = k.node[].shape[2] // d
    var scale = Float32(1 / sqrt(Float64(d)))
    var causal, window = Bool(y.node[].args[0]), y.node[].args[1]
    var pq, pk, pv = q.unsafe_ptr(), k.unsafe_ptr(), v.unsafe_ptr()
    var py, ps, g = y.unsafe_ptr(), stats.unsafe_ptr(), dy.unsafe_ptr()
    var gq, gk, gv = dq.unsafe_ptr(), dk.unsafe_ptr(), dv.unsafe_ptr()

    def sweep[by_key: Bool]() raises {imm}:
        # Holding a query fixed gives dQ. Exchanging the two axes gives
        # dK and dV with the same score, dP and softmax derivative.
        var outer, inner = (s, t) if by_key else (t, s)
        var sources, targets = (kv_heads, heads) if by_key else (heads, kv_heads)
        var copies = heads // kv_heads if by_key else 1
        var count = (k.numel() if by_key else q.numel()) // (d * pack)

        # dK alone needs only the delta pass on the query side.
        # dV alone uses the probabilities without their derivative.
        var left_panel = q.copy()
        var right_panel = dy.copy()
        comptime if host_panels:
            if by_key or need_q:
                left_panel = _panels(q) if by_key else _panels(k)
                if not by_key or need_k:
                    right_panel = _panels(dy) if by_key else _panels(v)
        var a, b = left_panel.unsafe_ptr(), right_panel.unsafe_ptr()

        var left, right = (pq, g) if by_key else (pk, pv)

        def panel_sweep(base: Int, first: Int, delta: SIMD[.float32, pack]) {imm}:
            # Two 8 KiB panels hold P and dS. Recompute each exactly
            # once per sweep before streaming dY, Q or K in stripes.
            comptime chunk = 256
            comptime T = SIMD[.float32, 16]
            var probs = stack_allocation[chunk * pack if by_key else 1, Float32, alignment=64]()
            var coeff = stack_allocation[chunk * pack, Float32, alignment=64]()
            var unit = StaticTuple[Float32, pack](fill=1)
            for head in range(copies):
                for begin in range(0, inner, chunk):
                    var length = min(chunk, inner - begin)
                    var off = first + begin * targets + head
                    for j in range(0, length, 16):
                        var other = off + j * targets
                        var scores = _products[pack, width, 16](pk if by_key else pq, a, base, other, sources, targets)
                        var dp = StaticTuple[T, pack](fill=0)
                        if not by_key or need_k:
                            dp = _products[pack, width, 16](pv if by_key else g, b, base, other, sources, targets)
                        var peak, inv, deltas = T(0), T(0), T(0)
                        # For dK/dV the 16 lanes refer to different queries.
                        # For dQ they share the statistics of one query.
                        comptime if by_key:
                            comptime for u in range(16):
                                var offset = (other + u * targets) * 3
                                peak[u] = ps[unsafe_offset=offset]
                                inv[u] = ps[unsafe_offset=offset + 1]
                                if need_k:
                                    deltas[u] = ps[unsafe_offset=offset + 2]
                        comptime for p in range(pack):
                            comptime if not by_key:
                                var offset = (base + p * sources) * 3
                                peak, inv, deltas = T(ps[unsafe_offset=offset]), T(ps[unsafe_offset=offset + 1]), T(delta[p])
                            var weight = exp((scores[p] - peak) * scale) * inv
                            if by_key and need_v:
                                probs.unsafe_offset(p * chunk + j).unsafe_store[alignment=64](weight)
                            if not by_key or need_k:
                                var factor = weight * (dp[p] - deltas) * scale
                                coeff.unsafe_offset(p * chunk + j).unsafe_store[alignment=64](factor)
                    var add = head > 0 or begin > 0
                    if by_key and need_v:
                        _weighted_sum[width, pack, chunk, False](
                            probs, g, gv, base, off, sources, targets, length, add, False, unit, unit,
                        )
                    if not by_key or need_k:
                        _weighted_sum[width, pack, chunk, False](
                            coeff, left, gk if by_key else gq, base, off, sources, targets, length, add, False, unit, unit,
                        )

        def visit[lanes: Int](row: Int, lane: Int) {var}:
            comptime depth = 4 if width and lanes == 1 else (2 if width and pack == 1 else 1)
            comptime team = min(lanes, capacity // 8)
            comptime groups = lanes // team
            comptime w = capacity // team
            var group, rank = divmod(lane, team)
            var col = rank * w
            var pos, base, first = _pair[pack, lanes, by_key](
                row, count, outer, sources, inner, targets, causal and not window,
            )
            var lo, hi = 0, inner
            if pack == 1 and causal:
                lo, hi = _causal_range[by_key](pos, outer, inner, window, causal_block_size)

            comptime V = SIMD[.float32, w]
            comptime Tile = StaticTuple[V, pack]
            var local, paired = Tile(fill=0), Tile(fill=0)
            var acc, av = Tile(fill=0), Tile(fill=0)
            var delta = SIMD[.float32, pack](0)
            comptime for p in range(pack):
                var r = base + p * sources
                local[p] = _load[w, width > 0](pk if by_key else pq, r, d, col)
                paired[p] = _load[w, width > 0](pv if by_key else g, r, d, col)
                comptime if not by_key:
                    delta[p] = _dots[width, team](paired[p], py, StaticTuple[Int, 1](fill=r), d, col)[0]
                    if lane == 0:
                        ps[unsafe_offset=r * 3 + 2] = delta[p]
            if not by_key and not need_q:
                return
            # Evaluate a group of dot products before updating the row gradients.
            comptime Scores = SIMD[.float32, depth]
            comptime if host_panels:
                return panel_sweep(base, first, delta)
            for head in range(copies):
                for start in range(lo, hi, groups * depth):
                    var rows = StaticTuple[Int, depth](fill=0)
                    comptime for u in range(depth):
                        var index = start + u * groups + group
                        rows[u] = first + (index if pack > 1 else min(index, hi - 1)) * targets + head

                    var products = StaticTuple[Scores, pack](fill=0)
                    var weights = StaticTuple[Scores, pack](fill=0)
                    comptime for p in range(pack):
                        var scores = _dots[width, team](local[p], left, rows, d, col)
                        var dp = _dots[width, team](paired[p], right, rows, d, col)
                        var inv, deltas = Scores(0), Scores(delta[p])
                        comptime for u in range(depth):
                            var offset = (rows[u] if by_key else base + p * sources) * 3
                            scores[u] -= ps[unsafe_offset=offset]
                            if pack > 1 or start + u * groups + group < hi:
                                inv[u] = ps[unsafe_offset=offset + 1]
                            if by_key and need_k:
                                deltas[u] = ps[unsafe_offset=offset + 2]
                        weights[p] = exp(scores * scale) * inv
                        products[p] = weights[p] * (dp - deltas) * scale
                    comptime for u in range(depth):
                        if by_key and need_v:
                            var upstream = _load[w, width > 0](g, rows[u], d, col)
                            comptime for p in range(pack):
                                av[p] += weights[p][u] * upstream
                        if not by_key or need_k:
                            var key = _load[w, width > 0](left, rows[u], d, col)
                            comptime for p in range(pack):
                                acc[p] += products[p][u] * key
            comptime for p in range(pack):
                comptime if groups > 1:
                    acc[p] = _merge[groups, team](acc[p])
                    comptime if by_key:
                        av[p] = _merge[groups, team](av[p])
                if group == 0:
                    var r = base + p * sources
                    if not by_key or need_k:
                        _store(gk if by_key else gq, r, d, col, acc[p])
                    if by_key and need_v:
                        _store(gv, r, d, col, av[p])

        comptime if host_panels:
            def host(row: Int) {var}:
                visit[1](row, 0)

            q.device()._parallel(host, count)
        else:
            if not try_tiled[width, True, by_key](
                q, k, v, y, dy, dk if by_key else dq, dv, stats, heads, causal=causal, window=window, group=causal_block_size,
                write=need_k if by_key else need_q, second=by_key and need_v,
            ):
                y.node[].device.rows[block_threshold=8192](count, d * (min(window, inner) if window else inner), visit)

        _ = left_panel^
        _ = right_panel^

    if need_q or need_k:
        sweep[False]()
    if need_k or need_v:
        sweep[True]()
    return [dq^, dk^, dv^, None]
