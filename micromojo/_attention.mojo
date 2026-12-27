"""Exact online attention with linear saved state and a recomputing VJP."""

from std.math import exp, sqrt
from std.utils import StaticTuple
from max.gpu import WARP_SIZE
from max.gpu.primitives import block, warp
from .device import Ptr, _load, _merge, _store
from .tensor import CUSTOM, Tensor
from ._tiled_attention import try_tiled

comptime F = Tensor[.float32]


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
    comptime step = 8 if width else w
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


def online[width: Int, pack: Int = 1](
    q: F, k: F, v: F, causal: Bool, window: Int, heads: Int, causal_block_size: Int,
) raises -> F:
    """Pack adjacent rows only for full, unmasked tiles. Each then reuses the loaded key and value."""
    var t, s = q.node[].shape[1], k.node[].shape[1]
    comptime capacity = width if width else 128
    var d = width if width else q.node[].shape[2] // heads
    var kv_heads, rows = k.node[].shape[2] // d, q.numel() // d
    var scale = Float32(1 / sqrt(Float64(d)))
    var tracked = not q.node[].device._state[].no_grad and (q.requires_grad() or k.requires_grad() or v.requires_grad())
    var y = F.unsafe_empty(q.device(), q.shape())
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
        comptime tile = 8 if pack > 1 else (16 if lanes == 1 and width else 4)
        var col = rank * w
        var pos, base, first = _pair[pack, lanes](row, rows // pack, t, heads, s, kv_heads, causal and not window)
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

    if not try_tiled[width, False](q, k, v, y, y, y, y, stats, heads, causal=causal, write=True, second=tracked):
        q.node[].device.rows[block_threshold=8192](rows // pack, d * (min(window, s) if window else s), forward)
    if not tracked:
        return y^
    return q._result(
        y^, CUSTOM, [q.copy(), k.copy(), v.copy(), stats^],
        [Int(causal), window, heads, causal_block_size], vjp=_backward[width, min(2, pack)],
    )


def _backward[width: Int, pack: Int](y: F, dy: F, inputs: List[F]) raises -> List[Optional[F]]:
    # One writer per gradient row. Revisit scores in the opposite direction
    # for dK and dV, avoiding atomics, partial buffers and ordering dependence.
    ref q = inputs[0]
    ref k = inputs[1]
    ref v = inputs[2]
    ref stats = inputs[3]
    var heads = y.node[].args[2]
    var causal_block_size = y.node[].args[3]
    var t, s = q.node[].shape[1], k.node[].shape[1]
    comptime capacity = width if width else 128
    var d = width if width else q.node[].shape[2] // heads
    var kv_heads = k.node[].shape[2] // d
    var scale = Float32(1 / sqrt(Float64(d)))
    var causal, window = Bool(y.node[].args[0]), y.node[].args[1]
    ref parents = y.node[].parents
    var need_q, need_k, need_v = parents[0][].tracked, parents[1][].tracked, parents[2][].tracked
    var dq = F.unsafe_empty(q.device(), q.shape()) if need_q else q.copy()
    var dk = F.unsafe_empty(k.device(), k.shape()) if need_k else k.copy()
    var dv = F.unsafe_empty(v.device(), v.shape()) if need_v else v.copy()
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
            var left, right = (pq, g) if by_key else (pk, pv)
            for head in range(copies):
                for start in range(lo, hi, groups * depth):
                    var rows = StaticTuple[Int, depth](fill=0)
                    comptime for u in range(depth):
                        var index = start + u * groups + group
                        rows[u] = first + (index if pack > 1 else min(index, hi - 1)) * targets + head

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
                        var prob = exp(scores * scale) * inv
                        var coeff = prob * (dp - deltas) * scale
                        comptime for u in range(depth):
                            if by_key and need_v:
                                av[p] += prob[u] * _load[w, width > 0](g, rows[u], d, col)
                            if not by_key or need_k:
                                acc[p] += coeff[u] * _load[w, width > 0](left, rows[u], d, col)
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

        if not try_tiled[width, True, by_key](
            q, k, v, y, dy, dk if by_key else dq, dv, stats, heads, causal=causal,
            write=need_k if by_key else need_q, second=by_key and need_v,
        ):
            y.node[].device.rows[block_threshold=8192](count, d * (min(window, inner) if window else inner), visit)

    if need_q or need_k:
        sweep[False]()
    if need_k or need_v:
        sweep[True]()
    return [dq^, dk^, dv^, None]
