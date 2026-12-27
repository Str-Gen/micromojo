"""Last-axis normalization and classification with row-local reductions."""

from std.sys import simd_width_of
from std.math import ceildiv, exp, log, sqrt
from max.gpu import WARP_SIZE
from max.gpu.primitives import warp
from .device import Ptr, ptr
from .tensor import CUSTOM, EXP, MAX, MUL, SQUARE, SUM, Tensor, _reduce_row

comptime F = Tensor[.float32]
comptime I = Tensor[.int32]
comptime LOG_PROBS, RMS, LAYER, L2, PROBS = 0, 1, 2, 3, 4


@inline(.always)
def _warp_norm[kind: Int, lanes: Int, backward: Bool](
    src: Ptr[.float32], seed: Ptr[.float32], dst: Ptr[.float32], inv: Ptr[.float32],
    row: Int, lane: Int, cols: Int, factor: Float32, epsilon: Float32 = 0, save: Bool = False,
) -> Bool:
    # Keep one full row in registers across both reductions and the store.
    # Every row starts at a multiple of the vector's alignment.
    comptime if lanes > 1 and lanes == WARP_SIZE and kind != LOG_PROBS and kind != PROBS:
        comptime for i in range(2):
            comptime w = 2 << i
            if cols == lanes * w:
                var off = row * cols + lane * w
                var x = src.unsafe_offset(off).unsafe_load[width=w, alignment=4 * w]()
                comptime if backward:
                    var g = seed.unsafe_offset(off).unsafe_load[width=w, alignment=4 * w]()
                    var dot = warp.sum((x * g).reduce_add()) * factor
                    var mean = warp.sum(g.reduce_add()) * factor if kind == LAYER else Float32(0)
                    x = (g - mean - dot * x) * inv[unsafe_offset=row]
                else:
                    comptime if kind == LAYER:
                        x -= warp.sum(x.reduce_add()) * factor
                    var scale = 1 / sqrt(warp.sum((x * x).reduce_add()) * factor + epsilon)
                    if save and lane == 0:
                        inv[unsafe_offset=row] = scale
                    x *= scale
                dst.unsafe_offset(off).unsafe_store[alignment=4 * w](x)
                return True
    return False


def normalize[kind: Int](x: F, eps: Float64 = 0) raises -> F:
    var cols = x.node[].shape[x.ndim() - 1]
    if cols == 0:
        raise Error("cannot normalize an empty axis")
    var rows = x.numel() // cols
    var y = F.unsafe_empty(x.device(), x.shape())
    comptime probability = kind == LOG_PROBS or kind == PROBS
    var save = not probability and x.requires_grad() and not x.node[].device._state[].no_grad
    var stats = F.unsafe_empty(x.device(), [rows]) if save else y.copy()
    var src, dst, inv = x.unsafe_ptr(), y.unsafe_ptr(), stats.unsafe_ptr()
    var epsilon, factor = Float32(eps), Float32(1) if kind == L2 else 1 / Float32(cols)

    def body[lanes: Int](row: Int, lane: Int) {var}:
        if _warp_norm[kind, lanes, False](src, src, dst, inv, row, lane, cols, factor, epsilon, save):
            return
        var start, shift = row * cols, Float32(0)
        var scale: Float32
        comptime if probability:
            shift = _reduce_row[MAX, lanes](src, start, cols, lane, src)
            var total = _reduce_row[EXP, lanes](src, start, cols, lane, src, shift)
            scale = log(total) if kind == LOG_PROBS else 1 / total
        else:
            comptime if kind == LAYER:
                shift = _reduce_row[SUM, lanes](src, start, cols, lane, src) * factor
            scale = 1 / sqrt(_reduce_row[SQUARE, lanes](src, start, cols, lane, src, shift) * factor + epsilon)
            if save and lane == 0:
                inv[unsafe_offset=row] = scale
        for i in range(start + lane, start + cols, lanes):
            var a = src[unsafe_offset=i] - shift
            dst[unsafe_offset=i] = a - scale if kind == LOG_PROBS else (exp(a) if kind == PROBS else a) * scale

    x.node[].device.rows[block_threshold=2048, wide=True](rows, cols * 4, body)
    var parents: List[F] = [x.copy(), stats^] if save else [x.copy()]
    return x._result(y^, CUSTOM, parents, vjp=_norm_backward[kind])


def _norm_backward[kind: Int](y: F, g: F, inputs: List[F]) raises -> List[Optional[F]]:
    var cols = y.node[].shape[y.ndim() - 1]
    var dx = F.unsafe_empty(y.device(), y.shape())
    var src, seed, dst = y.unsafe_ptr(), g.unsafe_ptr(), dx.unsafe_ptr()
    var inv = inputs[len(inputs) - 1].unsafe_ptr()
    var factor = Float32(1) if kind == L2 or kind == PROBS else 1 / Float32(cols)

    def body[lanes: Int](row: Int, lane: Int) {var}:
        if _warp_norm[kind, lanes, True](src, seed, dst, inv, row, lane, cols, factor):
            return
        var start = row * cols
        comptime if kind == LOG_PROBS:
            var total = _reduce_row[SUM, lanes](seed, start, cols, lane, seed)
            for i in range(start + lane, start + cols, lanes):
                dst[unsafe_offset=i] = seed[unsafe_offset=i] - exp(src[unsafe_offset=i]) * total
        else:
            var dot, mean = _reduce_row[MUL, lanes](src, start, cols, lane, seed) * factor, Float32(0)
            comptime if kind == LAYER:
                mean = _reduce_row[SUM, lanes](seed, start, cols, lane, seed) * factor
            for i in range(start + lane, start + cols, lanes):
                var p, grad = src[unsafe_offset=i], seed[unsafe_offset=i]
                dst[unsafe_offset=i] = (grad - dot) * p if kind == PROBS else (grad - mean - dot * p) * inv[unsafe_offset=row]

    y.node[].device.rows[block_threshold=2048, wide=True](y.numel() // cols, cols * 4, body)
    return [dx^] if kind == LOG_PROBS or kind == PROBS else [dx^, None]


def nll(x: F, labels: I) raises -> F:
    """One integer target per row. Preserve one_hot's zero for out-of-range labels."""
    var cols, rows = x.node[].shape[x.ndim() - 1], labels.numel()
    if x.device() != labels.device() or not rows or not cols:
        raise Error("cross entropy needs nonempty logits and labels on one device")
    var losses = F.unsafe_empty(x.device(), [rows])
    var save = x.requires_grad() and not x.node[].device._state[].no_grad
    var stats = F.unsafe_empty(x.device(), [rows, 2]) if save else losses.copy()
    var src, target = x.unsafe_ptr(), labels.unsafe_ptr()
    var dst, cache = losses.unsafe_ptr(), stats.unsafe_ptr()

    def body[lanes: Int](row: Int, lane: Int) {var}:
        var start = row * cols
        var shift = _reduce_row[MAX, lanes](src, start, cols, lane, src)
        var total = _reduce_row[EXP, lanes](src, start, cols, lane, src, shift)
        if lane == 0:
            var label, value = Int(target[unsafe_offset=row]), Float32(0)
            if 0 <= label < cols:
                value = (shift - src[unsafe_offset=start + label]) + log(total)
            dst[unsafe_offset=row] = value / Float32(rows)
            if save:
                cache[unsafe_offset=row * 2] = shift
                cache[unsafe_offset=row * 2 + 1] = 1 / total

    x.node[].device.rows[block_threshold=2048, wide=True](rows, cols * 5, body)
    var loss = losses.sum()
    if not save:
        return loss^
    return x._result(loss^, CUSTOM, [x.copy(), stats^], vjp=_nll_backward, indices=labels.node.copy())


def _nll_backward(loss: F, g: F, inputs: List[F]) raises -> List[Optional[F]]:
    ref x = inputs[0]
    var cols = x.node[].shape[x.ndim() - 1]
    var rows = x.numel() // cols
    var dx = F.unsafe_empty(x.device(), x.shape())
    var target = ptr(loss.node[].indices.value()[].buf)
    var cache, seed = inputs[1].unsafe_ptr(), g.unsafe_ptr()
    var src, dst = x.unsafe_ptr(), dx.unsafe_ptr()
    # Each gradient needs just its logit and two saved statistics.
    var parts = ceildiv(cols, 512) if x.node[].device.is_gpu else 1

    def body[lanes: Int](index: Int, lane: Int) {var}:
        var row, part_id = divmod(index, parts)
        var label = Int(target[unsafe_offset=row])
        var shift, inv = cache[unsafe_offset=row * 2], cache[unsafe_offset=row * 2 + 1]
        var scale = seed[] / Float32(rows) if 0 <= label < cols else Float32(0)
        var j = lane + part_id * lanes
        # Keep the exponential vectorized on CPU, with one scalar tail.
        comptime for part in range(2 if lanes == 1 else 1):
            comptime w = simd_width_of[DType.float32]() if lanes == 1 and not part else 1
            while j + w <= cols:
                var i = row * cols + j
                var p = exp(src.unsafe_offset(i).unsafe_load[width=w]() - shift) * inv
                if j <= label < j + w:
                    p[label - j] -= 1
                dst.unsafe_offset(i).unsafe_store(p * scale)
                j += w * lanes * parts

    x.node[].device.rows(rows * parts, cols * 4 // parts, body)
    return [dx^, None]
