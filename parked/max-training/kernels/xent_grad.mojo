"""Fused softmax cross-entropy gradient, registered as a MAX custom op."""

import extensibility
from extensibility import Coord, InputTensor, OutputTensor, foreach
from max.gpu.host import DeviceContext
from std.math import exp


@extensibility.register("xent_grad")
struct XentGrad:
    """Gradient of mean cross-entropy: (softmax(logits) - onehot) / batch."""

    @staticmethod
    def execute[
        target: StaticString
    ](
        grad: OutputTensor[dtype=.float32, rank=2, static_spec=_],
        logits: InputTensor[dtype=.float32, rank=2, static_spec=_],
        labels: InputTensor[dtype=.int32, rank=1, static_spec=_],
        ctx: DeviceContext,
    ) raises:
        var classes = logits.dim_size(1)
        var scale = 1.0 / Float32(logits.dim_size(0))

        def element[width: Int](
            idx: Coord[...]
        ) {var logits, var labels, var classes, var scale} -> SIMD[.float32, width]:
            var row = Int(idx[0])
            var col = Int(idx[1])
            var peak = logits.load[1](Coord(row, 0))[0]
            for c in range(1, classes):
                peak = max(peak, logits.load[1](Coord(row, c))[0])
            var total: Float32 = 0
            for c in range(classes):
                total += exp(logits.load[1](Coord(row, c))[0] - peak)
            var label = Int(labels.load[1](Coord(row))[0])
            var p = exp(logits.load[1](Coord(row, col))[0] - peak) / total
            var hit: Float32 = 1.0 if col == label else 0.0
            return SIMD[.float32, width]((p - hit) * scale)

        foreach[target=target, simd_width=1](element, grad, ctx)
