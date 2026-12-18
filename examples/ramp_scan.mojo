"""Extend the tensor API with a fused selective recurrence and its reverse rule.

Each worker carries an independent state through time. This trades the
parallel tree's logarithmic depth for two launches and no intermediate tree.
"""

from layout import Coord
from micromojo import Tensor

comptime F = Tensor[.float32]


def _sweep[reverse: Bool](a: F, b: F, y: F, dy: F, da: F, db: F) raises:
    var length = a.shape()[1]
    var lanes = a.numel() // length
    var width = lanes // a.shape()[0]
    var decay, data, states = a.unsafe_ptr(), b.unsafe_ptr(), y.unsafe_ptr()
    var seed, grad_a, grad_b = dy.unsafe_ptr(), da.unsafe_ptr(), db.unsafe_ptr()

    def scan[w: Int](lane: Int) {var}:
        # SAFETY: this worker owns w adjacent features of a single batch.
        var first = lane // width * length * width + lane % width
        var carry = SIMD[.float32, w](0)
        for step in range(length):
            var t = length - step - 1 if reverse else step
            var i = first + t * width
            var coeff = decay.unsafe_offset(i).unsafe_load[width=w]()
            comptime if reverse:
                # The next state contributes a[t+1] * grad[t+1] to this one.
                var grad = seed.unsafe_offset(i).unsafe_load[width=w]() + carry
                var previous = SIMD[.float32, w](0)
                if t:
                    previous = states.unsafe_offset(i - width).unsafe_load[width=w]()
                grad_a.unsafe_offset(i).unsafe_store(grad * previous)
                grad_b.unsafe_offset(i).unsafe_store(grad)
                carry = coeff * grad
            else:
                carry = coeff * carry + data.unsafe_offset(i).unsafe_load[width=w]()
                states.unsafe_offset(i).unsafe_store(carry)

    def block[w: Int, alignment: Int = 1](c: Coord) {var}:
        var lane = Int(c[0])
        if w == 1 or lane % width + w <= width:
            scan[w](lane)
        else:
            for j in range(w):
                scan[1](lane + j)

    a.device().launch(lanes, block, cost=length * 4)


def _backward(y: F, dy: F, inputs: List[F]) raises -> List[Optional[F]]:
    var da = F.unsafe_empty(y.device(), y.shape())
    var db = F.unsafe_empty(y.device(), y.shape())
    _sweep[True](inputs[0], inputs[1], y, dy, da, db)
    return [da^, db^]


def selective_scan(a: F, b: F) raises -> F:
    """All states of y[t] = a[t] * y[t-1] + b[t] along axis 1, starting from zero."""
    if a.shape() != b.shape() or a.ndim() < 2 or not a.numel() or a.device() != b.device():
        raise Error("scan needs matching nonempty [batch, time, ...] tensors on one device")
    var y = F.unsafe_empty(a.device(), a.shape())
    _sweep[False](a, b, y, y, a, b)
    return y.with_vjp([a.copy(), b.copy()], _backward)
