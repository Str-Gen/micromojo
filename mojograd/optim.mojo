"""Stateful optimizers with shared parameter handles and private update history."""

from std.math import isfinite
from .storage import _Array, MUL, AXPBY, DIV_SQRT, INV_NORM, MAT, MAT_AT, MAT_BT
from .tensor import Tensor, _LEAF


def _validate(p: Tensor, lr: Float32, wd: Float32) raises:
    if p._node[].op != _LEAF or not p._node[].tracked:
        raise Error("optimizer requires a tracked leaf parameter")
    if not isfinite(lr) or not isfinite(wd) or lr < 0 or wd < 0:
        raise Error(
            "learning rate and weight decay must be finite and nonnegative"
        )


struct AdamW:
    var _p: Tensor
    var _m: _Array
    var _v: _Array
    var _lr: Float32
    var _wd: Float32
    var _b1: Float32
    var _b2: Float32
    var _eps: Float32
    var _b1_power: Float32
    var _b2_power: Float32

    def __init__(
        out self,
        p: Tensor,
        *,
        lr: Float32 = 0.001,
        weight_decay: Float32 = 0.01,
        b1: Float32 = 0.9,
        b2: Float32 = 0.999,
        eps: Float32 = 1e-8,
    ) raises:
        _validate(p, lr, weight_decay)
        if not (
            b1 >= 0
            and b1 < 1
            and b2 >= 0
            and b2 < 1
            and eps > 0
            and isfinite(eps)
        ):
            raise Error(
                "AdamW requires betas in [0, 1) and finite positive epsilon"
            )
        self._p = p.copy()
        ref node = p._node[]
        self._m = node.data.filled(node.layout.size, 0)
        self._v = self._m.copy()
        self._lr = lr
        self._wd = weight_decay
        self._b1 = b1
        self._b2 = b2
        self._eps = eps
        self._b1_power = 1
        self._b2_power = 1

    def parameter(self) -> Tensor:
        return self._p.copy()

    def zero_grad(self):
        self._p.zero_grad()

    def step(mut self) raises:
        ref p = self._p._node[]
        var g = p.gradient()
        var bp1 = self._b1_power * self._b1
        var bp2 = self._b2_power * self._b2
        var m = self._m.binary[AXPBY](g, self._b1, 1 - self._b1)
        var v = self._v.binary[AXPBY](g.binary[MUL](g), self._b2, 1 - self._b2)
        var direction = m.scale(1 / (1 - bp1)).binary[DIV_SQRT](
            v.scale(1 / (1 - bp2)), self._eps
        )
        var next = p.dense().binary[AXPBY](
            direction, 1 - self._lr * self._wd, -self._lr
        )
        self._p.assign(Tensor(next^, self._p.shape(), False))
        self._m = m^
        self._v = v^
        self._b1_power = bp1
        self._b2_power = bp2


def _orthogonalize(
    var x: _Array, rows: Int, cols: Int, steps: Int
) raises -> _Array:
    # Evaluate the quintic on the smaller Gram matrix for rectangular weights.
    var norm_inv = x.binary[MUL](x).total()
    norm_inv = norm_inv.binary[INV_NORM](norm_inv, 1e-7)
    x = x.binary[MUL](norm_inv)
    for _ in range(steps):
        var ax: _Array
        var aax: _Array
        if rows <= cols:
            var gram = x.matmul[MAT_BT](x, rows, cols, rows)
            ax = gram.matmul[MAT](x, rows, rows, cols)
            aax = gram.matmul[MAT](ax, rows, rows, cols)
        else:
            var gram = x.matmul[MAT_AT](x, cols, rows, cols)
            ax = x.matmul[MAT](gram, rows, cols, cols)
            aax = ax.matmul[MAT](gram, rows, cols, cols)
        x = x.binary[AXPBY](ax, 3.4445, -4.775).binary[AXPBY](aax, 1, 2.0315)
    return x^


struct Muon:
    var _p: Tensor
    var _velocity: _Array
    var _lr: Float32
    var _wd: Float32
    var _momentum: Float32
    var _steps: Int
    var _nesterov: Bool

    def __init__(
        out self,
        p: Tensor,
        *,
        lr: Float32 = 0.001,
        weight_decay: Float32 = 0.1,
        momentum: Float32 = 0.95,
        ns_steps: Int = 5,
        nesterov: Bool = True,
    ) raises:
        _validate(p, lr, weight_decay)
        if len(p._node[].layout.shape) != 2:
            raise Error("Muon requires a matrix parameter")
        if ns_steps < 0 or not (momentum >= 0 and momentum < 1):
            raise Error(
                "Muon requires nonnegative steps and momentum in [0, 1)"
            )
        self._p = p.copy()
        ref node = p._node[]
        self._velocity = node.data.filled(node.layout.size, 0)
        self._lr = lr
        self._wd = weight_decay
        self._momentum = momentum
        self._steps = ns_steps
        self._nesterov = nesterov

    def parameter(self) -> Tensor:
        return self._p.copy()

    def zero_grad(self):
        self._p.zero_grad()

    def step(mut self) raises:
        ref p = self._p._node[]
        var grad = p.gradient()
        var velocity = self._velocity.binary[AXPBY](grad, self._momentum, 1)
        var update = velocity.copy()
        if self._nesterov:
            update = grad.binary[AXPBY](velocity, 1, self._momentum)
        update = _orthogonalize(
            update^, p.layout.shape[0], p.layout.shape[1], self._steps
        )
        var next = p.dense().binary[AXPBY](
            update, 1 - self._lr * self._wd, -self._lr
        )
        self._p.assign(Tensor(next^, self._p.shape(), False))
        self._velocity = velocity^
