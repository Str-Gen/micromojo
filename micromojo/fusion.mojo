"""Fuse one- and two-input expressions with their partial derivatives at compile time."""

from std.math import ceildiv, cos, exp, log1p, sin
from layout import Coord
from .tensor import CUSTOM, MUL, SUM, Tensor, _bias, _row_fold, _tanh


@fieldwise_init
struct Dual[dt: DType, w: Int](TrivialRegisterPassable):
    """A vector of values and their local derivatives with respect to one input."""

    comptime V = SIMD[Self.dt, Self.w]
    var value: Self.V
    var slope: Self.V

    def __add__(self, x: Self) -> Self:
        return Self(self.value + x.value, self.slope + x.slope)

    def __add__(self, x: Scalar[Self.dt]) -> Self:
        return Self(self.value + x, self.slope)

    def __sub__(self, x: Self) -> Self:
        return Self(self.value - x.value, self.slope - x.slope)

    def __neg__(self) -> Self:
        return Self(-self.value, -self.slope)

    def __rsub__(self, x: Scalar[Self.dt]) -> Self:
        return Self(x - self.value, -self.slope)

    def __mul__(self, x: Self) -> Self:
        return Self(self.value * x.value, self.slope * x.value + self.value * x.slope)

    def __mul__(self, x: Scalar[Self.dt]) -> Self:
        return Self(self.value * x, self.slope * x)

    def relu(self) -> Self:
        return Self(max(self.value, Self.V(0)), self.value.gt(Self.V(0)).select(self.slope, Self.V(0)))

    def exp(self) -> Self:
        comptime assert Self.dt.is_floating_point()
        var y = exp(self.value)
        return Self(y, self.slope * y)

    def sin(self) -> Self:
        comptime assert Self.dt.is_floating_point()
        return Self(sin(self.value), self.slope * cos(self.value))

    def cos(self) -> Self:
        comptime assert Self.dt.is_floating_point()
        return Self(cos(self.value), -self.slope * sin(self.value))

    def tanh(self) -> Self:
        comptime assert Self.dt.is_floating_point()
        var y = _tanh(self.value)
        return Self(y, self.slope * (1 - y * y))

    def sigmoid(self) -> Self:
        comptime assert Self.dt.is_floating_point()
        var z = exp(-abs(self.value))
        var inv = 1 / (1 + z)
        return Self(self.value.ge(Self.V(0)).select(inv, z * inv), self.slope * z * inv * inv)

    def softplus(self) -> Self:
        comptime assert Self.dt.is_floating_point()
        return Self(max(self.value, Self.V(0)) + log1p(exp(-abs(self.value))), self.slope * self.sigmoid().value)


comptime Expression = def[dt: DType, w: Int](Dual[dt, w]) thin -> Dual[dt, w]

comptime Binary = def[dt: DType, w: Int](Dual[dt, w], Dual[dt, w]) thin -> Dual[dt, w]


def _lift[f: Expression, dt: DType, w: Int](x: Dual[dt, w], unused: Dual[dt, w]) -> Dual[dt, w]:
    return f[dt, w](x)


def _map[f: Binary, backward: Bool, dt: DType, *, bias: Bool = False](
    inputs: List[Tensor[dt]], g: Tensor[dt], left: Tensor[dt], right: Tensor[dt],
    need_a: Bool = True, need_b: Bool = False,
) raises:
    ref x = inputs[0]
    var src, other = x.unsafe_ptr(), inputs[len(inputs) - 1].unsafe_ptr()
    var seed, dst, second = g.unsafe_ptr(), left.unsafe_ptr(), right.unsafe_ptr()
    var cols = inputs[1].numel() if bias else 1
    var reduced = g.numel() < x.numel()
    var inv = (1 / Float64(x.numel())).cast[dt]() if reduced else Scalar[dt](1)

    def body[w: Int, al: Int = 1](c: Coord) {var}:
        var i = Int(c[0])
        # Each lane owns its outputs. The compiler eliminates unused values
        # and shares common subexpressions between the two partials.
        comptime V = SIMD[dt, w]
        comptime D = Dual[dt, w]
        var a = src.unsafe_offset(i).unsafe_load[width=w]()
        var b = _bias[w](other, i, cols) if bias else other.unsafe_offset(i).unsafe_load[width=w]()
        comptime if bias:
            a += b
        comptime if backward:
            var dy = V(seed[] * inv) if reduced else seed.unsafe_offset(i).unsafe_load[width=w]()
            if need_a:
                var da = f[dt, w](D(a, V(1)), D(b, V(0))).slope
                dst.unsafe_offset(i).unsafe_store(da * dy)
            if need_b:
                var db = f[dt, w](D(a, V(0)), D(b, V(1))).slope
                second.unsafe_offset(i).unsafe_store(db * dy)
        else:
            dst.unsafe_offset(i).unsafe_store(_value[f, dt, w](a, b))

    x.node[].device.launch[dt, gpu_width=4, cpu_vectors=8](x.numel(), body)


def _backward[f: Binary, dt: DType, bias: Bool](
    y: Tensor[dt], g: Tensor[dt], inputs: List[Tensor[dt]]
) raises -> List[Optional[Tensor[dt]]]:
    ref parents = y.node[].parents
    var a = bias or parents[0][].tracked
    var b = not bias and len(parents) == 2 and parents[1][].tracked
    var da = Tensor[dt].unsafe_empty(y.device(), inputs[0].shape()) if a else g.copy()
    var db = Tensor[dt].unsafe_empty(y.device(), inputs[0].shape()) if b else g.copy()
    _map[f, True, bias=bias](inputs, g, da, db, a, b)
    # A bias shares the input derivative. Reduce that same buffer once.
    if bias and parents[1][].tracked:
        db = da._sum_to(inputs[1].node[].shape)
    return [da^] if len(parents) == 1 else [da^, db^]


def _value[f: Binary, dt: DType, w: SIMDLength](a: SIMD[dt, w], b: SIMD[dt, w]) -> SIMD[dt, w]:
    comptime D = Dual[dt, Int(w)]
    return f[dt, Int(w)](D(a, 0), D(b, 0)).value


def _forward[f: Binary, mean: Bool, dt: DType, *, bias: Bool = False](inputs: List[Tensor[dt]]) raises -> Tensor[dt]:
    ref x = inputs[0]
    var y: Tensor[dt]
    comptime if mean:
        var n = x.numel()
        if not n:
            raise Error("mean of an empty expression")
        var parts = ceildiv(n, 1024)
        var s = Tensor[dt].unsafe_empty(x.device(), [parts])
        _row_fold[MUL, combine=_value[f, dt, ...]](
            x.node[].device, s.node[].buf[], x.node[].buf[], inputs[len(inputs) - 1].node[].buf[], 1, n, parts,
        )
        y = s._fold[SUM]([0], 1 / Float64(n)).reshape([])
    else:
        y = Tensor[dt].unsafe_empty(x.device(), x.shape())
        _map[f, False, bias=bias](inputs, x, y, y)
    return x._result(y^, CUSTOM, inputs, vjp=_backward[f, dt, bias])


def fused[f: Expression, dt: DType, *, mean: Bool = False](
    x: Tensor[dt], *, bias: Optional[Tensor[dt]] = None,
) raises -> Tensor[dt]:
    """Evaluate f(x + bias) with an optional last-axis bias and optional mean."""
    if case .some(b) = bias:
        if b.ndim() != 1 or not x.ndim() or b.numel() != x.node[].shape[x.ndim() - 1] or x.device() != b.device():
            raise Error("bias must match the last axis and device")
        comptime if mean:
            return _forward[_lift[f, ...], mean, dt]([x + b])
        return _forward[_lift[f, ...], False, dt, bias=True]([x.copy(), b.copy()])
    return _forward[_lift[f, ...], mean, dt]([x.copy()])


def fused[f: Binary, dt: DType, *, mean: Bool = False](x: Tensor[dt], y: Tensor[dt]) raises -> Tensor[dt]:
    """Evaluate f and optionally its mean. Compute both partials in one reverse pass."""
    x._check_match(y)
    return _forward[f, mean, dt]([x.copy(), y.copy()])
