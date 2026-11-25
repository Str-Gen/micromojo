"""Deferred FP32 forward graphs lowered through eager Tensor kernels."""

from std.memory import ArcPointer

from .layout import Slice, _Layout, _expand, _permute, _size, _slice
from .pointwise import RECIPROCAL
from .reduction import _Reduction, _all_axes
from .storage import (
    GPU,
    ADD,
    MAT,
    MUL,
    RELU,
    SUB,
    _broadcast_shape,
    _check_device,
)
from .tensor import Tensor, _MatmulShape

comptime _SUM = 50
comptime _CLONE = 51
comptime _ASSIGN = 52


struct _Expression:
    # Each result has a dense backing tensor. Operand layouts index that backing.
    var op: Int
    var inputs: List[Tuple[ArcPointer[Self], _Layout]]
    var sum_axes: List[Int]
    var keepdim: Bool
    var value: Optional[Tensor]

    def __init__(out self, var value: Tensor):
        self.op = 0
        self.inputs = []
        self.sum_axes = []
        self.keepdim = False
        self.value = value^

    def __init__(
        out self, op: Int, var inputs: List[Tuple[ArcPointer[Self], _Layout]]
    ):
        self.op = op
        self.inputs = inputs^
        self.sum_axes = []
        self.keepdim = False
        self.value = None

    def _view(self, layout: _Layout) raises -> Tensor:
        if case .Some(value) = self.value:
            return value._view(layout.copy())
        raise Error("expression input has not been realized")

    def _operand(self, index: Int) raises -> Tensor:
        return self.inputs[index][0][]._view(self.inputs[index][1])

    def _execute(self) raises -> Tensor:
        match self.op:
            case == ADD:
                return self._operand(0) + self._operand(1)
            case == SUB:
                return self._operand(0) - self._operand(1)
            case == MUL:
                return self._operand(0) * self._operand(1)
            case == MAT:
                return self._operand(0).matmul(self._operand(1))
            case == RECIPROCAL:
                return self._operand(0).reciprocal()
            case == RELU:
                return self._operand(0).relu()
            case == _SUM:
                return self._operand(0).sum(self.sum_axes, keepdim=self.keepdim)
            case == _CLONE:
                return self._operand(0).clone()
            case == _ASSIGN:
                # Older expressions can still read the previous allocation.
                if case .Some(previous) = self.inputs[0][0][].value:
                    var next_value = previous.clone()
                    next_value._view(self.inputs[0][1].copy()).assign(
                        self._operand(1)
                    )
                    return next_value^
                raise Error("assignment destination has not been realized")
            case _:
                raise Error("unknown deferred expression")


@fieldwise_init
struct _Binding:
    var current: ArcPointer[_Expression]
    var device: Optional[GPU]


struct DeferredTensor(Copyable):
    """An opt-in FP32 forward graph with explicit realization.

    Construct from an eager tensor to snapshot its logical values. Views and
    handle copies follow assignments to their shared binding. Operations
    capture the versions visible when they are recorded.
    """

    var _binding: ArcPointer[_Binding]
    var _layout: _Layout

    def __init__(out self, source: Tensor) raises:
        var snapshot = source.detach().clone()
        self._layout = snapshot._node[].layout.copy()
        var device = snapshot._node[].data.buffer.device.copy()
        self._binding = ArcPointer(
            _Binding(ArcPointer(_Expression(snapshot^)), device^)
        )

    def __init__(out self, binding: ArcPointer[_Binding], var layout: _Layout):
        self._binding = binding.copy()
        self._layout = layout^

    def shape(self) -> List[Int]:
        return self._layout.shape.copy()

    def dtype(self) -> DType:
        return .float32

    def is_gpu(self) -> Bool:
        return Bool(self._binding[].device)

    def is_realized(self) -> Bool:
        """Report whether the current backing expression has a cached value."""
        return Bool(self._binding[].current[].value)

    def _capture(self) -> Tuple[ArcPointer[_Expression], _Layout]:
        return (self._binding[].current.copy(), self._layout.copy())

    def _result(self, var expr: _Expression, var layout: _Layout) -> Self:
        var binding = ArcPointer(
            _Binding(ArcPointer(expr^), self._binding[].device.copy())
        )
        return Self(binding, layout^)

    def _binary[op: Int](self, other: Self) raises -> Self:
        _check_device(self._binding[].device, other._binding[].device)
        var shape = _broadcast_shape(self._layout.shape, other._layout.shape)
        var size = _size(shape)
        return self._result(
            _Expression(op, [self._capture(), other._capture()]),
            _Layout(shape^, size),
        )

    def __add__(self, other: Self) raises -> Self:
        return self._binary[ADD](other)

    def __sub__(self, other: Self) raises -> Self:
        return self._binary[SUB](other)

    def __mul__(self, other: Self) raises -> Self:
        return self._binary[MUL](other)

    def __truediv__(self, other: Self) raises -> Self:
        return self * other.reciprocal()

    def matmul(self, other: Self) raises -> Self:
        _check_device(self._binding[].device, other._binding[].device)
        var plan = _MatmulShape(self._layout.shape, other._layout.shape)
        return self._result(
            _Expression(MAT, [self._capture(), other._capture()]),
            _Layout(plan.output.copy(), plan.size),
        )

    def __matmul__(self, other: Self) raises -> Self:
        return self.matmul(other)

    def _unary[op: Int](self) -> Self:
        return self._result(
            _Expression(op, [self._capture()]),
            _Layout(self.shape(), self._layout.size),
        )

    def reciprocal(self) -> Self:
        return self._unary[RECIPROCAL]()

    def relu(self) -> Self:
        return self._unary[RELU]()

    def clone(self) -> Self:
        """Record an independent copy of the current logical values."""
        return self._unary[_CLONE]()

    def contiguous(self) -> Self:
        """Record a row-major copy when the logical view needs gathering."""
        if self._layout.contiguous():
            return self.copy()
        return self.clone()

    def reshape(self, var shape: List[Int]) raises -> Self:
        return Self(self._binding, self._layout.reshaped(shape^))

    def permute(self, order: List[Int]) raises -> Self:
        var movement = _permute(self._layout, order)
        return Self(self._binding, movement.forward.copy())

    def slice(self, slices: List[Slice]) raises -> Self:
        var movement = _slice(self._layout, slices)
        return Self(self._binding, movement.forward.copy())

    def expand(self, var shape: List[Int]) raises -> Self:
        return Self(self._binding, _expand(self._layout, shape^))

    def sum(self, *, keepdim: Bool = False) raises -> Self:
        return self.sum(_all_axes(len(self._layout.shape)), keepdim=keepdim)

    def sum(self, axis: Int, *, keepdim: Bool = False) raises -> Self:
        return self.sum(axes=[axis], keepdim=keepdim)

    def sum(self, axes: List[Int], *, keepdim: Bool = False) raises -> Self:
        var plan = _Reduction(self._layout.shape, axes, keepdim)
        if plan.size == self._layout.size:
            return self.reshape(plan.shape.copy())
        var expr = _Expression(_SUM, [self._capture()])
        expr.sum_axes = axes.copy()
        expr.keepdim = keepdim
        return self._result(expr^, _Layout(plan.shape.copy(), plan.size))

    def assign(self, source: Self) raises:
        """Record a broadcast write through this handle or view."""
        if (
            Pointer(to=self._binding[]) == Pointer(to=source._binding[])
            and self._layout.shape == source._layout.shape
            and self._layout.offset == source._layout.offset
            and self._layout.maps == source._layout.maps
        ):
            return
        _check_device(self._binding[].device, source._binding[].device)
        if (
            _broadcast_shape(self._layout.shape, source._layout.shape)
            != self._layout.shape
        ):
            raise Error("assignment source cannot broadcast to the destination")

        # Reuse eager assignment's logical write order for repeated addresses.
        self._binding[].current = ArcPointer(
            _Expression(_ASSIGN, [self._capture(), source._capture()])
        )

    def realize(self) raises -> Self:
        """Cache the current expression and retain this tensor's logical view.
        """
        if self.is_realized():
            return self.copy()
        var pending = List[Tuple[ArcPointer[_Expression], Bool]]()
        pending.append((self._binding[].current.copy(), False))
        while pending:
            var entry = pending.pop()
            ref node = entry[0][]
            if node.value:
                continue
            if entry[1]:
                node.value = node._execute()
                # The cached allocation owns the result independently of its inputs.
                node.inputs.clear()
                node.sum_axes.clear()
                continue
            pending.append((entry[0].copy(), True))
            for index in reversed(range(len(node.inputs))):
                pending.append((node.inputs[index][0].copy(), False))
        return self.copy()

    def _realized_view(self) raises -> Tensor:
        _ = self.realize()
        return self._binding[].current[]._view(self._layout)

    def to_tensor(self) raises -> Tensor:
        """Realize and export an independent, untracked eager tensor."""
        return self._realized_view().clone()

    def values(self) raises -> List[Float32]:
        return self._realized_view().values()

    def item(self) raises -> Float32:
        if self._layout.size != 1:
            raise Error("item requires exactly one element")
        return self._realized_view().item()
