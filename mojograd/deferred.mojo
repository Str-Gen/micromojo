"""Versioned FP32 expressions, scheduling, and first-order differentiation."""

from std.collections import Set
from std.math import isfinite
from std.memory import ArcPointer
from std.time import perf_counter_ns

from .layout import Slice, _Layout, _expand, _permute, _size, _slice
from .pointwise import RECIPROCAL, SQRT
from .reduction import _Reduction, _all_axes, _swap_last_axes
from .storage import (
    GPU,
    GPUExecutionStats,
    ADD,
    MAT,
    MUL,
    RELU,
    RELU_BACK,
    _Array,
    _FUSION_STEPS,
    _run_fused_pointwise,
    SUB,
    _broadcast_shape,
    _check_device,
    _same_device,
)
from .tensor import (
    CustomKernel,
    Tensor,
    _MatmulShape,
    _kept_axes,
    _matrix_shape,
    _take_adjoint,
)

comptime _SUM = 50
comptime _CLONE = 51
comptime _ASSIGN = 52
comptime _REPLACE = 53
comptime _FILL = 54
comptime _VIEW_ADJOINT = 55
comptime _ARGUMENT = 56
comptime _CUSTOM_CALL = 57
comptime _CUSTOM_ADJOINT = 58
comptime _TRANSFER = 59


@fieldwise_init
struct ScheduleStats(Copyable):
    """Materialized expressions and fused pointwise regions in one realization.
    """

    var expressions: Int
    var fused_regions: Int
    var fused_operations: Int


@fieldwise_init
struct GraphValue(Copyable):
    """A logical view of a node in the current graph snapshot."""

    var node: Int
    var _layout: _Layout

    def shape(self) -> List[Int]:
        return self._layout.shape.copy()

    def backing_position(self, index: Int) raises -> Int:
        """Map a flat logical index to its backing element, or -1 for padding.
        """
        if index < 0 or index >= self._layout.size:
            raise Error("graph view index is out of bounds")
        return self._layout.position(index)


@fieldwise_init
struct GraphNode(Copyable):
    var operation: String
    var name: String
    var shape: List[Int]
    var inputs: List[GraphValue]
    var realized: Bool
    var tracked: Bool


@fieldwise_init
struct GraphSchedule(Copyable):
    """A graph and its pending dispatch groups in dependency order.

    Nodes have snapshot-local indices in topological order. A fused group
    starts with its root and lists the operations it inlines.
    """

    var nodes: List[GraphNode]
    var outputs: List[GraphValue]
    var groups: List[List[Int]]


@fieldwise_init
struct ProfileStep(Copyable):
    var name: String
    var expressions: Int
    var elapsed_ns: Int


@fieldwise_init
struct RealizationProfile(Copyable):
    var schedule: ScheduleStats
    var steps: List[ProfileStep]
    var gpu_before: Optional[GPUExecutionStats]
    var gpu_after: Optional[GPUExecutionStats]


struct _Expression:
    # Each result has a dense backing tensor. Operand layouts index that backing.
    var op: Int
    var shape: List[Int]
    var size: Int
    var tracked: Bool
    var fill: Float32
    var projection: Optional[_Layout]
    var inputs: List[Tuple[ArcPointer[Self], _Layout]]
    var sum_axes: List[Int]
    var keepdim: Bool
    var value: Optional[Tensor]
    var custom: Optional[CustomKernel]
    var custom_input: Int
    var device: Optional[GPU]

    def __init__(out self, var value: Tensor, tracked: Bool):
        self = Self(0, [], value._node[].layout)
        self.tracked = tracked
        self.device = value.device()
        self.value = value^

    def __init__(
        out self,
        op: Int,
        var inputs: List[Tuple[ArcPointer[Self], _Layout]],
        layout: _Layout,
    ):
        self.op = op
        self.shape = layout.shape.copy()
        self.size = layout.size
        self.tracked = False
        for input in inputs:
            self.tracked = self.tracked or input[0][].tracked
        self.inputs = inputs^
        self.fill = 0
        self.projection = None
        self.sum_axes = []
        self.keepdim = False
        self.value = None
        self.custom = None
        self.custom_input = -1
        self.device = None

    def _with_inputs(
        self, var inputs: List[Tuple[ArcPointer[Self], _Layout]]
    ) -> Self:
        var node = Self(self.op, inputs^, _Layout(self.shape.copy(), self.size))
        node.tracked = self.tracked
        node.fill = self.fill
        node.projection = self.projection.copy()
        node.sum_axes = self.sum_axes.copy()
        node.keepdim = self.keepdim
        node.value = self.value.copy()
        node.custom = self.custom.copy()
        node.custom_input = self.custom_input
        node.device = self.device.copy()
        return node^

    def operation(self) -> String:
        if self.op == 0:
            return "value"
        if self.op == ADD:
            return "add"
        if self.op == SUB:
            return "sub"
        if self.op == MUL:
            return "mul"
        if self.op == MAT:
            return "matmul"
        if self.op == RECIPROCAL:
            return "reciprocal"
        if self.op == SQRT:
            return "sqrt"
        if self.op == RELU:
            return "relu"
        if self.op == RELU_BACK:
            return "relu_adjoint"
        if self.op == _FILL:
            return "fill"
        if self.op == _VIEW_ADJOINT:
            return "view_adjoint"
        if self.op == _REPLACE:
            return "replace"
        if self.op == _SUM:
            return "sum"
        if self.op == _CLONE:
            return "clone"
        if self.op == _ASSIGN:
            return "assign"
        if self.op == _ARGUMENT:
            return "argument"
        if self.op == _CUSTOM_CALL:
            return "custom"
        if self.op == _CUSTOM_ADJOINT:
            return "custom_adjoint"
        if self.op == _TRANSFER:
            return "transfer"
        return "unknown"

    def name(self) -> String:
        if case .Some(kernel) = self.custom:
            if self.op == _CUSTOM_ADJOINT:
                return String(t"{kernel.name}.adjoint[{self.custom_input}]")
            return kernel.name.copy()
        return self.operation()

    def key(self) -> Int:
        return Int(Pointer(to=self))

    def differentiable(self) -> Bool:
        return self.tracked and self.op != _ASSIGN and self.op != _REPLACE

    def pointwise(self) -> Bool:
        if self.size == 0:
            return False
        match self.op:
            case == ADD | == SUB | == MUL | == RELU | == RECIPROCAL | == RELU_BACK:
                for input in self.inputs:
                    # Only scalar and linear element indexing in this kernel.
                    if input[1].size != 1 and input[1].shape != self.shape:
                        return False
                return True
            case _:
                return False

    def _view(self, layout: _Layout) raises -> Tensor:
        if case .Some(value) = self.value:
            return value._view(layout.copy())
        raise Error("expression input has not been realized")

    def _operand(self, index: Int) raises -> Tensor:
        return self.inputs[index][0][]._view(self.inputs[index][1])

    def _execute(self) raises -> Tensor:
        match self.op:
            case == _TRANSFER:
                return self._operand(0).to(self.device)
            case == _CUSTOM_CALL | == _CUSTOM_ADJOINT:
                if case .Some(kernel) = self.custom:
                    var inputs = List[Tensor]()
                    var count = len(self.inputs) - Int(
                        self.op == _CUSTOM_ADJOINT
                    )
                    for i in range(count):
                        inputs.append(self._operand(i))
                    var output: Tensor
                    if self.op == _CUSTOM_ADJOINT:
                        output = kernel._adjoint(
                            self.custom_input, self._operand(count), inputs
                        )
                    else:
                        output = kernel.forward(inputs)
                        kernel._check_result(output, inputs[0], self.shape)
                    return Tensor(
                        output._node[].dense(), self.shape.copy(), False
                    )
                raise Error("custom kernel descriptor is missing")
            case == _ARGUMENT:
                raise Error("cannot realize a capture argument while recording")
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
            case == SQRT:
                return self._operand(0).sqrt()
            case == RELU:
                return self._operand(0).relu()
            case == RELU_BACK:
                return Tensor(
                    self._operand(0)
                    ._node[]
                    .dense()
                    .binary[RELU_BACK](self._operand(1)._node[].dense()),
                    self.shape.copy(),
                    False,
                )
            case == _FILL:
                var data: _Array
                if case .Some(gpu) = self.device:
                    data = _Array(gpu, 0)
                else:
                    data = _Array([])
                return Tensor(
                    data.filled(self.size, self.fill), self.shape.copy(), False
                )
            case == _VIEW_ADJOINT:
                ref layout = self.projection.value()
                var positions = List[Int](capacity=layout.size)
                for index in range(layout.size):
                    positions.append(layout.position(index))
                return _take_adjoint(
                    self._operand(0), self.shape, self.size, positions
                )
            case == _REPLACE:
                return Tensor(
                    self._operand(0)._node[].dense(), self.shape.copy(), False
                )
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


struct DeferredTensor(Copyable):
    """An opt-in FP32 graph with explicit realization.

    Construct from an eager tensor to snapshot its logical values. Views and
    handle copies follow assignments to their shared binding. Operations
    capture the versions visible when they are recorded.
    """

    var _binding: ArcPointer[_Binding]
    var _layout: _Layout

    def __init__(
        out self, source: Tensor, *, requires_grad: Bool = False
    ) raises:
        var snapshot = source.detach().clone()
        self._layout = snapshot._node[].layout.copy()
        self._binding = ArcPointer(
            _Binding(ArcPointer(_Expression(snapshot^, requires_grad)))
        )

    def __init__(out self, binding: ArcPointer[_Binding], var layout: _Layout):
        self._binding = binding.copy()
        self._layout = layout^

    def shape(self) -> List[Int]:
        return self._layout.shape.copy()

    def dtype(self) -> DType:
        return .float32

    def is_gpu(self) -> Bool:
        return Bool(self._binding[].current[].device)

    def device(self) -> Optional[GPU]:
        return self._binding[].current[].device.copy()

    def to(self, device: Optional[GPU] = None) -> Self:
        """Record a transfer of the current version's logical values."""
        if _same_device(self._binding[].current[].device, device):
            return self.copy()
        var layout = _Layout(self.shape(), self._layout.size)
        var expr = _Expression(_TRANSFER, [self._capture()], layout)
        expr.device = device.copy()
        return Self(ArcPointer(_Binding(ArcPointer(expr^))), layout^)

    def is_realized(self) -> Bool:
        """Report whether the current backing expression has a cached value."""
        return Bool(self._binding[].current[].value)

    def _full_backing(self) -> Bool:
        return (
            self._layout.contiguous()
            and self._layout.offset == 0
            and self._layout.size == self._binding[].current[].size
        )

    def _capture(self) -> Tuple[ArcPointer[_Expression], _Layout]:
        return (self._binding[].current.copy(), self._layout.copy())

    def _record(
        self,
        op: Int,
        var inputs: List[Tuple[ArcPointer[_Expression], _Layout]],
        var layout: _Layout,
    ) -> Self:
        var expr = _Expression(op, inputs^, layout)
        return self._result(expr^, layout^)

    def _filled(self, var layout: _Layout, value: Float32) -> Self:
        var expr = _Expression(_FILL, [], layout)
        expr.fill = value
        return self._result(expr^, layout^)

    def _result(self, var expr: _Expression, var layout: _Layout) -> Self:
        expr.device = self.device()
        var binding = ArcPointer(_Binding(ArcPointer(expr^)))
        return Self(binding, layout^)

    @staticmethod
    def custom_kernel(
        kernel: CustomKernel, inputs: List[Self], var shape: List[Int]
    ) raises -> Self:
        """Record a custom implementation for deferred execution and capture."""
        if not kernel.name or not inputs:
            raise Error("custom kernels require a name and at least one input")
        ref first = inputs[0]
        var operands = List[Tuple[ArcPointer[_Expression], _Layout]](
            capacity=len(inputs)
        )
        for input in inputs:
            _check_device(first.device(), input.device())
            operands.append(input._capture())
        var size = _size(shape)
        var layout = _Layout(shape^, size)
        var expr = _Expression(_CUSTOM_CALL, operands^, layout)
        expr.tracked = expr.tracked and Bool(kernel.backward)
        expr.custom = kernel.copy()
        return first._result(expr^, layout^)

    def _binary[op: Int](self, other: Self) raises -> Self:
        _check_device(self.device(), other.device())
        var shape = _broadcast_shape(self._layout.shape, other._layout.shape)
        var size = _size(shape)
        return self._record(
            op,
            [self._capture(), other._capture()],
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
        _check_device(self.device(), other.device())
        var plan = _MatmulShape(self._layout.shape, other._layout.shape)
        return self._record(
            MAT,
            [self._capture(), other._capture()],
            _Layout(plan.output.copy(), plan.size),
        )

    def __matmul__(self, other: Self) raises -> Self:
        return self.matmul(other)

    def _unary[op: Int](self) -> Self:
        return self._record(
            op,
            [self._capture()],
            _Layout(self.shape(), self._layout.size),
        )

    def reciprocal(self) -> Self:
        return self._unary[RECIPROCAL]()

    def sqrt(self) -> Self:
        return self._unary[SQRT]()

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
        var layout = _Layout(plan.shape.copy(), plan.size)
        var expr = _Expression(_SUM, [self._capture()], layout)
        expr.sum_axes = axes.copy()
        expr.keepdim = keepdim
        return self._result(expr^, layout^)

    def assign(self, source: Self) raises:
        """Record a broadcast write through this handle or view."""
        if (
            Pointer(to=self._binding[]) == Pointer(to=source._binding[])
            and self._layout.shape == source._layout.shape
            and self._layout.offset == source._layout.offset
            and self._layout.maps == source._layout.maps
        ):
            return
        _check_device(self.device(), source.device())
        if (
            _broadcast_shape(self._layout.shape, source._layout.shape)
            != self._layout.shape
        ):
            raise Error("assignment source cannot broadcast to the destination")

        ref current = self._binding[].current[]
        var backing = _Layout(current.shape.copy(), current.size)
        var expr: _Expression
        if (
            self._full_backing()
            and source._layout.shape == self._layout.shape
        ):
            expr = _Expression(_REPLACE, [source._capture()], backing)
        else:
            # Use the eager logical write order for repeated addresses.
            expr = _Expression(
                _ASSIGN, [self._capture(), source._capture()], backing
            )
        expr.tracked = current.tracked
        expr.device = self.device()
        self._binding[].current = ArcPointer(expr^)

    def realize(self) raises -> Self:
        """Cache the current expression and retain this tensor's logical view.
        """
        if not self.is_realized():
            _ = realize_all([self.copy()])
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

    def gradient(self, targets: List[Self]) raises -> List[Self]:
        """Record first-order gradients of a scalar without realizing it."""
        if self._layout.shape:
            raise Error(
                "a non-scalar output requires an explicit gradient seed"
            )
        return self.gradient(targets, self._filled(_Layout([], 1), 1))

    def gradient(self, targets: List[Self], seed: Self) raises -> List[Self]:
        """Record first-order gradients of the current versions of watched tensors.
        """
        _check_device(self.device(), seed.device())
        if self._layout.shape != seed._layout.shape:
            raise Error("gradient seed shape must match the output")
        for target in targets:
            ref backing = target._binding[].current[]
            if not backing.tracked:
                raise Error("gradient targets must be watched")
            if not target._full_backing():
                raise Error(
                    "gradient targets must cover the full backing in order"
                )
        var outputs: List[ArcPointer[_Expression]] = [
            self._binding[].current.copy()
        ]
        var order = _expression_order[True](outputs)
        var incoming = Dict[Int, Self]()
        _add_adjoint(incoming, self._capture(), seed)
        for index in reversed(range(len(order))):
            var node = order[index].copy()
            var key = node[].key()
            if node[].differentiable() and node[].inputs and key in incoming:
                var grad = incoming[key].copy()
                _propagate(node, grad, incoming)
        var gradients = List[Self](capacity=len(targets))
        for target in targets:
            var key = target._binding[].current[].key()
            if key in incoming:
                gradients.append(incoming[key].reshape(target.shape()))
            else:
                gradients.append(
                    target._filled(
                        _Layout(target.shape(), target._layout.size), 0
                    )
                )
        return gradients^

    def sgd_step(self, gradient: Self, learning_rate: Float32) raises:
        """Queue a plain SGD update on the current parameter version."""
        _check_device(self.device(), gradient.device())
        if self._layout.shape != gradient._layout.shape:
            raise Error("SGD gradient shape must match the parameter")
        if not isfinite(learning_rate) or learning_rate < 0:
            raise Error("learning rate must be finite and nonnegative")
        var scale = self._filled(_Layout([], 1), learning_rate)
        self.assign(self - gradient * scale)


def _expression_view(
    input: Tuple[ArcPointer[_Expression], _Layout]
) -> DeferredTensor:
    var binding = ArcPointer(_Binding(input[0].copy()))
    return DeferredTensor(binding, input[1].copy())


def _add_adjoint(
    mut incoming: Dict[Int, DeferredTensor],
    input: Tuple[ArcPointer[_Expression], _Layout],
    gradient: DeferredTensor,
) raises:
    ref backing = input[0][]
    ref layout = input[1]
    var update = gradient.sum(
        _kept_axes(layout.shape, gradient.shape())
    ).reshape(layout.shape.copy())
    if (
        layout.contiguous()
        and layout.offset == 0
        and layout.size == backing.size
    ):
        update = update.reshape(backing.shape.copy())
    else:
        var output_layout = _Layout(backing.shape.copy(), backing.size)
        var expr = _Expression(
            _VIEW_ADJOINT, [update._capture()], output_layout
        )
        expr.projection = layout.copy()
        update = update._result(expr^, output_layout^)
    var key = backing.key()
    if key in incoming:
        incoming[key] = incoming[key] + update
    else:
        incoming[key] = update^


def _transpose(value: DeferredTensor) raises -> DeferredTensor:
    return value.permute(_swap_last_axes(len(value._layout.shape)))


def _matmul_adjoint(
    left: DeferredTensor,
    right: DeferredTensor,
    grad: DeferredTensor,
    index: Int,
) raises -> DeferredTensor:
    var plan = _MatmulShape(left._layout.shape, right._layout.shape)
    var matrix_grad = grad.reshape(_matrix_shape(plan.batch, plan.m, plan.n))
    if index == 0:
        var b = right.reshape([plan.k, 1]) if plan.b_vector else right.copy()
        var update = matrix_grad @ _transpose(b)
        if plan.a_vector:
            var shape = plan.batch.copy()
            shape.append(plan.k)
            return update.reshape(shape^)
        return update^
    var a = left.reshape([1, plan.k]) if plan.a_vector else left.copy()
    var update = _transpose(a) @ matrix_grad
    if plan.b_vector:
        var shape = plan.batch.copy()
        shape.append(plan.k)
        return update.reshape(shape^)
    return update^


def _propagate(
    node: ArcPointer[_Expression],
    grad: DeferredTensor,
    mut incoming: Dict[Int, DeferredTensor],
) raises:
    for i in range(len(node[].inputs)):
        ref input = node[].inputs[i]
        if not input[0][].tracked:
            continue
        var update: DeferredTensor
        match node[].op:
            case == _TRANSFER:
                update = grad.to(input[0][].device)
            case == _CUSTOM_CALL:
                var operands = node[].inputs.copy()
                operands.append(grad._capture())
                var layout = _Layout(input[1].shape.copy(), input[1].size)
                var adjoint = _Expression(_CUSTOM_ADJOINT, operands^, layout)
                adjoint.custom = node[].custom.copy()
                adjoint.custom_input = i
                update = grad._result(adjoint^, layout^)
            case == ADD | == _CLONE:
                update = grad.copy()
            case == SUB:
                update = grad.copy() if i == 0 else grad * grad._filled(
                    _Layout([], 1), -1
                )
            case == MUL:
                update = grad * _expression_view(node[].inputs[1 - i])
            case == RELU:
                update = grad._binary[RELU_BACK](_expression_view(input))
            case == RECIPROCAL:
                var output = _expression_view(
                    (node.copy(), _Layout(node[].shape.copy(), node[].size))
                )
                update = grad * (
                    output * output * grad._filled(_Layout([], 1), -1)
                )
            case == SQRT:
                var output = _expression_view(
                    (node.copy(), _Layout(node[].shape.copy(), node[].size))
                )
                update = grad * (
                    output.reciprocal() * grad._filled(_Layout([], 1), 0.5)
                )
            case == _SUM:
                var plan = _Reduction(input[1].shape, node[].sum_axes, True)
                update = grad.reshape(plan.shape.copy()).expand(
                    input[1].shape.copy()
                )
            case == MAT:
                update = _matmul_adjoint(
                    _expression_view(node[].inputs[0]),
                    _expression_view(node[].inputs[1]),
                    grad,
                    i,
                )
            case _:
                raise Error(
                    "gradient of this deferred operation is unavailable"
                )
        _add_adjoint(incoming, input, update)


def _expression_order[
    gradient: Bool, include_values: Bool = False
](outputs: List[ArcPointer[_Expression]]) -> List[ArcPointer[_Expression]]:
    var order = List[ArcPointer[_Expression]]()
    var seen = Set[Int]()
    var pending = List[Tuple[ArcPointer[_Expression], Bool]]()
    for output in reversed(outputs):
        pending.append((output.copy(), False))
    while pending:
        var entry = pending.pop()
        ref node = entry[0][]
        if entry[1]:
            order.append(entry[0].copy())
            continue
        comptime if gradient:
            if not node.tracked:
                continue
        elif not include_values:
            if node.value:
                continue
        var key = node.key()
        if key in seen:
            continue
        seen.add(key)
        pending.append((entry[0].copy(), True))
        comptime if gradient:
            if not node.differentiable():
                continue
        else:
            if node.value:
                continue
        for index in reversed(range(len(node.inputs))):
            pending.append((node.inputs[index][0].copy(), False))
    return order^


def _pointwise_chain(
    root: ArcPointer[_Expression], uses: Dict[Int, Int]
) -> List[ArcPointer[_Expression]]:
    var chain: List[ArcPointer[_Expression]] = [root.copy()]
    if not root[].pointwise():
        return chain^
    while len(chain) < _FUSION_STEPS:
        ref output = chain[len(chain) - 1][]
        var next_index = -1
        for index in range(len(output.inputs)):
            ref input = output.inputs[index]
            ref node = input[0][]
            ref layout = input[1]
            # A fused producer must be read in full and in its original order.
            if (
                not node.value
                and uses.get(node.key(), 0) == 1
                and layout.contiguous()
                and layout.offset == 0
                and layout.size == output.size
                and layout.size == node.size
                and node.pointwise()
            ):
                next_index = index
                break
        if next_index < 0:
            break
        chain.append(output.inputs[next_index][0].copy())
    return chain^


def _execute_chain(chain: List[ArcPointer[_Expression]]) raises -> Tensor:
    var operands = List[_Array](capacity=_FUSION_STEPS + 1)
    var program: UInt32 = 0
    for step in range(len(chain)):
        var index = len(chain) - 1 - step
        ref node = chain[index][]
        var instruction = UInt32(node.op)
        if step == 0:
            operands.append(node._operand(0)._node[].dense())
        if len(node.inputs) == 2:
            var right = 1
            if (
                step != 0
                and node.inputs[1][0][].key() == chain[index + 1][].key()
            ):
                right = 0
                instruction |= 64
            instruction |= UInt32(len(operands)) << 4
            operands.append(node._operand(right)._node[].dense())
        program |= instruction << UInt32(8 * step)
    ref root = chain[0][]
    return Tensor(
        _run_fused_pointwise(operands, root.size, program),
        root.shape.copy(),
        False,
    )


@fieldwise_init
struct _FusionPlan:
    var chains: Dict[Int, List[ArcPointer[_Expression]]]
    var inlined: Set[Int]


def _plan_fusion(
    roots: List[ArcPointer[_Expression]],
    order: List[ArcPointer[_Expression]],
    fuse: Bool,
) -> _FusionPlan:
    var chains = Dict[Int, List[ArcPointer[_Expression]]]()
    var inlined = Set[Int]()
    if fuse:
        var uses = Dict[Int, Int]()
        for root in roots:
            var key = root[].key()
            uses[key] = uses.get(key, 0) + 1
        for expression in order:
            if expression[].value:
                continue
            for input in expression[].inputs:
                var key = input[0][].key()
                uses[key] = uses.get(key, 0) + 1
        for i in reversed(range(len(order))):
            var key = order[i][].key()
            if order[i][].value or key in inlined:
                continue
            var chain = _pointwise_chain(order[i], uses)
            if len(chain) > 1:
                for j in range(1, len(chain)):
                    inlined.add(chain[j][].key())
                chains[key] = chain^
    return _FusionPlan(chains^, inlined^)


def _roots(
    outputs: List[DeferredTensor],
) -> List[ArcPointer[_Expression]]:
    var roots = List[ArcPointer[_Expression]](capacity=len(outputs))
    for output in outputs:
        roots.append(output._binding[].current.copy())
    return roots^


def inspect_schedule(
    outputs: List[DeferredTensor], *, fuse: Bool = True
) raises -> GraphSchedule:
    """Inspect pending work without evaluating it or retaining its buffers."""
    var roots = _roots(outputs)
    var order = _expression_order[False, True](roots)
    var fusion = _plan_fusion(roots, order, fuse)
    var nodes = List[GraphNode](capacity=len(order))
    var slots = Dict[Int, Int]()
    for expr in order:
        ref node = expr[]
        var inputs = List[GraphValue]()
        if not node.value:
            for operand in node.inputs:
                inputs.append(
                    GraphValue(slots[operand[0][].key()], operand[1].copy())
                )
        slots[node.key()] = len(nodes)
        nodes.append(
            GraphNode(
                node.operation(),
                node.name(),
                node.shape.copy(),
                inputs^,
                Bool(node.value),
                node.tracked,
            )
        )
    var groups = List[List[Int]]()
    for expr in order:
        var key = expr[].key()
        if expr[].value or key in fusion.inlined:
            continue
        var group: List[Int] = [slots[key]]
        if key in fusion.chains:
            ref chain = fusion.chains[key]
            for i in range(1, len(chain)):
                group.append(slots[chain[i][].key()])
        groups.append(group^)
    var results = List[GraphValue](capacity=len(outputs))
    for i in range(len(outputs)):
        results.append(
            GraphValue(slots[roots[i][].key()], outputs[i]._layout.copy())
        )
    return GraphSchedule(nodes^, results^, groups^)


def realize_all(
    outputs: List[DeferredTensor], *, fuse: Bool = True
) raises -> ScheduleStats:
    """Realize outputs in dependency order across their recorded devices."""
    return _realize_all[False](outputs, fuse).schedule.copy()


def profile_realize(
    outputs: List[DeferredTensor], *, fuse: Bool = True
) raises -> RealizationProfile:
    """Measure each pending dispatch with a host clock, synchronizing GPU work.

    GPU counter snapshots show stream totals for the first output's GPU.
    """
    return _realize_all[True](outputs, fuse)


def _realize_all[
    profile: Bool
](outputs: List[DeferredTensor], fuse: Bool) raises -> RealizationProfile:
    var report = RealizationProfile(ScheduleStats(0, 0, 0), [], None, None)
    var roots = _roots(outputs)
    if not roots:
        return report^
    var device = outputs[0].device()
    var order = _expression_order[False](roots)
    var fusion = _plan_fusion(roots, order, fuse)
    comptime if profile:
        if case .Some(gpu) = device:
            gpu._ctx[].synchronize()
            report.gpu_before = gpu.execution_stats()
    # Pop ownership as work completes so the schedule itself cannot extend
    # the lifetime of materialized inputs beyond their final consumer.
    order.reverse()
    while order:
        var expression = order.pop()
        ref node = expression[]
        var key = node.key()
        if key in fusion.inlined:
            continue
        var start = 0
        comptime if profile:
            if case .Some(gpu) = node.device:
                gpu.synchronize()
            start = perf_counter_ns()
        var expressions = 1
        if key in fusion.chains:
            var chain = fusion.chains.pop(key)
            node.value = _execute_chain(chain)
            expressions = len(chain)
            report.schedule.fused_regions += 1
            report.schedule.fused_operations += expressions
        else:
            node.value = node._execute()
        comptime if profile:
            if case .Some(gpu) = node.device:
                gpu.synchronize()
            var elapsed = perf_counter_ns() - start
            var name = "fused_pointwise" if expressions > 1 else node.name()
            report.steps.append(ProfileStep(name^, expressions, elapsed))
        report.schedule.expressions += 1
        if not node.differentiable():
            node.inputs.clear()
            node.sum_axes.clear()
            node.projection = None
    comptime if profile:
        if case .Some(gpu) = device:
            report.gpu_after = gpu.execution_stats()
    return report^
