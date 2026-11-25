from std.collections import Set
from std.memory import ArcPointer


from .storage import (
    GPU,
    _Array,
    _broadcast_shape,
    ADD,
    EQUAL,
    MASK_EQUAL,
    SUB,
    MUL,
    MAT,
    MAT_AT,
    MAT_BT,
    RELU,
    RELU_BACK,
)
from .indexing import (
    _Selection,
    _last_writes,
    _check_scatter_source,
    _prefix_slices,
    _split_sizes,
    _split_slices,
)
from .layout import (
    Slice,
    _Layout,
    _Movement,
    _size,
    _axis,
    _slice,
    _select,
    _unsqueeze,
    _shrink,
    _permute,
    _expand,
    _pad,
)
from .typed_tensor import TypedTensor
from .einsum import _Einsum
from .decomposition import _qr, _svd
from .reduction import (
    _Reduction,
    _AxisLines,
    _all_axes,
    _ADD_REDUCE,
    _MUL_REDUCE,
    _MIN_REDUCE,
    _MAX_REDUCE,
)
from .pointwise import RECIPROCAL, SQRT, SIN, COS, EXP, EXP2, LOG, LOG2


comptime _LEAF = 0
comptime _SUM = 6
comptime _EXTREME = 7
comptime _RESHAPE = 8
comptime _MOVE = 9
comptime _EXPAND = 10
comptime _PRODUCT = 28
comptime _CUMSUM = 29
comptime _TAKE = 30
comptime _SCATTER = 31
comptime _SCATTER_SUM = 32
comptime _SCATTER_SUM_WITH_BASE = 33
comptime _CAT = 34


struct _Node:
    var data: _Array
    var layout: _Layout
    var grad: Optional[_Array]
    var tracked: Bool
    var op: Int
    var parents: List[ArcPointer[Self]]
    var inverse: Optional[_Layout]
    var saved: List[_Array]
    var axis: Int
    var positions: List[Int]

    def __init__(
        out self, var data: _Array, var layout: _Layout, tracked: Bool
    ):
        self.grad = None
        self.data = data^
        self.layout = layout^
        self.tracked = tracked
        self.op = _LEAF
        self.parents = []
        self.inverse = None
        self.saved = []
        self.axis = 0
        self.positions = []

    def accumulate(mut self, update: _Array) raises:
        self.grad = self.gradient().binary[ADD](update)

    def dense(self) raises -> _Array:
        return self.data.dense(self.layout)

    def gradient(self) raises -> _Array:
        if case .Some(grad) = self.grad:
            return grad.copy()
        raise Error(
            "gradient is unavailable before backward or after zero_grad"
        )


struct Tensor(Copyable):
    """An eager FP32 tensor. Copies refer to the same graph node."""

    var _node: ArcPointer[_Node]

    def __init__(out self, var node: ArcPointer[_Node]):
        self._node = node^

    def __init__(
        out self,
        var data: List[Float32],
        var shape: List[Int],
        *,
        requires_grad: Bool = False,
    ) raises:
        if len(data) != _size(shape):
            raise Error("data length does not match shape")
        var layout = _Layout(shape^, len(data))
        self._node = ArcPointer(_Node(_Array(data^), layout^, requires_grad))

    def __init__(out self, value: Float32, *, requires_grad: Bool = False):
        self._node = ArcPointer(
            _Node(_Array([value]), _Layout([], 1), requires_grad)
        )

    @staticmethod
    def on_gpu(
        device: GPU,
        data: List[Float32],
        var shape: List[Int],
        *,
        requires_grad: Bool = False,
    ) raises -> Self:
        if len(data) != _size(shape):
            raise Error("data length does not match shape")
        return Self(_Array.upload(device, data), shape^, requires_grad)

    def __init__(
        out self, var storage: _Array, var shape: List[Int], tracked: Bool
    ):
        var layout = _Layout(shape^, storage.size())
        self._node = ArcPointer(_Node(storage^, layout^, tracked))

    def as_typed(self) raises -> TypedTensor[.float32]:
        """Expose an untracked tensor through the typed API."""
        ref node = self._node[]
        if node.tracked:
            raise Error("as_typed requires an untracked tensor")
        return self._typed_view()

    def _typed_view(self) -> TypedTensor[.float32]:
        return TypedTensor[.float32](
            self._node[].data.buffer.copy(), self._node[].layout.copy()
        )

    @staticmethod
    def from_typed(
        source: TypedTensor[.float32], *, requires_grad: Bool = False
    ) -> Self:
        """Create an FP32 graph leaf sharing the typed tensor's allocation."""
        return Self(
            ArcPointer(
                _Node(
                    _Array(source._buffer.copy()),
                    source._layout.copy(),
                    requires_grad,
                )
            )
        )

    def values(self) raises -> List[Float32]:
        return self._node[].dense().read()

    def shape(self) -> List[Int]:
        return self._node[].layout.shape.copy()

    def dtype(self) -> DType:
        return self._node[].data.buffer.dtype

    def is_gpu(self) -> Bool:
        return Bool(self._node[].data.buffer.device)

    def shares_storage(self, other: Self) -> Bool:
        return self._node[].data.buffer.shares_storage(
            other._node[].data.buffer
        )

    def as_strided(
        self, var shape: List[Int], var strides: List[Int], offset: Int = 0
    ) raises -> Self:
        """Create an untracked view with element strides and a relative offset.

        Bounds apply to the backing allocation. Offsets and strides are nonnegative.
        """
        ref node = self._node[]
        if node.tracked:
            raise Error("as_strided requires an untracked tensor")
        var capacity = node.data.size()
        var origin = node.layout.offset
        if node.layout.size > 0:
            origin = node.layout.position(0)
        if origin < 0 or offset < 0 or offset > capacity - origin:
            raise Error("view offset is outside storage")
        var layout = _Layout.strided(shape^, strides, origin + offset, capacity)
        return Self(ArcPointer(_Node(node.data.copy(), layout^, False)))

    def grad(self) raises -> List[Float32]:
        return self._node[].gradient().read()

    def item(self) raises -> Float32:
        if self._node[].layout.size != 1:
            raise Error("item requires exactly one element")
        return self.values()[0]

    def _result(
        self,
        var data: _Array,
        var layout: _Layout,
        op: Int,
        var parents: List[ArcPointer[_Node]],
    ) raises -> Self:
        var tracked = False
        for p in parents:
            tracked = tracked or p[].tracked
        var result = Self(ArcPointer(_Node(data^, layout^, tracked)))
        if tracked:
            result._node[].op = op
            result._node[].parents = parents^
        return result^

    def _binary[op: Int](self, other: Self) raises -> Self:
        ref a = self._node[]
        ref b = other._node[]
        var shape = _broadcast_shape(a.layout.shape, b.layout.shape)
        var size = _size(shape)
        a.data.check_device(b.data)
        var left = a.dense().remap[False](a.layout.shape, shape, size)
        var right = b.dense().remap[False](b.layout.shape, shape, size)
        var data = left.binary[op](right)
        var result = self._result(
            data^,
            _Layout(shape^, size),
            op,
            [self._node.copy(), other._node.copy()],
        )
        comptime if op == MUL:
            if result._node[].tracked:
                result._node[].saved = [
                    left.saved_from(a.data),
                    right.saved_from(b.data),
                ]
        return result^

    def __add__(self, other: Self) raises -> Self:
        return self._binary[ADD](other)

    def __sub__(self, other: Self) raises -> Self:
        return self._binary[SUB](other)

    def __mul__(self, other: Self) raises -> Self:
        return self._binary[MUL](other)

    def __truediv__(self, other: Self) raises -> Self:
        self._node[].data.check_device(other._node[].data)
        return self * other.reciprocal()

    def __neg__(self) raises -> Self:
        var negative_one = self._node[].data.filled(1, -1)
        return self * Self(negative_one^, [], False)

    def square(self) raises -> Self:
        return self * self

    def _unary[op: Int](self) raises -> Self:
        ref node = self._node[]
        var input = node.dense()
        var data = input.unary[op]()
        var result = self._result(
            data^,
            _Layout(self.shape(), node.layout.size),
            op,
            [self._node.copy()],
        )
        if result._node[].tracked:
            comptime if op == SIN or op == COS or op == LOG or op == LOG2:
                result._node[].saved = [input.saved_from(node.data)]
            else:
                result._node[].saved = [result._node[].data.copy()]
        return result^

    def reciprocal(self) raises -> Self:
        return self._unary[RECIPROCAL]()

    def sqrt(self) raises -> Self:
        return self._unary[SQRT]()

    def sin(self) raises -> Self:
        return self._unary[SIN]()

    def cos(self) raises -> Self:
        return self._unary[COS]()

    def exp(self) raises -> Self:
        return self._unary[EXP]()

    def exp2(self) raises -> Self:
        return self._unary[EXP2]()

    def log(self) raises -> Self:
        return self._unary[LOG]()

    def log2(self) raises -> Self:
        return self._unary[LOG2]()

    def rsqrt(self) raises -> Self:
        return self.sqrt().reciprocal()

    def tan(self) raises -> Self:
        return self.sin() / self.cos()

    def matmul(self, other: Self) raises -> Self:
        """Multiply vectors or matrices with right-aligned batch broadcasting.
        """
        var a_shape = self.shape()
        var b_shape = other.shape()
        var a_rank = len(a_shape)
        var b_rank = len(b_shape)
        if a_rank == 0 or b_rank == 0:
            raise Error(
                "matmul requires both operands to have at least one axis"
            )
        var m = a_shape[a_rank - 2] if a_rank > 1 else 1
        var k = a_shape[a_rank - 1]
        var n = b_shape[b_rank - 1] if b_rank > 1 else 1
        if k != b_shape[max(0, b_rank - 2)]:
            raise Error("matmul inner dimensions must match")

        self._node[].data.check_device(other._node[].data)
        var batch_shape = _broadcast_shape(
            List[Int](a_shape[: max(0, a_rank - 2)]),
            List[Int](b_shape[: max(0, b_rank - 2)]),
        )
        var matrix_shape = _matrix_shape(batch_shape, m, n)
        var size = _size(matrix_shape)
        var output_shape = batch_shape.copy()
        if a_rank > 1:
            output_shape.append(m)
        if b_rank > 1:
            output_shape.append(n)
        if size == 0 or k == 0:
            return self._result(
                self._node[].data.filled(size, 0),
                _Layout(output_shape^, size),
                MAT,
                [self._node.copy(), other._node.copy()],
            )

        var batches = size // m // n
        var a = self.unsqueeze(0) if a_rank == 1 else self.copy()
        var b = other.unsqueeze(-1) if b_rank == 1 else other.copy()
        var expanded_a = _matrix_shape(batch_shape, m, k)
        var expanded_b = _matrix_shape(batch_shape, k, n)
        if a.shape() != expanded_a:
            a = a.expand(expanded_a^)
        if b.shape() != expanded_b:
            b = b.expand(expanded_b^)

        var left = a._node[].dense()
        var right = b._node[].dense()
        var data = left.matmul[MAT](right, m, k, n, batches)
        var result = self._result(
            data^,
            _Layout(matrix_shape^, size),
            MAT,
            [a._node.copy(), b._node.copy()],
        )
        if result._node[].tracked:
            if b._node[].tracked:
                left = left.saved_from(a._node[].data)
            if a._node[].tracked:
                right = right.saved_from(b._node[].data)
            result._node[].saved = [left^, right^]
        if a_rank == 1 or b_rank == 1:
            return result.reshape(output_shape^)
        return result^

    def dot(self, other: Self) raises -> Self:
        return self.matmul(other)

    def __matmul__(self, other: Self) raises -> Self:
        return self.matmul(other)

    @staticmethod
    def einsum(formula: String, operands: List[Self]) raises -> Self:
        """Contract FP32 operands with explicit or inferred output labels."""
        var shapes = List[List[Int]](capacity=len(operands))
        for tensor in operands:
            shapes.append(tensor.shape())
        var plan = _Einsum(formula, shapes)
        for i in range(1, len(operands)):
            operands[0]._node[].data.check_device(operands[i]._node[].data)

        var aligned = List[Self](capacity=len(operands))
        for i in range(len(operands)):
            ref input = plan.inputs[i]
            var unique = List[Int](capacity=len(input))
            for label in input:
                if label not in unique:
                    unique.append(label)
            var tensor = operands[i].copy()
            if len(unique) < len(input):
                tensor = tensor._take(plan.diagonal(input, unique))
            var order = List[Int](capacity=len(unique))
            var shape = List[Int](capacity=len(plan.labels))
            for label in plan.labels:
                if label in unique:
                    order.append(unique.index(label))
                    shape.append(plan.sizes[label])
                else:
                    shape.append(1)
            aligned.append(tensor.permute(order).reshape(shape^))

        var product = aligned[0].copy()
        for i in range(1, len(aligned)):
            product = product * aligned[i]
        var reduce_axes = List[Int]()
        var kept = List[Int]()
        for axis in range(len(plan.labels)):
            var label = plan.labels[axis]
            if label in plan.output:
                kept.append(label)
            else:
                reduce_axes.append(axis)
        var output_order = List[Int](capacity=len(kept))
        for label in plan.output:
            output_order.append(kept.index(label))
        return product.sum(reduce_axes).permute(output_order)

    def _factor_batch(self) raises -> Tuple[List[Int], Int, Int]:
        ref node = self._node[]
        ref shape = node.layout.shape
        var rank = len(shape)
        if rank < 2:
            raise Error("matrix decomposition requires at least two axes")
        if node.tracked:
            raise Error("matrix decomposition requires an untracked tensor")
        return (List[Int](shape[: rank - 2]), shape[rank - 2], shape[rank - 1])

    def _factor(
        self, var values: List[Float32], var shape: List[Int]
    ) raises -> Self:
        return Self(
            _Array(self._node[].data.buffer.from_host(values^)), shape^, False
        )

    def qr(self) raises -> Tuple[Self, Self]:
        """Compute full Householder QR over the final two axes on the host."""
        var dims = self._factor_batch()
        ref batch = dims[0]
        var m = dims[1]
        var n = dims[2]
        var q_shape = _matrix_shape(batch, m, m)
        var q_size = _size(q_shape)
        var q = List[Float32](capacity=q_size)
        var r = List[Float32](capacity=self._node[].layout.size)
        if q_size > 0:
            var values = self.values()
            for i in range(_size(batch)):
                var factors = _qr(values, i * m * n, m, n)
                _append_fp32(q, factors[0])
                _append_fp32(r, factors[1])
        return (self._factor(q^, q_shape^), self._factor(r^, self.shape()))

    def svd(self, full_matrices: Bool = True) raises -> Tuple[Self, Self, Self]:
        """Compute U, descending singular values, and V transpose on the host.
        """
        var dims = self._factor_batch()
        ref batch = dims[0]
        var m = dims[1]
        var n = dims[2]
        var k = min(m, n)
        var u_shape = _matrix_shape(batch, m, m if full_matrices else k)
        var vt_shape = _matrix_shape(batch, n if full_matrices else k, n)
        var s_shape = batch.copy()
        s_shape.append(k)
        var u_size = _size(u_shape)
        var vt_size = _size(vt_shape)
        var u = List[Float32](capacity=u_size)
        var s = List[Float32](capacity=_size(s_shape))
        var vt = List[Float32](capacity=vt_size)
        if u_size > 0 or vt_size > 0:
            var values = self.values()
            for i in range(_size(batch)):
                var factors = _svd(
                    values,
                    i * m * n,
                    m,
                    n,
                    full_matrices,
                )
                _append_fp32(u, factors[0])
                _append_fp32(s, factors[1])
                _append_fp32(vt, factors[2])
        return (
            self._factor(u^, u_shape^),
            self._factor(s^, s_shape^),
            self._factor(vt^, vt_shape^),
        )

    def reshape(self, var shape: List[Int]) raises -> Self:
        ref node = self._node[]
        return self._view(node.layout.reshaped(shape^))

    def _view(self, var layout: _Layout, op: Int = _RESHAPE) raises -> Self:
        return self._result(
            self._node[].data.copy(), layout^, op, [self._node.copy()]
        )

    def _move(self, movement: _Movement) raises -> Self:
        var result = self._view(movement.forward.copy(), _MOVE)
        if result._node[].tracked:
            result._node[].inverse = movement.backward.copy()
        return result^

    def slice(self, slices: List[Slice]) raises -> Self:
        """Slice leading axes, keeping unspecified trailing axes."""
        return self._move(_slice(self._node[].layout, slices))

    def shrink(self, bounds: List[Tuple[Int, Int]]) raises -> Self:
        return self._move(_shrink(self._node[].layout, bounds))

    def select(self, axis: Int, index: Int) raises -> Self:
        """Select an integer coordinate and remove the selected axis."""
        return self._move(_select(self._node[].layout, axis, index))

    def unsqueeze(self, axis: Int) raises -> Self:
        return self._view(_unsqueeze(self._node[].layout, axis))

    def permute(self, order: List[Int]) raises -> Self:
        return self._move(_permute(self._node[].layout, order))

    def expand(self, var shape: List[Int]) raises -> Self:
        return self._view(_expand(self._node[].layout, shape^), _EXPAND)

    def pad(
        self, pads: List[Tuple[Int, Int]], value: Float32 = 0
    ) raises -> Self:
        """Apply constant padding. Negative pairs crop before padding."""
        var movements = _pad(self._node[].layout, pads, value != 0)
        var source = self._move(movements[0])
        ref pad = movements[1]
        if source._node[].layout.shape == pad.forward.shape:
            return source^
        if value == 0:
            return source._move(pad)
        var data = source._node[].dense().dense(pad.forward, value)
        var result = self._result(
            data^,
            _Layout(pad.forward.shape.copy(), pad.forward.size),
            _MOVE,
            [source._node.copy()],
        )
        if result._node[].tracked:
            result._node[].inverse = pad.backward.copy()
        return result^

    def realize(self) -> Self:
        """Keep the realized backing storage and the logical view."""
        return self.copy()

    def contiguous(self) raises -> Self:
        """Materialize noncontiguous values in logical row-major order."""
        ref node = self._node[]
        if node.layout.contiguous():
            return self.copy()
        return self._result(
            node.dense(),
            _Layout(self.shape(), node.layout.size),
            _RESHAPE,
            [self._node.copy()],
        )

    def set_element(self, index: Int, value: Float32) raises:
        """Write one flat logical index through an untracked view."""
        ref node = self._node[]
        if node.tracked:
            raise Error("set_element requires an untracked tensor")
        node.data.write_element(node.layout, index, value)

    def _indexed_result(
        self,
        output: TypedTensor[.float32],
        op: Int,
        var parents: List[ArcPointer[_Node]],
    ) raises -> Self:
        return self._result(
            _Array(output._buffer.copy()), output._layout.copy(), op, parents^
        )

    def _take(self, selection: _Selection, fill: Float32 = 0) raises -> Self:
        var result = self._indexed_result(
            self._typed_view()._take(selection, fill),
            _TAKE,
            [self._node.copy()],
        )
        if result._node[].tracked:
            result._node[].positions = selection.positions.copy()
        return result^

    def gather[
        idx: DType
    ](self, axis: Int, index: TypedTensor[idx]) raises -> Self:
        """Gather per coordinate on one axis with additive backward for repeats.
        """
        return self._take(self._typed_view()._gather_selection(axis, index))

    def index[
        idx: DType
    ](self, axes: List[Int], indices: List[TypedTensor[idx]]) raises -> Self:
        """Read broadcast integer indices on the given axes."""
        return self._take(self._typed_view()._advanced_selection(axes, indices))

    def masked_select[
        mask: DType
    ](
        self,
        condition: TypedTensor[mask],
        size: Optional[Int] = None,
        fill_value: Float32 = 0,
    ) raises -> Self:
        """Read true positions in logical order, with an optional fixed output size.
        """
        return self._take(
            self._typed_view()._mask_selection(condition, size),
            fill_value,
        )

    def _scatter[
        sum_updates: Bool, idx: DType
    ](
        self,
        axis: Int,
        index: TypedTensor[idx],
        source: Self,
        include_self: Bool,
    ) raises -> Self:
        self._node[].data.check_device(source._node[].data)
        var base = self._typed_view()
        var selection = base._gather_selection(axis, index)
        _check_scatter_source(source._node[].layout.shape, selection.shape)
        var update = source.slice(_prefix_slices(selection.shape))
        var output: TypedTensor[.float32]
        var op: Int
        comptime if sum_updates:
            output = base._scatter_sum(
                selection, update._typed_view(), include_self
            ).cast[.float32]()
            op = _SCATTER_SUM_WITH_BASE if include_self else _SCATTER_SUM
        else:
            output = base._scatter(selection, update._typed_view())
            op = _SCATTER

        var result = self._indexed_result(
            output, op, [self._node.copy(), update._node.copy()]
        )
        if result._node[].tracked:
            comptime if not sum_updates:
                _last_writes(selection.positions, self._node[].layout.size)
            result._node[].positions = selection.positions.copy()
        return result^

    def scatter[
        idx: DType
    ](self, axis: Int, index: TypedTensor[idx], source: Self) raises -> Self:
        """Replace indexed elements with the last source value at each destination.
        """
        return self._scatter[False, idx](axis, index, source, False)

    def scatter_sum[
        idx: DType
    ](
        self,
        axis: Int,
        index: TypedTensor[idx],
        source: Self,
        *,
        include_self: Bool = True,
    ) raises -> Self:
        """Sum repeated updates, optionally excluding the original at written positions.
        """
        return self._scatter[True, idx](axis, index, source, include_self)

    def assign(self, source: Self) raises:
        """Write broadcast values through this untracked view."""
        self.as_typed().assign(source._typed_view())

    def set_index[
        idx: DType
    ](
        self, axes: List[Int], indices: List[TypedTensor[idx]], source: Self
    ) raises:
        """Apply advanced indexed assignment to this untracked view."""
        self.as_typed().set_index(axes, indices, source._typed_view())

    def cat(self, right: Self, axis: Int = 0) raises -> Self:
        """Concatenate two tensors along an existing axis."""
        var dim = _axis(axis, len(self._node[].layout.shape))
        var output = self._typed_view().cat(right._typed_view(), dim)
        var result = self._indexed_result(
            output.cast[.float32](),
            _CAT,
            [self._node.copy(), right._node.copy()],
        )
        result._node[].axis = dim
        return result^

    def split(self, sizes: List[Int], axis: Int = 0) raises -> List[Self]:
        """Return storage-sharing slices of the given sizes."""
        ref shape = self._node[].layout.shape
        var dim = _axis(axis, len(shape))
        var parts = List[Self](capacity=len(sizes))
        for slices in _split_slices(shape, sizes, dim):
            parts.append(self.slice(slices))
        return parts^

    def split(self, size: Int, axis: Int = 0) raises -> List[Self]:
        ref shape = self._node[].layout.shape
        var dim = _axis(axis, len(shape))
        return self.split(_split_sizes(shape[dim], size), dim)

    def relu(self) raises -> Self:
        var x = self._node[].dense()
        var data = x.binary[RELU](x)
        var layout = _Layout(self.shape(), x.size())
        var result = self._result(data^, layout^, RELU, [self._node.copy()])
        if result._node[].tracked:
            # Positive outputs identify the same ReLU mask as positive inputs.
            result._node[].saved = [result._node[].data.copy()]
        return result^

    def _reduce[
        op: Int
    ](self, plan: _Reduction, *, track: Bool = True) raises -> Self:
        ref node = self._node[]
        var size = plan.size
        if track and size == node.layout.size:
            return self.reshape(plan.shape.copy())
        var input = node.dense()
        var total = input.remap[True, op](plan.kept, node.layout.shape, size)
        if not track:
            return Self(total^, plan.shape.copy(), False)
        comptime graph_op = _SUM if op == _ADD_REDUCE else (
            _PRODUCT if op == _MUL_REDUCE else _EXTREME
        )
        var kept = _Layout(plan.kept.copy(), size)
        var result = self._result(total^, kept^, graph_op, [self._node.copy()])
        if result._node[].tracked:
            comptime if op == _MUL_REDUCE:
                result._node[].saved = [
                    _product_weights(
                        input, result._node[].data, plan.kept, node.layout.shape
                    )
                ]
            elif op != _ADD_REDUCE:
                var expanded = result._node[].data.remap[False](
                    plan.kept, node.layout.shape, node.layout.size
                )
                var mask = input.binary[EQUAL](expanded)
                var ties = mask.remap[True](plan.kept, node.layout.shape, size)
                result._node[].saved = [mask^, ties.unary[RECIPROCAL]()]
        return (
            result.reshape(plan.shape.copy()) if plan.shape
            != plan.kept else result^
        )

    def _scaled(self, factor: Float32) raises -> Self:
        return self * Self(self._node[].data.filled(1, factor), [], False)

    def sum(self, *, keepdim: Bool = False) raises -> Self:
        return self.sum(
            _all_axes(len(self._node[].layout.shape)), keepdim=keepdim
        )

    def sum(self, axes: List[Int], *, keepdim: Bool = False) raises -> Self:
        """Reduce all axes by default. An empty axis list keeps every axis."""
        return self._reduce[_ADD_REDUCE](
            _Reduction(self.shape(), axes, keepdim)
        )

    def sum(self, axis: Int, *, keepdim: Bool = False) raises -> Self:
        return self.sum(axes=[axis], keepdim=keepdim)

    def prod(self, *, keepdim: Bool = False) raises -> Self:
        return self.prod(
            _all_axes(len(self._node[].layout.shape)), keepdim=keepdim
        )

    def prod(self, axes: List[Int], *, keepdim: Bool = False) raises -> Self:
        return self._reduce[_MUL_REDUCE](
            _Reduction(self.shape(), axes, keepdim)
        )

    def prod(self, axis: Int, *, keepdim: Bool = False) raises -> Self:
        return self.prod(axes=[axis], keepdim=keepdim)

    def cumsum(self, axis: Int = 0) raises -> Self:
        ref node = self._node[]
        var lines = _AxisLines(node.layout.shape, axis, node.layout.size)
        var data = node.dense().scan_sum(lines)
        var result = self._result(
            data^,
            _Layout(self.shape(), node.layout.size),
            _CUMSUM,
            [self._node.copy()],
        )
        if result._node[].tracked:
            result._node[].axis = lines.axis
        return result^

    def mean(self, *, keepdim: Bool = False) raises -> Self:
        return self.mean(
            _all_axes(len(self._node[].layout.shape)), keepdim=keepdim
        )

    def mean(self, axes: List[Int], *, keepdim: Bool = False) raises -> Self:
        var plan = _Reduction(self.shape(), axes, keepdim)
        return self._reduce[_ADD_REDUCE](plan)._scaled(1 / Float32(plan.count))

    def mean(self, axis: Int, *, keepdim: Bool = False) raises -> Self:
        return self.mean(axes=[axis], keepdim=keepdim)

    def max(self, *, keepdim: Bool = False) raises -> Self:
        return self.max(
            _all_axes(len(self._node[].layout.shape)), keepdim=keepdim
        )

    def max(self, axes: List[Int], *, keepdim: Bool = False) raises -> Self:
        return self._reduce[_MAX_REDUCE](
            _Reduction(self.shape(), axes, keepdim)
        )

    def max(self, axis: Int, *, keepdim: Bool = False) raises -> Self:
        return self.max(axes=[axis], keepdim=keepdim)

    def min(self, *, keepdim: Bool = False) raises -> Self:
        return self.min(
            _all_axes(len(self._node[].layout.shape)), keepdim=keepdim
        )

    def min(self, axes: List[Int], *, keepdim: Bool = False) raises -> Self:
        return self._reduce[_MIN_REDUCE](
            _Reduction(self.shape(), axes, keepdim)
        )

    def min(self, axis: Int, *, keepdim: Bool = False) raises -> Self:
        return self.min(axes=[axis], keepdim=keepdim)

    def variance(
        self, *, keepdim: Bool = False, correction: Float32 = 1
    ) raises -> Self:
        return self.variance(
            _all_axes(len(self._node[].layout.shape)),
            keepdim=keepdim,
            correction=correction,
        )

    def variance(
        self,
        axes: List[Int],
        *,
        keepdim: Bool = False,
        correction: Float32 = 1,
    ) raises -> Self:
        var plan = _Reduction(self.shape(), axes, keepdim)
        var squares = (self - self.mean(axes, keepdim=True)).square()
        return squares._reduce[_ADD_REDUCE](plan)._scaled(
            1 / max(Float32(plan.count) - correction, 0)
        )

    def variance(
        self, axis: Int, *, keepdim: Bool = False, correction: Float32 = 1
    ) raises -> Self:
        return self.variance(
            axes=[axis], keepdim=keepdim, correction=correction
        )

    def std(
        self, *, keepdim: Bool = False, correction: Float32 = 1
    ) raises -> Self:
        return self.std(
            _all_axes(len(self._node[].layout.shape)),
            keepdim=keepdim,
            correction=correction,
        )

    def std(
        self,
        axes: List[Int],
        *,
        keepdim: Bool = False,
        correction: Float32 = 1,
    ) raises -> Self:
        return self.variance(
            axes, keepdim=keepdim, correction=correction
        ).sqrt()

    def std(
        self, axis: Int, *, keepdim: Bool = False, correction: Float32 = 1
    ) raises -> Self:
        return self.std(axes=[axis], keepdim=keepdim, correction=correction)

    def logsumexp(self, *, keepdim: Bool = False) raises -> Self:
        return self.logsumexp(
            _all_axes(len(self._node[].layout.shape)), keepdim=keepdim
        )

    def logsumexp(
        self, axes: List[Int], *, keepdim: Bool = False
    ) raises -> Self:
        var plan = _Reduction(self.shape(), axes, keepdim)
        var peak = self._reduce[_MAX_REDUCE](
            _Reduction(self.shape(), axes, True), track=False
        )
        return (self - peak).exp()._reduce[_ADD_REDUCE](
            plan
        ).log() + peak.reshape(plan.shape.copy())

    def logsumexp(self, axis: Int, *, keepdim: Bool = False) raises -> Self:
        return self.logsumexp(axes=[axis], keepdim=keepdim)

    def softmax(self, axes: List[Int]) raises -> Self:
        var plan = _Reduction(self.shape(), axes, True)
        var numerator = (
            self - self._reduce[_MAX_REDUCE](plan, track=False)
        ).exp()
        return numerator / numerator._reduce[_ADD_REDUCE](plan)

    def softmax(self, axis: Int = -1) raises -> Self:
        return self.softmax(axes=[axis])

    def log_softmax(self, axes: List[Int]) raises -> Self:
        var plan = _Reduction(self.shape(), axes, True)
        var shifted = self - self._reduce[_MAX_REDUCE](plan, track=False)
        return shifted - shifted.exp()._reduce[_ADD_REDUCE](plan).log()

    def log_softmax(self, axis: Int = -1) raises -> Self:
        return self.log_softmax(axes=[axis])

    def backward(self) raises:
        """Differentiate a tracked scalar with a unit seed."""
        ref node = self._node[]
        if node.layout.shape or not node.tracked:
            raise Error("backward requires a tracked scalar output")
        self._backward(node.data.filled(1, 1))

    def backward(self, gradient: Self) raises:
        """Accumulate gradients from an explicit seed of the output shape."""
        ref node = self._node[]
        ref seed = gradient._node[]
        if not node.tracked:
            raise Error("backward requires a tracked output")
        if node.layout.shape != seed.layout.shape:
            raise Error("backward seed shape must match the output")
        node.data.check_device(seed.data)
        self._backward(seed.dense())

    def _backward(self, seed: _Array) raises:
        # Iterative postorder visits each tracked node once, even on shared paths.
        var seen = Set[Int]()
        var order = List[ArcPointer[_Node]]()
        var stack = List[Tuple[ArcPointer[_Node], Bool]]()
        stack.append((self._node.copy(), False))
        while stack:
            var entry = stack.pop()
            ref node = entry[0][]
            if entry[1]:
                order.append(entry[0].copy())
                continue
            var key = Int(Pointer(to=node))
            if key in seen:
                continue
            seen.add(key)
            if node.op != _LEAF or not node.grad:
                node.grad = node.data.filled(node.layout.size, 0)
            stack.append((entry[0].copy(), True))
            for parent in node.parents:
                if parent[].tracked:
                    stack.append((parent.copy(), False))

        self._node[].accumulate(seed)
        for i in reversed(range(len(order))):
            _propagate(order[i][])

    def zero_grad(self):
        self._node[].grad = None

    def sgd(self, learning_rate: Float32) raises -> Self:
        """Return an updated parameter as a fresh leaf, preserving saved forward values.
        """
        ref node = self._node[]
        if node.op != _LEAF or not node.grad:
            raise Error("sgd requires a leaf with a gradient")
        return Self(
            node.dense().binary[SUB](node.gradient().scale(learning_rate)),
            self.shape(),
            True,
        )


def _matrix_shape(batch: List[Int], rows: Int, cols: Int) -> List[Int]:
    var shape = batch.copy()
    shape.append(rows)
    shape.append(cols)
    return shape^


def _append_fp32(mut output: List[Float32], values: List[Float64]):
    for value in values:
        output.append(Float32(value))


def _product_weights(
    input: _Array, product: _Array, kept: List[Int], shape: List[Int]
) raises -> _Array:
    if input.size() == 0:
        return input.copy()

    var zeros = input.binary[EQUAL](input.filled(1, 0))
    var safe_input = input.binary[ADD](zeros)
    var zero_count = zeros.remap[True](kept, shape, product.size())
    var nonzero_product = safe_input.remap[True, _MUL_REDUCE](
        kept, shape, product.size()
    )
    # Exactly one zero receives the product of all other factors.
    var at_zero = zero_count.binary[MASK_EQUAL](nonzero_product, s=1)
    var zero_weights = zeros.binary[MASK_EQUAL](
        at_zero.remap[False](kept, shape, input.size()), s=1
    )
    var quotient = product.remap[False](kept, shape, input.size()).binary[MUL](
        safe_input.unary[RECIPROCAL]()
    )
    return zero_weights.binary[ADD](zeros.binary[MASK_EQUAL](quotient, s=0))


def _propagate_take(node: _Node, grad: _Array) raises:
    ref parent = node.parents[0][]
    var update = List[Float32](length=parent.layout.size, fill=0)
    var incoming = grad.read()
    for i in range(len(incoming)):
        var position = node.positions[i]
        if position >= 0:
            update[position] += incoming[i]
    parent.accumulate(_Array(grad.buffer.from_host(update^)))


def _propagate_scatter(node: _Node, grad: _Array) raises:
    ref base = node.parents[0][]
    ref source = node.parents[1][]
    if base.tracked and node.op == _SCATTER_SUM_WITH_BASE:
        base.accumulate(grad)
    if source.tracked or (base.tracked and node.op != _SCATTER_SUM_WITH_BASE):
        var incoming = grad.read()
        if source.tracked:
            var updates = List[Float32](capacity=len(node.positions))
            for position in node.positions:
                updates.append(0 if position < 0 else incoming[position])
            source.accumulate(_Array(grad.buffer.from_host(updates^)))
        if base.tracked and node.op != _SCATTER_SUM_WITH_BASE:
            for position in node.positions:
                if position >= 0:
                    incoming[position] = 0
            base.accumulate(_Array(grad.buffer.from_host(incoming^)))


def _propagate_cat(node: _Node, grad: _Array) raises:
    ref left = node.parents[0][]
    ref right = node.parents[1][]
    var axis = node.axis
    var sizes: List[Int] = [left.layout.shape[axis], right.layout.shape[axis]]
    var parts = _split_slices(node.layout.shape, sizes, axis)
    var layout = _Layout(node.layout.shape.copy(), node.layout.size)
    for i in range(2):
        ref parent = node.parents[i][]
        if parent.tracked:
            parent.accumulate(grad.dense(_slice(layout, parts[i]).forward))


def _propagate(node: _Node) raises:
    if node.op == _LEAF:
        return
    ref a = node.parents[0][]
    var grad = node.gradient()
    if node.op == MAT:
        if not node.saved:
            # An empty output or contraction contributes zero to both inputs.
            return
        ref b = node.parents[1][]
        var rank = len(a.layout.shape)
        var m = a.layout.shape[rank - 2]
        var k = a.layout.shape[rank - 1]
        var n = b.layout.shape[rank - 1]
        var batches = node.layout.size // m // n
        if a.tracked:
            a.accumulate(grad.matmul[MAT_BT](node.saved[1], m, n, k, batches))
        if b.tracked:
            b.accumulate(node.saved[0].matmul[MAT_AT](grad, k, m, n, batches))
    elif node.op == _TAKE:
        _propagate_take(node, grad)
    elif _SCATTER <= node.op <= _SCATTER_SUM_WITH_BASE:
        _propagate_scatter(node, grad)
    elif node.op == _CAT:
        _propagate_cat(node, grad)
    elif len(node.parents) == 2:
        for side in range(2):
            ref parent = node.parents[side][]
            if not parent.tracked:
                continue
            var update = grad.copy()
            if node.op == MUL:
                update = update.binary[MUL](node.saved[1 - side])
            elif side == 1 and node.op == SUB:
                update = update.scale(-1)
            parent.accumulate(
                update.remap[True](
                    parent.layout.shape, node.layout.shape, parent.layout.size
                )
            )
    elif node.op == _CUMSUM:
        var lines = _AxisLines(a.layout.shape, node.axis, a.layout.size)
        a.accumulate(grad.scan_sum[True](lines))
    elif node.op == _SUM or node.op == _EXTREME or node.op == _PRODUCT:
        if node.op == _EXTREME:
            grad = grad.binary[MUL](node.saved[1])
        var expanded = grad.remap[False](
            node.layout.shape, a.layout.shape, a.layout.size
        )
        if node.op == _EXTREME or node.op == _PRODUCT:
            expanded = expanded.binary[MUL](node.saved[0])
        a.accumulate(expanded)
    elif node.op == RELU:
        a.accumulate(grad.binary[RELU_BACK](node.saved[0]))
    elif RECIPROCAL <= node.op <= LOG2:
        ref saved = node.saved[0]
        var derivative: _Array
        match node.op:
            case == RECIPROCAL:
                derivative = saved.binary[MUL](saved).scale(-1)
            case == SQRT:
                derivative = saved.unary[RECIPROCAL]().scale(0.5)
            case == SIN:
                derivative = saved.unary[COS]()
            case == COS:
                derivative = saved.unary[SIN]().scale(-1)
            case == LOG:
                derivative = saved.unary[RECIPROCAL]()
            case == LOG2:
                derivative = saved.unary[RECIPROCAL]().scale(1.4426950408889634)
            case == EXP2:
                derivative = saved.scale(0.6931471805599453)
            case _:
                derivative = saved.copy()
        a.accumulate(grad.binary[MUL](derivative))
    elif node.op == _MOVE:
        if case .Some(inverse) = node.inverse:
            a.accumulate(grad.dense(inverse))
        else:
            raise Error("movement gradient requires an inverse layout")
    elif node.op == _EXPAND:
        a.accumulate(
            grad.remap[True](a.layout.shape, node.layout.shape, a.layout.size)
        )
    else:
        a.accumulate(grad)
