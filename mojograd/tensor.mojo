from std.collections import Dict, Set
from std.math import inf
from std.memory import ArcPointer, bitcast

from .dtype import _width

from .storage import (
    _channel_pattern,
    GPU,
    _Array,
    _BinaryKernel,
    _launch_binary_custom,
    _broadcast_shape,
    _same_device,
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
from .random import RNG
from .einsum import _Einsum
from .decomposition import _qr, _svd
from .spatial import (
    _Windows,
    _kernel_extent,
    _resize_selection,
    _spatial_add,
    _spatial_args,
    _spatial_pads,
)
from .reduction import (
    _Reduction,
    _AxisLines,
    _all_axes,
    _ADD_REDUCE,
    _MUL_REDUCE,
    _MIN_REDUCE,
    _MAX_REDUCE,
)
from .pointwise import (
    RECIPROCAL,
    SQRT,
    SIN,
    COS,
    EXP,
    EXP2,
    LOG,
    LOG2,
    SIGMOID,
    TANH,
)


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
comptime _TAKE_BACK = 35
comptime _CUMSUM_BACK = 36
comptime _MASK = 37
comptime _CUSTOM = -1  # Tape-only tag outside the scalar kernel opcodes.
comptime _TRANSFER = -2
comptime _LINEAR_T = -3  # x @ W.T with W stored [out, in]; no transpose copy.
comptime _WINDOW_MAX = -4  # max over tiled windows without materializing them
comptime _CROSS_ENTROPY = -5  # per-row smoothed cross entropy, labels saved

comptime _CustomForward = def(List[Tensor]) thin raises -> Tensor
comptime _CustomBackward = def(Int, Tensor, List[Tensor]) thin raises -> Tensor


struct CustomKernel(Copyable):
    """Named FP32 forward and optional per-input adjoint implementations.

    Callbacks are synchronous on the host and may enqueue device work.
    Treat supplied tensors as read-only. The adjoint receives the operand
    index, incoming gradient, and forward inputs in their original order.
    """

    var name: String
    var forward: _CustomForward
    var backward: Optional[_CustomBackward]

    def __init__(
        out self,
        var name: String,
        forward: _CustomForward,
        backward: Optional[_CustomBackward] = None,
    ):
        self.name = name^
        self.forward = forward
        self.backward = backward

    def _check_result(
        self, result: Tensor, input: Tensor, shape: List[Int]
    ) raises:
        input._node[].data.check_device(result._node[].data)
        if result._node[].layout.shape != shape:
            raise Error(
                t"custom kernel {self.name} returned an unexpected shape"
            )

    def _adjoint(
        self, index: Int, grad: Tensor, inputs: List[Tensor]
    ) raises -> Tensor:
        if case .Some(backward) = self.backward:
            var result = backward(index, grad, inputs)
            self._check_result(result, inputs[index], inputs[index].shape())
            return result^
        raise Error(t"custom kernel {self.name} has no backward rule")


struct _Node:
    var data: _Array
    var layout: _Layout
    var grad: Optional[ArcPointer[Self]]
    var tracked: Bool
    var op: Int
    var parents: List[ArcPointer[Self]]
    var inverse: Optional[_Layout]
    var saved: List[_Array]
    var axis: Int
    var positions: List[Int]
    # Nonzero when `positions` is one tile repeated over blocks of this size.
    var position_plane: Int
    var custom: Optional[CustomKernel]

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
        self.position_plane = 0
        self.custom = None

    def __deinit__(deinit self):
        # Make destruction explicit for the recursively owned ArcPointer fields.
        pass

    def accumulate(mut self, var update: _Array, *, adopt: Bool = False) raises:
        if case .Some(grad) = self.grad:
            ref data = grad[].data
            data.buffer.copy_from(data.binary[ADD](update).buffer)
        else:
            self.grad = ArcPointer(
                Self(
                    update^ if adopt else update.saved_from(update),
                    _Layout(self.layout.shape.copy(), self.layout.size),
                    False,
                )
            )

    def dense(self) raises -> _Array:
        return self.data.dense(self.layout)

    def gradient(self) raises -> _Array:
        if case .Some(grad) = self.grad:
            return grad[].data.copy()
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

    def ndim(self) -> Int:
        return len(self._node[].layout.shape)

    def numel(self) -> Int:
        return self._node[].layout.size

    def size(self, axis: Int) raises -> Int:
        return self._node[].layout.axis_size(axis)

    def element_size(self) -> Int:
        return _width[DType.float32]()

    def nbytes(self) raises -> Int:
        """Count bytes of logical elements, including repeated elements."""
        return self._node[].layout.nbytes(self.element_size())

    def dtype(self) -> DType:
        return self._node[].data.buffer.dtype

    def is_gpu(self) -> Bool:
        return Bool(self._node[].data.buffer.device)

    def device(self) -> Optional[GPU]:
        return self._node[].data.buffer.device.copy()

    def to(self, device: Optional[GPU] = None) raises -> Self:
        """Move logical values to a device (None is CPU), preserving autograd.
        """
        ref node = self._node[]
        if _same_device(node.data.buffer.device, device):
            return self.copy()
        return self._result(
            _Array(node.data.buffer.transfer(node.layout, device)),
            _Layout(self.shape(), node.layout.size),
            _TRANSFER,
            [self._node.copy()],
        )

    def shares_storage(self, other: Self) -> Bool:
        return self._node[].data.buffer.shares_storage(
            other._node[].data.buffer
        )

    def is_same(self, other: Self) -> Bool:
        """Return whether both handles refer to the same tensor."""
        return Pointer(to=self._node[]) == Pointer(to=other._node[])

    def detach(self) -> Self:
        """Share the allocation and layout without propagating gradients."""
        ref node = self._node[]
        return Self(
            ArcPointer(_Node(node.data.copy(), node.layout.copy(), False))
        )

    def clone(self) raises -> Self:
        """Copy logical values to independent storage and preserve the gradient edge.
        """
        ref node = self._node[]
        return self._result(
            _Array(node.data.buffer.dense(node.layout, copy=True)),
            _Layout(self.shape(), node.layout.size),
            _RESHAPE,
            [self._node.copy()],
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

    def grad_tensor(self) raises -> Self:
        """Return the shared accumulated gradient until the next zero_grad."""
        if case .Some(grad) = self._node[].grad:
            return Self(grad.copy())
        raise Error(
            "gradient is unavailable before backward or after zero_grad"
        )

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

    @staticmethod
    def custom_kernel(
        kernel: CustomKernel, inputs: List[Self], shape: List[Int]
    ) raises -> Self:
        """Run a custom implementation and attach its explicit backward rule."""
        if not kernel.name or not inputs:
            raise Error("custom kernels require a name and at least one input")
        _ = _size(shape)
        var parents = List[ArcPointer[_Node]](capacity=len(inputs))
        var operands = List[Tensor](capacity=len(inputs))
        for input in inputs:
            inputs[0]._node[].data.check_device(input._node[].data)
            operands.append(input.detach())
            if kernel.backward:
                parents.append(input._node.copy())
        var value = kernel.forward(operands)
        kernel._check_result(value, inputs[0], shape)
        var result = value._result(
            value._node[].data.copy(),
            value._node[].layout.copy(),
            _CUSTOM,
            parents^,
        )
        if result._node[].tracked:
            result._node[].custom = kernel.copy()
            for input in inputs:
                var dense = input._node[].dense()
                result._node[].saved.append(
                    dense.saved_from(input._node[].data)
                )
        return result^

    @staticmethod
    def unsafe_launch_binary_kernel[
        compute: _BinaryKernel
    ](
        lhs: Self,
        rhs: Self,
        var shape: List[Int],
        parameters: Tuple[Int, Int] = (0, 0),
    ) raises -> Self:
        """Compute one scalar per output element from two dense FP32 inputs.

        The callback receives the flat output index, two read-only pointers to
        logical row-major input values, and two integer parameters. It must
        keep reads in bounds and use the pointers only for the current call.
        For GPU tensors it must compile for the device. Use custom_kernel to
        attach a backward rule.
        """
        var size = _size(shape)
        lhs._node[].data.check_device(rhs._node[].data)
        if size == 0:
            return Self(lhs._node[].data.filled(0, 0), shape^, False)
        return Self(
            _launch_binary_custom[compute](
                lhs._node[].dense(), rhs._node[].dense(), size, parameters
            ),
            shape^,
            False,
        )

    def _binary[op: Int](self, other: Self) raises -> Self:
        ref a = self._node[]
        ref b = other._node[]
        var shape = _broadcast_shape(a.layout.shape, b.layout.shape)
        var size = _size(shape)
        a.data.check_device(b.data)
        comptime if op == ADD or op == SUB:
            # Bias-like operands broadcast in the kernel instead of being
            # expanded to the full shape first.
            var a_full = a.layout.shape == shape
            var b_full = b.layout.shape == shape
            if a_full != b_full and size > 0:
                var pattern = _channel_pattern(
                    b.layout.shape, shape
                ) if a_full else _channel_pattern(a.layout.shape, shape)
                if pattern[0] > 0:
                    var data: _Array
                    if a_full:
                        data = a.dense().binary_channel[op](
                            b.dense(), pattern[0], pattern[1]
                        )
                    else:
                        data = b.dense().binary_channel[op, swap=True](
                            a.dense(), pattern[0], pattern[1]
                        )
                    return self._result(
                        data^,
                        _Layout(shape^, size),
                        op,
                        [self._node.copy(), other._node.copy()],
                    )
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
                ref output = result._node[].data
                result._node[].saved = [output.saved_from(output)]
        return result^

    def dropout(
        self, mut rng: RNG, p: Float64 = 0.5, *, training: Bool = False
    ) raises -> Self:
        """Mask and rescale values during training using the supplied RNG."""
        if not (p >= 0 and p <= 1):
            raise Error("dropout probability must be in [0, 1]")
        if not training or p == 0:
            return self.copy()
        ref node = self._node[]
        if p == 1:
            return Self(node.data.filled(node.layout.size, 0), self.shape(), False)
        var draws = rng._uniform_values[.float32](
            node.layout.size, self.is_gpu()
        )
        var threshold = Float32(p)
        for i in range(len(draws)):
            draws[i] = 1 if draws[i] >= threshold else 0
        var mask = _Array(node.data.buffer.from_host(draws^))
        var scale = Self(node.data.filled(1, Float32(1 / (1 - p))), [], False)
        return _masked_value(self, mask) * scale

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

    def tanh(self) raises -> Self:
        return self._unary[TANH]()

    def sigmoid(self) raises -> Self:
        return self._unary[SIGMOID]()

    def rsqrt(self) raises -> Self:
        return self.sqrt().reciprocal()

    def tan(self) raises -> Self:
        return self.sin() / self.cos()

    def matmul(self, other: Self) raises -> Self:
        """Multiply vectors or matrices with right-aligned batch broadcasting.
        """
        var plan = _MatmulShape(
            self._node[].layout.shape, other._node[].layout.shape
        )
        self._node[].data.check_device(other._node[].data)
        if plan.size == 0 or plan.k == 0:
            return self._result(
                self._node[].data.filled(plan.size, 0),
                _Layout(plan.output.copy(), plan.size),
                MAT,
                [self._node.copy(), other._node.copy()],
            )

        var batches = plan.size // plan.m // plan.n
        var a = self.unsqueeze(0) if plan.a_vector else self.copy()
        var b = other.unsqueeze(-1) if plan.b_vector else other.copy()
        var expanded_a = _matrix_shape(plan.batch, plan.m, plan.k)
        var expanded_b = _matrix_shape(plan.batch, plan.k, plan.n)
        if a.shape() != expanded_a:
            a = a.expand(expanded_a^)
        if b.shape() != expanded_b:
            b = b.expand(expanded_b^)

        var left = a._node[].dense()
        var right = b._node[].dense()
        var data = left.matmul[MAT](right, plan.m, plan.k, plan.n, batches)
        var result = self._result(
            data^,
            _Layout(_matrix_shape(plan.batch, plan.m, plan.n), plan.size),
            MAT,
            [a._node.copy(), b._node.copy()],
        )
        if result._node[].tracked:
            if b._node[].tracked:
                left = left.saved_from(a._node[].data)
            if a._node[].tracked:
                right = right.saved_from(b._node[].data)
            result._node[].saved = [left^, right^]
        if plan.a_vector or plan.b_vector:
            return result.reshape(plan.output.copy())
        return result^

    def _linear_t(self, weight: Self) raises -> Self:
        """Return `self @ weight.T` for a dense `[out, in]` leaf weight.

        The transpose is folded into the GEMM, so neither the forward pass nor
        the weight gradient materializes a transposed copy.
        """
        ref w = weight._node[]
        ref x = self._node[]
        x.data.check_device(w.data)
        var shape = x.layout.shape.copy()
        var k = shape[len(shape) - 1]
        var n = w.layout.shape[0]
        if w.layout.shape[1] != k:
            raise Error("linear input features do not match the weight")
        var rows = x.layout.size // k
        var left = x.dense()
        var right = w.data.copy()
        var data = left.matmul[MAT_BT](right, rows, k, n)
        shape[len(shape) - 1] = n
        var result = self._result(
            data^,
            _Layout(shape^, rows * n),
            _LINEAR_T,
            [self._node.copy(), weight._node.copy()],
        )
        if result._node[].tracked:
            if w.tracked:
                left = left.saved_from(x.data)
            if x.tracked:
                right = right.saved_from(w.data)
            result._node[].saved = [left^, right^]
        return result^

    def conv2d(
        self,
        weight: Self,
        bias: Optional[Self] = None,
        *,
        groups: Int = 1,
        stride: List[Int] = [],
        dilation: List[Int] = [],
        padding: List[Int] = [],
    ) raises -> Self:
        """Cross-correlate NCHW-style tensors over one or more spatial axes.

        A one-element option list applies to every axis. Padding also accepts
        explicit pairs, ordered from the last spatial axis to the first.
        """
        var input_shape = self.shape()
        var filter_shape = weight.shape()
        var rank = len(input_shape)
        if rank < 3 or len(filter_shape) != rank or groups <= 0:
            raise Error("invalid convolution rank or groups")
        var batch = input_shape[0]
        var channels = input_shape[1]
        var outputs = filter_shape[0]
        var per_group = filter_shape[1]
        if (
            channels % groups
            or channels // groups != per_group
            or outputs % groups
        ):
            raise Error("convolution channels do not match groups and weights")
        self._node[].data.check_device(weight._node[].data)
        if case .Some(offset) = bias:
            if offset.shape() != [outputs]:
                raise Error(
                    "convolution bias must have one value per output channel"
                )
            self._node[].data.check_device(offset._node[].data)
        var steps = _spatial_args(stride, rank - 2, 1)
        var plan = _Windows(
            List[Int](input_shape[2:]),
            List[Int](filter_shape[2:]),
            steps,
            dilation,
            padding,
        )
        var spatial_size = _size(plan.output)
        var taps = plan.kernel_size
        var inner = _size([per_group, taps])
        # im2col for one group of one sample, already in [spatial, channel *
        # tap] order: each window lists its taps for every group channel.
        var tile = List[Int](capacity=_size([spatial_size, inner]))
        for window in range(spatial_size):
            var first = window * taps
            for channel in range(per_group):
                var base = channel * plan.plane_size
                for tap in range(taps):
                    var position = plan.positions[first + tap]
                    tile.append(-1 if position < 0 else base + position)
        var samples = self._take_tiled(
            [batch, groups, spatial_size, inner],
            tile,
            _size([per_group, plan.plane_size]),
        )
        var shape = List[Int](capacity=rank)
        shape.extend([batch, outputs])
        shape.extend(plan.output.copy())
        # Fold the batch into the GEMM rows so each group runs one large
        # product and the shared filters are never broadcast per sample.
        var rows = _size([batch, spatial_size])
        var per_output = outputs // groups
        var result: Self
        if groups == 1:
            var flat = samples.reshape([rows, inner])
            var filters = weight.reshape([outputs, inner]).contiguous()
            ref w = filters._node[]
            var product: Self
            if w.layout.offset == 0 and w.layout.size == w.data.size():
                product = flat._linear_t(filters)
            else:
                product = flat.matmul(filters.permute([1, 0]))
            # Split the spatial axes first so the NCHW view is one strided
            # map, which materializes row by row.
            var nhwc = List[Int](capacity=rank)
            nhwc.append(batch)
            nhwc.extend(plan.output.copy())
            nhwc.append(outputs)
            var order: List[Int] = [0, rank - 1]
            for axis in range(1, rank - 1):
                order.append(axis)
            result = product.reshape(nhwc^).permute(order)
        else:
            var stacked = samples.permute([1, 0, 2, 3]).reshape(
                [groups, rows, inner]
            )
            var filters = weight.reshape([groups, per_output, inner])
            result = (
                stacked.matmul(filters.permute([0, 2, 1]))
                .reshape([groups, batch, spatial_size, per_output])
                .permute([1, 0, 3, 2])
                .reshape(shape^)
            )
        if case .Some(offset) = bias:
            var bias_shape = List[Int](length=rank, fill=1)
            bias_shape[1] = outputs
            return result + offset.reshape(bias_shape^)
        return result^

    def conv_transpose2d(
        self,
        weight: Self,
        bias: Optional[Self] = None,
        *,
        groups: Int = 1,
        stride: List[Int] = [],
        dilation: List[Int] = [],
        padding: List[Int] = [],
        output_padding: List[Int] = [],
    ) raises -> Self:
        """Transpose a strided convolution in the spatial dimensions."""
        var shape = self.shape()
        var filters = weight.shape()
        var rank = len(shape)
        if rank < 3 or len(filters) != rank or groups <= 0:
            raise Error("invalid transposed convolution rank or groups")
        if filters[0] != shape[1] or filters[0] % groups:
            raise Error(
                "transposed convolution channels do not match groups and"
                " weights"
            )
        self._node[].data.check_device(weight._node[].data)
        var steps = _spatial_args(stride, rank - 2, 1)
        var spacing = _spatial_args(dilation, rank - 2, 1)
        var extra = _spatial_args(output_padding, rank - 2, 0)
        var pads = _spatial_pads(padding, rank - 2)
        var inserted_shape = List[Int](shape[:2])
        var expanded_shape = List[Int](shape[:2])
        var insert_pads: List[Tuple[Int, Int]] = [(0, 0), (0, 0)]
        var bounds: List[Tuple[Int, Int]] = [(0, shape[0]), (0, shape[1])]
        var flipped_pads = List[Int](length=2 * (rank - 2), fill=0)
        var reverse: List[Slice] = [Slice(), Slice()]
        for axis in range(rank - 2):
            var size = shape[axis + 2]
            var step = steps[axis]
            if size == 0 or step <= 0 or extra[axis] < 0:
                raise Error(
                    "transposed convolution needs positive inputs and stride,"
                    " and nonnegative output padding"
                )
            inserted_shape.extend([size, 1])
            insert_pads.extend([(0, 0), (0, step - 1)])
            var expanded = _size([size, step])
            expanded_shape.append(expanded)
            bounds.append((0, expanded - (step - 1)))
            var extent = _kernel_extent(filters[axis + 2], spacing[axis]) - 1
            var (before, after) = pads[axis]
            if before == Int.MIN or after == Int.MIN:
                raise Error("transposed convolution padding exceeds Int")
            var pad_axis = 2 * (rank - 3 - axis)
            flipped_pads[pad_axis] = _spatial_add(extent, -before)
            flipped_pads[pad_axis + 1] = _spatial_add(
                _spatial_add(extent, -after), extra[axis]
            )
            reverse.append(Slice(step=-1))

        var grouped = List[Int](filters[2:])
        grouped.insert(0, filters[1])
        grouped.insert(0, filters[0] // groups)
        grouped.insert(0, groups)
        var order: List[Int] = [0, 2, 1]
        for axis in range(3, rank + 1):
            order.append(axis)
        filters[0] = _size([groups, grouped[2]])
        filters[1] = grouped[1]
        var flipped = (
            weight.reshape(grouped^)
            .permute(order)
            .reshape(filters^)
            .slice(reverse)
        )
        var expanded = self.copy()
        if steps != List[Int](length=rank - 2, fill=1):
            expanded = (
                self.reshape(inserted_shape^)
                .pad(insert_pads)
                .reshape(expanded_shape^)
                .shrink(bounds)
            )
        return expanded.conv2d(
            flipped, bias, groups=groups, dilation=spacing, padding=flipped_pads
        )

    def avg_pool2d(
        self,
        kernel_size: List[Int] = [2, 2],
        *,
        stride: List[Int] = [],
        dilation: List[Int] = [],
        padding: List[Int] = [],
        ceil_mode: Bool = False,
        count_include_pad: Bool = True,
    ) raises -> Self:
        """Average windows over the trailing axes."""
        var plan = self._pool_plan(
            kernel_size, stride, dilation, padding, ceil_mode
        )
        var windows = self._pool_windows(plan, 0)
        if count_include_pad and not ceil_mode:
            return windows.mean(-1)
        ref counts = (
            plan.padded_counts if count_include_pad else plan.valid_counts
        )
        var divisors = List[Float32](capacity=len(counts))
        for count in counts:
            divisors.append(Float32(count))
        var denominator = Self(
            _Array(self._node[].data.buffer.from_host(divisors^)),
            plan.output.copy(),
            False,
        )
        return windows.sum(-1) / denominator

    def max_pool2d(
        self,
        kernel_size: List[Int] = [2, 2],
        *,
        stride: List[Int] = [],
        dilation: List[Int] = [],
        padding: List[Int] = [],
        ceil_mode: Bool = False,
    ) raises -> Self:
        """Take the maximum of each window, with padding set to negative infinity.
        """
        var plan = self._pool_plan(
            kernel_size, stride, dilation, padding, ceil_mode
        )
        if plan.plane_size == 0 or plan.kernel_size == 0:
            return self._pool_windows(plan, -inf[DType.float32]()).max(-1)
        return self._window_max(plan)

    def _cross_entropy_rows(
        self, labels: _Array, smoothing: Float32
    ) raises -> Self:
        """Per-row `-(log_softmax(self, 1) * mixture).sum(1)` for dense
        `[rows, classes]` logits and float class labels, in one kernel."""
        ref node = self._node[]
        var classes = node.layout.shape[1]
        var input = node.dense()
        var rows = input.cross_entropy_rows(labels, classes, smoothing)
        var count = rows.size()
        var result = self._result(
            rows^, _Layout([count], count), _CROSS_ENTROPY, [self._node.copy()]
        )
        if result._node[].tracked:
            ref out = result._node[]
            out.saved = [input.saved_from(node.data), labels.copy()]
            out.axis = Int(bitcast[DType.uint32](smoothing))
        return result^

    def _window_max(self, plan: _Windows) raises -> Self:
        """`_pool_windows(plan, -inf).max(-1)` in one pass over the input."""
        ref node = self._node[]
        ref shape = node.layout.shape
        var split = len(shape) - len(plan.output)
        var output = List[Int](shape[:split])
        output.extend(plan.output.copy())
        var input = node.dense()
        var reduced = input.window_max(
            plan.positions, plan.kernel_size, plan.plane_size, -inf[DType.float32]()
        )
        var maxima = reduced[0].copy()
        var size = maxima.size()
        var result = self._result(
            maxima.copy(),
            _Layout(output^, size),
            _WINDOW_MAX,
            [self._node.copy()],
        )
        if result._node[].tracked:
            ref out = result._node[]
            out.saved = [
                input.saved_from(node.data),
                maxima^,
                reduced[1].copy(),
            ]
            out.positions = plan.positions.copy()
            out.position_plane = plan.plane_size
            out.axis = plan.kernel_size
        return result^

    def max_pool2d_with_indices(
        self,
        kernel_size: List[Int] = [2, 2],
        *,
        stride: List[Int] = [],
        dilation: List[Int] = [],
        padding: List[Int] = [],
        ceil_mode: Bool = False,
    ) raises -> Tuple[Self, TypedTensor[.int32]]:
        """Return max values and the first matching flattened spatial indices.
        """
        var plan = self._pool_plan(
            kernel_size, stride, dilation, padding, ceil_mode
        )
        if plan.plane_size > Int(Int32.MAX):
            raise Error("pooling spatial indices exceed int32")
        var windows = self._pool_windows(plan, -inf[DType.float32]())
        var values = windows.max(-1)
        var indices = windows._node[].data.pool_indices(
            values._node[].dense(),
            plan.positions,
            plan.kernel_size,
            plan.plane_size,
        )
        var index_layout = _Layout(values.shape(), values._node[].layout.size)
        return (values^, TypedTensor[.int32](indices^, index_layout^))

    def _pool_plan(
        self,
        kernel_size: List[Int],
        stride: List[Int],
        dilation: List[Int],
        padding: List[Int],
        ceil_mode: Bool,
    ) raises -> _Windows:
        var shape = self.shape()
        var split = len(shape) - len(kernel_size)
        if split < 0:
            raise Error("pooling kernel exceeds input rank")
        return _Windows(
            List[Int](shape[split:]),
            kernel_size,
            stride,
            dilation,
            padding,
            ceil_mode,
        )

    def _pool_windows(self, plan: _Windows, fill: Float32) raises -> Self:
        ref shape = self._node[].layout.shape
        var split = len(shape) - len(plan.output)
        var windows = List[Int](shape[:split])
        windows.extend(plan.output.copy())
        windows.append(plan.kernel_size)
        if plan.plane_size == 0:
            return self._take(plan.selection(List[Int](shape[:split])), fill)
        return self._take_tiled(windows, plan.positions, plan.plane_size, fill)

    def max_unpool2d(
        self,
        indices: TypedTensor[.int32],
        kernel_size: List[Int] = [2, 2],
        *,
        stride: List[Int] = [],
        dilation: List[Int] = [],
        padding: List[Int] = [],
        output_size: List[Int] = [],
    ) raises -> Self:
        """Scatter pooled values back to their spatial indices, summing repeats.
        """
        var shape = self.shape()
        var rank = len(shape) - 2
        if rank <= 0 or indices.shape() != shape:
            raise Error("unpool indices must match an NC-spatial input")
        self._node[].data.buffer.check_device(indices._buffer)
        var spatial = List[Int](capacity=rank)
        if output_size:
            if len(output_size) < rank:
                raise Error("unpool output size lacks spatial dimensions")
            spatial = List[Int](output_size[len(output_size) - rank :])
        else:
            if len(kernel_size) != rank:
                raise Error("unpool kernel requires one size per spatial axis")
            var steps = _spatial_args(
                stride, rank, 1
            ) if stride else kernel_size.copy()
            var spacing = _spatial_args(dilation, rank, 1)
            var pads = _spatial_pads(padding, rank)
            for axis in range(rank):
                var step = steps[axis]
                var width = shape[axis + 2]
                if step <= 0 or width <= 0:
                    raise Error(
                        "unpool stride and input extent must be positive"
                    )
                var (before, after) = pads[axis]
                if before == Int.MIN or after == Int.MIN:
                    raise Error("unpool padding exceeds Int")
                var length = _spatial_add(
                    _size([width - 1, step]),
                    _kernel_extent(kernel_size[axis], spacing[axis]),
                )
                spatial.append(
                    _spatial_add(_spatial_add(length, -before), -after)
                )
        var plane = _size(spatial)
        var input_plane = _size(List[Int](shape[2:]))
        var target = List[Int](shape[:2])
        target.extend(spatial^)
        var size = _size(target)
        var values = indices.values()
        var positions = List[Int](capacity=len(values))
        for i in range(len(values)):
            var index = Int(values[i])
            positions.append(
                -1 if index < 0
                or index >= plane else (i // input_plane) * plane + index
            )
        return _take_adjoint(self, target, size, positions)

    def interpolate(
        self,
        size: List[Int],
        mode: String = "linear",
        *,
        align_corners: Bool = False,
    ) raises -> Self:
        """Resize trailing axes using linear, nearest, or nearest-exact sampling.
        """
        var rank = len(self._node[].layout.shape)
        if not size or len(size) > rank:
            raise Error("invalid interpolation rank")
        if mode != "linear" and mode != "nearest" and mode != "nearest-exact":
            raise Error("invalid interpolation mode")
        if align_corners and mode != "linear":
            raise Error("align_corners requires linear interpolation")
        var result = self.copy()
        for i in reversed(range(len(size))):
            var axis = rank - len(size) + i
            var out_size = size[i]
            var shape = result.shape()
            var in_size = shape[axis]
            if out_size < 0 or (out_size == 0 and mode != "linear"):
                raise Error("invalid interpolation size")
            var low = List[Int](capacity=out_size)
            if mode != "linear":
                var scale = Float32(in_size) / Float32(out_size)
                var shift: Float32 = 0.5 if mode == "nearest-exact" else 0
                for j in range(out_size):
                    var index = Int(scale * (Float32(j) + shift))
                    low.append(index if 0 <= index < in_size else -1)
                result = result._take(_resize_selection(shape, axis, low))
                continue

            var high = List[Int](capacity=out_size)
            var weights = List[Float32](capacity=out_size)
            var denominator = out_size - 1 if align_corners else _size(
                [out_size, 2]
            )
            if out_size > 0:
                _ = _size([in_size, _size([out_size, 2])])
            for j in range(out_size):
                var numerator = j * (in_size - 1) if align_corners else (
                    (2 * j + 1) * in_size - out_size
                )
                numerator = max(0, min(numerator, (in_size - 1) * denominator))
                var (index, fraction) = divmod(numerator, max(1, denominator))
                low.append(-1 if in_size == 0 else index)
                high.append(-1 if in_size == 0 else index + Int(fraction != 0))
                weights.append(Float32(fraction) / Float32(denominator))
            var start = result._take(_resize_selection(shape, axis, low))
            var end = result._take(_resize_selection(shape, axis, high))
            var weight_shape = List[Int](length=rank, fill=1)
            weight_shape[axis] = out_size
            var weight = Self(
                _Array(result._node[].data.buffer.from_host(weights^)),
                weight_shape^,
                False,
            )
            result = start + (end - start) * weight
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
        var size = len(selection.positions)
        var result = self._result(
            _Array(self._node[].dense().buffer.take(selection.positions, fill)),
            _Layout(selection.shape.copy(), size),
            _TAKE,
            [self._node.copy()],
        )
        if result._node[].tracked:
            result._node[].positions = selection.positions.copy()
        return result^

    def _take_tiled(
        self, shape: List[Int], tile: List[Int], plane: Int, fill: Float32 = 0
    ) raises -> Self:
        """Read `tile` from each consecutive `plane`-element dense block.

        Equivalent to `_take` with the tile repeated at offsets of `plane`,
        but the host builds and uploads one tile instead of the full map.
        """
        var dense = self._node[].dense()
        var data = dense.buffer.take_tiled(tile, plane, fill)
        var size = data.size
        var result = self._result(
            _Array(data^),
            _Layout(shape.copy(), size),
            _TAKE,
            [self._node.copy()],
        )
        if result._node[].tracked:
            result._node[].positions = tile.copy()
            result._node[].position_plane = plane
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
        """Assign broadcast values to a leaf or through an untracked view."""
        ref node = self._node[]
        if self.is_same(source):
            return
        if node.tracked and node.op != _LEAF:
            raise Error("assign requires a leaf or an untracked view")
        ref src = source._node[]
        if (
            node.layout.shape == src.layout.shape
            and node.layout.contiguous()
            and node.layout.offset == 0
            and node.layout.size == node.data.size()
        ):
            node.data.buffer.copy_from(src.dense().buffer)
        else:
            self._typed_view().assign(source._typed_view())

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
            ref output = result._node[].data
            result._node[].saved = [output.saved_from(output)]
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
                ref output = result._node[].data
                result._node[].saved = [
                    input.saved_from(node.data),
                    output.saved_from(output),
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
        return self._cumsum[False](axis)

    def _cumsum[reverse: Bool](self, axis: Int) raises -> Self:
        ref node = self._node[]
        var lines = _AxisLines(node.layout.shape, axis, node.layout.size)
        var data = node.dense().scan_sum[reverse](lines)
        var result = self._result(
            data^,
            _Layout(self.shape(), node.layout.size),
            _CUMSUM_BACK if reverse else _CUMSUM,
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
        if self._node[].layout.shape or not self._node[].tracked:
            raise Error("backward requires a tracked scalar output")
        self._backward(self._unit_seed())

    def backward(self, gradient: Self) raises:
        """Accumulate gradients from an explicit seed of the output shape."""
        if not self._node[].tracked:
            raise Error("backward requires a tracked output")
        self._check_seed(gradient)
        # A supplied seed can itself be a gradient that this pass accumulates.
        self._backward(gradient.detach().clone())

    def _backward(self, seed: Self) raises:
        var order = self._gradient_order()
        var gradients = self._differentiate(order, seed, False)
        # A gradient buffer handed to exactly one node in this pass can become
        # that node's .grad without a copy; shared buffers are copied.
        var handed = Set[Int]()
        for tape_node in order:
            ref node = tape_node[]
            var key = Int(Pointer(to=node))
            if key in gradients:
                var update = gradients[key]._node[].dense()
                var identity = Int(Pointer(to=update.buffer._allocation[]))
                var adopt = (
                    identity not in handed
                    and not update.buffer.shares_storage(node.data.buffer)
                )
                handed.add(identity)
                node.accumulate(update^, adopt=adopt)
            else:
                node.accumulate(
                    node.data.filled(node.layout.size, 0), adopt=True
                )

    def gradient(self, targets: List[Self]) raises -> List[Self]:
        """Return gradients of a scalar with a unit seed."""
        return self.gradient(targets, self._unit_seed())

    def gradient(
        self, targets: List[Self], gradient: Self
    ) raises -> List[Self]:
        """Return differentiable gradients without mutating accumulated gradients.
        """
        self._check_seed(gradient)
        var gradients = self._differentiate(
            self._gradient_order(), gradient, True
        )
        var results = List[Self](capacity=len(targets))
        for target in targets:
            ref node = target._node[]
            var key = Int(Pointer(to=node))
            if key in gradients:
                results.append(gradients[key].copy())
            else:
                results.append(
                    Self(
                        node.data.filled(node.layout.size, 0),
                        target.shape(),
                        False,
                    )
                )
        return results^

    def _unit_seed(self) raises -> Self:
        ref node = self._node[]
        if node.layout.shape:
            raise Error(
                "a non-scalar output requires an explicit gradient seed"
            )
        return Self(node.data.filled(1, 1), [], False)

    def _check_seed(self, seed: Self) raises:
        ref node = self._node[]
        if node.layout.shape != seed._node[].layout.shape:
            raise Error("backward seed shape must match the output")
        node.data.check_device(seed._node[].data)

    def _gradient_order(self) -> List[ArcPointer[_Node]]:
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
            stack.append((entry[0].copy(), True))
            for parent in node.parents:
                if parent[].tracked:
                    stack.append((parent.copy(), False))

        return order^

    def _differentiate(
        self, order: List[ArcPointer[_Node]], seed: Self, record: Bool
    ) raises -> Dict[Int, Self]:
        var gradients = Dict[Int, Self]()
        gradients[Int(Pointer(to=self._node[]))] = seed.copy()
        for i in reversed(range(len(order))):
            ref current = order[i][]
            var key = Int(Pointer(to=current))
            if key in gradients:
                var incoming = gradients[key].copy()
                _propagate(order[i], incoming, record, gradients)
        return gradients^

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


struct _MatmulShape:
    var batch: List[Int]
    var output: List[Int]
    var size: Int
    var m: Int
    var k: Int
    var n: Int
    var a_vector: Bool
    var b_vector: Bool

    def __init__(out self, left: List[Int], right: List[Int]) raises:
        var a_rank = len(left)
        var b_rank = len(right)
        if a_rank == 0 or b_rank == 0:
            raise Error(
                "matmul requires both operands to have at least one axis"
            )
        self.a_vector = a_rank == 1
        self.b_vector = b_rank == 1
        self.m = 1 if self.a_vector else left[a_rank - 2]
        self.k = left[a_rank - 1]
        self.n = 1 if self.b_vector else right[b_rank - 1]
        if self.k != right[max(0, b_rank - 2)]:
            raise Error("matmul inner dimensions must match")
        self.batch = _broadcast_shape(
            List[Int](left[: max(0, a_rank - 2)]),
            List[Int](right[: max(0, b_rank - 2)]),
        )
        self.output = self.batch.copy()
        if not self.a_vector:
            self.output.append(self.m)
        if not self.b_vector:
            self.output.append(self.n)
        self.size = _size(self.output)


def _matrix_shape(batch: List[Int], rows: Int, cols: Int) -> List[Int]:
    var shape = batch.copy()
    shape.append(rows)
    shape.append(cols)
    return shape^


def _append_fp32(mut output: List[Float32], values: List[Float64]):
    for value in values:
        output.append(Float32(value))


def _add_gradient(
    mut gradients: Dict[Int, Tensor], parent: ArcPointer[_Node], update: Tensor
) raises:
    var key = Int(Pointer(to=parent[]))
    if key in gradients:
        gradients[key] = gradients[key] + update
    else:
        gradients[key] = update.copy()


def _saved_value(
    data: _Array, shape: List[Int], original: ArcPointer[_Node], record: Bool
) raises -> Tensor:
    # The derivative uses the old values but still depends on the original node.
    var value = Tensor(data.copy(), shape.copy(), record and original[].tracked)
    if value._node[].tracked:
        value._node[].op = _EXPAND
        value._node[].parents = [original.copy()]
    return value^


def _kept_axes(kept: List[Int], full: List[Int]) -> List[Int]:
    var axes = List[Int]()
    var leading = len(full) - len(kept)
    for axis in range(len(full)):
        if axis < leading or kept[axis - leading] != full[axis]:
            axes.append(axis)
    return axes^


def _unbroadcast(gradient: Tensor, shape: List[Int]) raises -> Tensor:
    return gradient.sum(axes=_kept_axes(shape, gradient.shape())).reshape(
        shape.copy()
    )


def _take_adjoint(
    grad: Tensor,
    shape: List[Int],
    size: Int,
    positions: List[Int],
    plane: Int = 0,
) raises -> Tensor:
    var dense = grad._node[].dense()
    var result = grad._result(
        dense.take_adjoint_tiled(
            size, positions, plane
        ) if plane else dense.take_adjoint(size, positions),
        _Layout(shape.copy(), size),
        _TAKE_BACK,
        [grad._node.copy()],
    )
    if result._node[].tracked:
        result._node[].positions = positions.copy()
        result._node[].position_plane = plane
    return result^


def _masked_value(value: Tensor, mask: _Array) raises -> Tensor:
    ref node = value._node[]
    var result = value._result(
        mask.binary[MASK_EQUAL](node.dense(), s=1),
        _Layout(value.shape(), node.layout.size),
        _MASK,
        [value._node.copy()],
    )
    if result._node[].tracked:
        result._node[].saved = [mask.copy()]
    return result^


def _propagate_scatter(
    node: _Node, grad: Tensor, mut gradients: Dict[Int, Tensor]
) raises:
    ref base = node.parents[0]
    ref source = node.parents[1]
    if source[].tracked:
        _add_gradient(
            gradients,
            source,
            grad._take(
                _Selection(source[].layout.shape.copy(), node.positions.copy())
            ),
        )
    if base[].tracked:
        var update = grad.copy()
        if node.op != _SCATTER_SUM_WITH_BASE:
            var mask = List[Float32](length=node.layout.size, fill=1)
            for position in node.positions:
                if position >= 0:
                    mask[position] = 0
            update = _masked_value(
                grad, _Array(node.data.buffer.from_host(mask^))
            )
        _add_gradient(gradients, base, update)


def _propagate_cat(
    node: _Node, grad: Tensor, mut gradients: Dict[Int, Tensor]
) raises:
    var axis = node.axis
    var sizes: List[Int] = [
        node.parents[0][].layout.shape[axis],
        node.parents[1][].layout.shape[axis],
    ]
    var parts = _split_slices(node.layout.shape, sizes, axis)
    for i in range(2):
        if node.parents[i][].tracked:
            _add_gradient(gradients, node.parents[i], grad.slice(parts[i]))


def _matrix_transpose(value: Tensor) raises -> Tensor:
    var rank = len(value._node[].layout.shape)
    var axes = _all_axes(rank)
    axes[rank - 2] = rank - 1
    axes[rank - 1] = rank - 2
    return value.permute(axes)


def _propagate_linear_t(
    node: _Node, grad: Tensor, record: Bool, mut gradients: Dict[Int, Tensor]
) raises:
    ref x = node.parents[0]
    ref w = node.parents[1]
    var n = w[].layout.shape[0]
    var k = w[].layout.shape[1]
    var rows = node.layout.size // n
    if record:
        if x[].tracked:
            var weight = _saved_value(node.saved[1], w[].layout.shape, w, True)
            _add_gradient(gradients, x, grad @ weight)
        if w[].tracked:
            var input = _saved_value(node.saved[0], x[].layout.shape, x, True)
            _add_gradient(
                gradients,
                w,
                _matrix_transpose(grad.reshape([rows, n]))
                @ input.reshape([rows, k]),
            )
        return
    var incoming = grad._node[].dense()
    if x[].tracked:
        _add_gradient(
            gradients,
            x,
            Tensor(
                incoming.matmul[MAT](node.saved[1], rows, n, k),
                x[].layout.shape.copy(),
                False,
            ),
        )
    if w[].tracked:
        _add_gradient(
            gradients,
            w,
            Tensor(
                incoming.matmul[MAT_AT](node.saved[0], n, rows, k),
                [n, k],
                False,
            ),
        )


def _cross_entropy_composite(
    logits: Tensor, labels: _Array, smoothing: Float32
) raises -> Tensor:
    """The unfused graph that `_cross_entropy_rows` computes."""
    var rows = labels.size()
    var classes = logits.shape()[1]
    var shape: List[Int] = [rows, classes]
    var size = rows * classes
    var iota = List[Float32](capacity=classes)
    for c in range(classes):
        iota.append(Float32(c))
    var class_values = _Array(logits._node[].data.buffer.from_host(iota^))
    var left = labels.remap[False]([rows, 1], shape, size)
    var right = class_values.remap[False]([classes], shape, size)
    var targets = Tensor(left.binary[EQUAL](right), shape.copy(), False)
    var smooth = logits._node[].data.filled(1, smoothing / Float32(classes))
    var mixture = targets._scaled(1 - smoothing) + Tensor(smooth^, [], False)
    return -(logits.log_softmax(1) * mixture).sum(1)


def _propagate_cross_entropy(
    node: _Node, grad: Tensor, record: Bool, mut gradients: Dict[Int, Tensor]
) raises:
    ref a = node.parents[0]
    if not a[].tracked:
        return
    var smoothing = bitcast[DType.float32](UInt32(node.axis))
    ref shape = a[].layout.shape
    if record:
        var logits = _saved_value(node.saved[0], shape, a, True)
        var rows = _cross_entropy_composite(logits, node.saved[1], smoothing)
        _add_gradient(gradients, a, rows.gradient([logits.copy()], grad)[0])
        return
    _add_gradient(
        gradients,
        a,
        Tensor(
            node.saved[0].cross_entropy_adjoint(
                node.saved[1], grad._node[].dense(), shape[1], smoothing
            ),
            shape.copy(),
            False,
        ),
    )


def _propagate_window_max(
    node: _Node, grad: Tensor, record: Bool, mut gradients: Dict[Int, Tensor]
) raises:
    ref a = node.parents[0]
    if not a[].tracked:
        return
    var taps = node.axis
    var plane = node.position_plane
    ref input_shape = a[].layout.shape
    var windows = len(node.positions) // taps
    if record:
        # Differentiable composite: the masked, tie-scaled window adjoint.
        var x = _saved_value(node.saved[0], input_shape, a, False)
        var shape = node.layout.shape.copy()
        shape.append(taps)
        var window_values = x._take_tiled(
            shape, node.positions, plane, -inf[DType.float32]()
        )
        var expanded = node.saved[1].remap[False](
            node.layout.shape + [1], shape, window_values._node[].layout.size
        )
        var mask = Tensor(
            window_values._node[].data.binary[EQUAL](expanded),
            shape.copy(),
            False,
        )
        var ties = Tensor(
            node.saved[2].copy(), node.layout.shape + [1], False
        )
        var routed = (grad.reshape(node.layout.shape + [1]) * ties).expand(
            shape.copy()
        ) * mask
        _add_gradient(
            gradients,
            a,
            _take_adjoint(
                routed,
                input_shape,
                a[].layout.size,
                node.positions,
                plane,
            ),
        )
        return
    var incoming = grad._node[].dense()
    _add_gradient(
        gradients,
        a,
        Tensor(
            node.saved[0].window_max_adjoint(
                incoming,
                node.saved[1],
                node.saved[2],
                node.positions,
                taps,
                plane,
            ),
            input_shape.copy(),
            False,
        ),
    )
    _ = windows


def _propagate_matmul(
    node: _Node, grad: Tensor, record: Bool, mut gradients: Dict[Int, Tensor]
) raises:
    if not node.saved:
        # An empty output or contraction contributes zero to both inputs.
        return
    ref a = node.parents[0]
    ref b = node.parents[1]
    if record:
        if a[].tracked:
            var right = _saved_value(node.saved[1], b[].layout.shape, b, True)
            _add_gradient(gradients, a, grad @ _matrix_transpose(right))
        if b[].tracked:
            var left = _saved_value(node.saved[0], a[].layout.shape, a, True)
            _add_gradient(gradients, b, _matrix_transpose(left) @ grad)
        return

    var rank = len(a[].layout.shape)
    var m = a[].layout.shape[rank - 2]
    var k = a[].layout.shape[rank - 1]
    var n = b[].layout.shape[rank - 1]
    var batches = node.layout.size // m // n
    var incoming = grad._node[].dense()
    if a[].tracked:
        _add_gradient(
            gradients,
            a,
            Tensor(
                incoming.matmul[MAT_BT](node.saved[1], m, n, k, batches),
                a[].layout.shape.copy(),
                False,
            ),
        )
    if b[].tracked:
        _add_gradient(
            gradients,
            b,
            Tensor(
                node.saved[0].matmul[MAT_AT](incoming, k, m, n, batches),
                b[].layout.shape.copy(),
                False,
            ),
        )


def _product_gradient(
    node: ArcPointer[_Node], grad: Tensor, record: Bool
) raises -> Tensor:
    ref output = node[]
    ref parent = output.parents[0]
    ref shape = parent[].layout.shape
    ref kept = output.layout.shape
    var expanded = grad.expand(shape.copy())
    if parent[].layout.size == 0:
        return expanded^

    var input = _saved_value(output.saved[0], shape, parent, record)
    var product = _saved_value(output.saved[1], kept, node, record).expand(
        shape.copy()
    )
    var axes = _kept_axes(kept, shape)
    var zeros = output.saved[0].binary[EQUAL](output.saved[0].filled(1, 0))
    var ones = zeros.filled(1, 1)
    var nonzeros = ones.binary[SUB](zeros)
    var safe = _masked_value(input, nonzeros) + Tensor(
        zeros.copy(), shape.copy(), False
    )
    var count = zeros.remap[True](kept, shape, output.layout.size)
    var single_zero = count.binary[EQUAL](ones).remap[False](
        kept, shape, parent[].layout.size
    )
    var zero_weights = _masked_value(
        safe.prod(axes=axes, keepdim=True).expand(shape.copy()),
        single_zero.binary[MUL](zeros),
    )
    var nonzero_weights = _masked_value(product / safe, nonzeros)
    return expanded * (zero_weights + nonzero_weights)


def _propagate(
    tape_node: ArcPointer[_Node],
    grad: Tensor,
    record: Bool,
    mut gradients: Dict[Int, Tensor],
) raises:
    ref node = tape_node[]
    if node.op == _LEAF:
        return
    ref a = node.parents[0]
    match node.op:
        case == _TRANSFER:
            _add_gradient(gradients, a, grad.to(a[].data.buffer.device))
        case == _CUSTOM:
            if case .Some(kernel) = node.custom:
                var inputs = List[Tensor](capacity=len(node.parents))
                for i in range(len(node.parents)):
                    ref parent = node.parents[i]
                    inputs.append(
                        _saved_value(
                            node.saved[i], parent[].layout.shape, parent, record
                        )
                    )
                for i in range(len(node.parents)):
                    if node.parents[i][].tracked:
                        _add_gradient(
                            gradients,
                            node.parents[i],
                            kernel._adjoint(i, grad, inputs),
                        )
            else:
                raise Error("custom kernel descriptor is missing")
        case == MAT:
            _propagate_matmul(node, grad, record, gradients)
        case == _LINEAR_T:
            _propagate_linear_t(node, grad, record, gradients)
        case == _TAKE:
            _add_gradient(
                gradients,
                a,
                _take_adjoint(
                    grad,
                    a[].layout.shape,
                    a[].layout.size,
                    node.positions,
                    node.position_plane,
                ),
            )
        case == _TAKE_BACK:
            var update: Tensor
            if node.position_plane:
                # The forward input was the tiled output: one tile per plane.
                update = grad._take_tiled(
                    a[].layout.shape, node.positions, node.position_plane
                )
            else:
                update = grad._take(
                    _Selection(a[].layout.shape.copy(), node.positions.copy())
                )
            _add_gradient(gradients, a, update)
        case == _SCATTER | == _SCATTER_SUM | == _SCATTER_SUM_WITH_BASE:
            _propagate_scatter(node, grad, gradients)
        case == _CAT:
            _propagate_cat(node, grad, gradients)
        case == ADD | == SUB | == MUL:
            for side in range(2):
                ref parent = node.parents[side]
                if not parent[].tracked:
                    continue
                var update = grad.copy()
                if node.op == MUL:
                    update = update * _saved_value(
                        node.saved[1 - side],
                        node.layout.shape,
                        node.parents[1 - side],
                        record,
                    )
                elif side == 1 and node.op == SUB:
                    update = -update
                _add_gradient(
                    gradients,
                    parent,
                    _unbroadcast(update, parent[].layout.shape),
                )
        case == _CUMSUM:
            _add_gradient(gradients, a, grad._cumsum[True](node.axis))
        case == _CUMSUM_BACK:
            _add_gradient(gradients, a, grad.cumsum(node.axis))
        case == _SUM:
            _add_gradient(gradients, a, grad.expand(a[].layout.shape.copy()))
        case == _EXTREME:
            var ties = Tensor(
                node.saved[1].copy(), node.layout.shape.copy(), False
            )
            var mask = Tensor(
                node.saved[0].copy(), a[].layout.shape.copy(), False
            )
            _add_gradient(
                gradients,
                a,
                (grad * ties).expand(a[].layout.shape.copy()) * mask,
            )
        case == _PRODUCT:
            _add_gradient(
                gradients, a, _product_gradient(tape_node, grad, record)
            )
        case == _WINDOW_MAX:
            _propagate_window_max(node, grad, record, gradients)
        case == _CROSS_ENTROPY:
            _propagate_cross_entropy(node, grad, record, gradients)
        case == _MASK:
            _add_gradient(gradients, a, _masked_value(grad, node.saved[0]))
        case == RELU:
            if record:
                var one = node.saved[0].filled(1, 1)
                _add_gradient(
                    gradients,
                    a,
                    _masked_value(grad, one.binary[RELU_BACK](node.saved[0])),
                )
            else:
                # One pass: grad where the output is positive, else zero.
                # Same values as selecting through the 0/1 mask.
                _add_gradient(
                    gradients,
                    a,
                    Tensor(
                        grad._node[].dense().binary[RELU_BACK](node.saved[0]),
                        a[].layout.shape.copy(),
                        False,
                    ),
                )
        case == _MOVE:
            if not node.inverse:
                raise Error("movement gradient requires an inverse layout")
            ref inverse = node.inverse.value()
            var update: Tensor
            if record and grad._node[].tracked:
                var positions = List[Int](capacity=inverse.size)
                for i in range(inverse.size):
                    positions.append(inverse.position(i))
                update = grad._take(
                    _Selection(inverse.shape.copy(), positions^)
                )
            else:
                update = Tensor(
                    grad._node[].dense().dense(inverse),
                    inverse.shape.copy(),
                    False,
                )
            _add_gradient(gradients, a, update)
        case == _EXPAND:
            _add_gradient(gradients, a, _unbroadcast(grad, a[].layout.shape))
        case == _RESHAPE:
            _add_gradient(gradients, a, grad.reshape(a[].layout.shape.copy()))
        case _:
            _add_gradient(
                gradients, a, grad * _unary_derivative(tape_node, record)
            )


def _unary_derivative(
    tape_node: ArcPointer[_Node], record: Bool
) raises -> Tensor:
    ref node = tape_node[]
    var from_input = (
        node.op == SIN or node.op == COS or node.op == LOG or node.op == LOG2
    )
    var original = node.parents[0].copy() if from_input else tape_node.copy()
    var saved = _saved_value(node.saved[0], node.layout.shape, original, record)
    match node.op:
        case == RECIPROCAL:
            return -saved.square()
        case == SQRT:
            return saved.reciprocal()._scaled(0.5)
        case == SIN:
            return saved.cos()
        case == COS:
            return -saved.sin()
        case == LOG:
            return saved.reciprocal()
        case == LOG2:
            return saved.reciprocal()._scaled(1.4426950408889634)
        case == EXP2:
            return saved._scaled(0.6931471805599453)
        case == EXP:
            return saved^
        case == SIGMOID:
            var one = node.data.filled(1, 1)
            return saved * (Tensor(one^, [], False) - saved)
        case == TANH:
            var one = node.data.filled(1, 1)
            return Tensor(one^, [], False) - saved.square()
        case _:
            raise Error("missing gradient rule")
