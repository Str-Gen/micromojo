from std.collections import Set
from std.memory import ArcPointer


from .storage import (
    GPU,
    _Array,
    _Layout,
    _size,
    _broadcast_shape,
    ADD,
    SUB,
    MUL,
    MAT,
    MAT_AT,
    MAT_BT,
    RELU,
    RELU_BACK,
)
from .typed_tensor import TypedTensor


comptime _LEAF = 0
comptime _SUM = 6
comptime _MEAN = 7
comptime _RESHAPE = 8


struct _Node:
    var data: _Array
    var layout: _Layout
    var grad: Optional[_Array]
    var tracked: Bool
    var op: Int
    var parents: List[ArcPointer[Self]]

    def __init__(
        out self, var data: _Array, var layout: _Layout, tracked: Bool
    ):
        self.grad = None
        self.data = data^
        self.layout = layout^
        self.tracked = tracked
        self.op = _LEAF
        self.parents = []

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
        return TypedTensor[.float32](
            node.dense().buffer.copy(), _Layout(self.shape(), node.layout.size)
        )

    @staticmethod
    def from_typed(
        source: TypedTensor[.float32], *, requires_grad: Bool = False
    ) -> Self:
        """Create an FP32 graph leaf sharing the typed tensor's allocation."""
        return Self(
            _Array(source._buffer.copy()), source.shape(), requires_grad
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
        if offset < 0 or offset > capacity - node.layout.offset:
            raise Error("view offset is outside storage")
        var layout = _Layout(
            shape^, strides^, node.layout.offset + offset, capacity
        )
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
        return self._result(
            data^,
            _Layout(shape^, size),
            op,
            [self._node.copy(), other._node.copy()],
        )

    def __add__(self, other: Self) raises -> Self:
        return self._binary[ADD](other)

    def __sub__(self, other: Self) raises -> Self:
        return self._binary[SUB](other)

    def __mul__(self, other: Self) raises -> Self:
        return self._binary[MUL](other)

    def matmul(self, other: Self) raises -> Self:
        ref a = self._node[]
        ref b = other._node[]
        if (
            len(a.layout.shape) != 2
            or len(b.layout.shape) != 2
            or a.layout.shape[1] != b.layout.shape[0]
        ):
            raise Error("matmul requires (m, k) and (k, n) matrices")
        var m = a.layout.shape[0]
        var k = a.layout.shape[1]
        var n = b.layout.shape[1]
        var shape: List[Int] = [m, n]
        var data = a.dense().matmul[MAT](b.dense(), m, k, n)
        var layout = _Layout(shape^, data.size())
        return self._result(
            data^, layout^, MAT, [self._node.copy(), other._node.copy()]
        )

    def __matmul__(self, other: Self) raises -> Self:
        return self.matmul(other)

    def reshape(self, var shape: List[Int]) raises -> Self:
        ref node = self._node[]
        var size = _size(shape)
        if size != node.layout.size:
            raise Error("data length does not match shape")
        var data: _Array
        var offset = 0
        if node.layout.contiguous:
            data = node.data.copy()
            offset = node.layout.offset
        else:
            data = node.dense()
        return self._result(
            data^, _Layout(shape^, size, offset), _RESHAPE, [self._node.copy()]
        )

    def relu(self) raises -> Self:
        var x = self._node[].dense()
        var data = x.binary[RELU](x)
        var layout = _Layout(self.shape(), x.size())
        return self._result(data^, layout^, RELU, [self._node.copy()])

    def _reduce[op: Int](self) raises -> Self:
        ref node = self._node[]
        var total = node.dense().total()
        comptime if op == _MEAN:
            total = total.scale(1 / Float32(node.layout.size))
        return self._result(total^, _Layout([], 1), op, [self._node.copy()])

    def sum(self) raises -> Self:
        return self._reduce[_SUM]()

    def mean(self) raises -> Self:
        return self._reduce[_MEAN]()

    def backward(self) raises:
        """Differentiate a scalar output and accumulate gradients on tracked leaves.
        """
        if self._node[].layout.shape or not self._node[].tracked:
            raise Error("backward requires a tracked scalar output")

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

        self._node[].accumulate(self._node[].data.filled(1, 1))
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
            node.data.binary[SUB](node.gradient().scale(learning_rate)),
            self.shape(),
            True,
        )


def _propagate(node: _Node) raises:
    if node.op == _LEAF:
        return
    ref a = node.parents[0][]
    var grad = node.gradient()
    if node.op == MAT:
        ref b = node.parents[1][]
        var m = a.layout.shape[0]
        var k = a.layout.shape[1]
        var n = b.layout.shape[1]
        if a.tracked:
            a.accumulate(grad.matmul[MAT_BT](b.dense(), m, n, k))
        if b.tracked:
            b.accumulate(a.dense().matmul[MAT_AT](grad, k, m, n))
    elif len(node.parents) == 2:
        for side in range(2):
            ref parent = node.parents[side][]
            if not parent.tracked:
                continue
            var update = grad.copy()
            if node.op == MUL:
                ref other = node.parents[1 - side][]
                var factor = other.dense().remap[False](
                    other.layout.shape, node.layout.shape, node.layout.size
                )
                update = update.binary[MUL](factor)
            elif side == 1 and node.op == SUB:
                update = update.scale(-1)
            parent.accumulate(
                update.remap[True](
                    parent.layout.shape, node.layout.shape, parent.layout.size
                )
            )
    elif node.op == _SUM or node.op == _MEAN:
        var seed = grad.copy()
        if node.op == _MEAN:
            seed = seed.scale(1 / Float32(a.layout.size))
        a.accumulate(
            seed.remap[False](node.layout.shape, a.layout.shape, a.layout.size)
        )
    elif node.op == RELU:
        a.accumulate(grad.binary[RELU_BACK](a.dense()))
    else:
        a.accumulate(grad)
