from std.collections import Set
from std.memory import ArcPointer


from .storage import (
    GPU,
    _Array,
    ADD,
    SUB,
    MUL,
    MAT,
    MAT_AT,
    MAT_BT,
    RELU,
    RELU_BACK,
)


comptime _LEAF = 0
comptime _SUM = 6
comptime _MEAN = 7
comptime _RESHAPE = 8


def _size(shape: List[Int]) raises -> Int:
    var size = 1
    for dim in shape:
        if dim <= 0 or size > Int.MAX // dim:
            raise Error("shape must have positive dimensions and fit in Int")
        size *= dim
    return size


def _broadcast_shape(a: List[Int], b: List[Int]) raises -> List[Int]:
    var rank = max(len(a), len(b))
    var shape = List[Int](length=rank, fill=1)
    for axis in range(rank):
        var i = axis + len(a) - rank
        var j = axis + len(b) - rank
        var x = a[i] if i >= 0 else 1
        var y = b[j] if j >= 0 else 1
        if x != y and x != 1 and y != 1:
            raise Error("incompatible broadcast shapes")
        shape[axis] = max(x, y)
    return shape^


struct _Node:
    var data: _Array
    var shape: List[Int]
    var grad: _Array
    var tracked: Bool
    var op: Int
    var parents: List[ArcPointer[Self]]

    def __init__(
        out self, var data: _Array, var shape: List[Int], tracked: Bool
    ):
        self.grad = _Array([])
        self.data = data^
        self.shape = shape^
        self.tracked = tracked
        self.op = _LEAF
        self.parents = []

    def accumulate(mut self, update: _Array) raises:
        self.grad = self.grad.binary[ADD](update)


struct Tensor(Copyable):
    """An eager, row-major FP32 tensor. Copies refer to the same graph node."""

    var _node: ArcPointer[_Node]

    def __init__(
        out self,
        var data: List[Float32],
        var shape: List[Int],
        *,
        requires_grad: Bool = False,
    ) raises:
        if len(data) != _size(shape):
            raise Error("data length does not match shape")
        self._node = ArcPointer(_Node(_Array(data^), shape^, requires_grad))

    def __init__(out self, value: Float32, *, requires_grad: Bool = False):
        self._node = ArcPointer(_Node(_Array([value]), [], requires_grad))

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
        self._node = ArcPointer(_Node(storage^, shape^, tracked))

    def values(self) raises -> List[Float32]:
        return self._node[].data.read()

    def shape(self) -> List[Int]:
        return self._node[].shape.copy()

    def grad(self) raises -> List[Float32]:
        if self._node[].grad.size == 0:
            raise Error(
                "gradient is unavailable before backward or after zero_grad"
            )
        return self._node[].grad.read()

    def item(self) raises -> Float32:
        if self._node[].data.size != 1:
            raise Error("item requires exactly one element")
        return self.values()[0]

    def _result(
        self,
        var data: _Array,
        var shape: List[Int],
        op: Int,
        var parents: List[ArcPointer[_Node]],
    ) raises -> Self:
        var tracked = False
        for p in parents:
            tracked = tracked or p[].tracked
        var result = Self(data^, shape^, tracked)
        if tracked:
            result._node[].op = op
            result._node[].parents = parents^
        return result^

    def _binary[op: Int](self, other: Self) raises -> Self:
        ref a = self._node[]
        ref b = other._node[]
        var shape = _broadcast_shape(a.shape, b.shape)
        var size = _size(shape)
        a.data.check_device(b.data)
        var left = a.data.remap[False](a.shape, shape, size)
        var right = b.data.remap[False](b.shape, shape, size)
        var data = left.binary[op](right)
        return self._result(
            data^, shape^, op, [self._node.copy(), other._node.copy()]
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
        if len(a.shape) != 2 or len(b.shape) != 2 or a.shape[1] != b.shape[0]:
            raise Error("matmul requires (m, k) and (k, n) matrices")
        var m = a.shape[0]
        var k = a.shape[1]
        var n = b.shape[1]
        var shape: List[Int] = [m, n]
        var data = a.data.matmul[MAT](b.data, m, k, n)
        return self._result(
            data^, shape^, MAT, [self._node.copy(), other._node.copy()]
        )

    def __matmul__(self, other: Self) raises -> Self:
        return self.matmul(other)

    def reshape(self, var shape: List[Int]) raises -> Self:
        if _size(shape) != self._node[].data.size:
            raise Error("data length does not match shape")
        return self._result(
            self._node[].data.copy(), shape^, _RESHAPE, [self._node.copy()]
        )

    def relu(self) raises -> Self:
        ref x = self._node[].data
        var data = x.binary[RELU](x)
        return self._result(data^, self.shape(), RELU, [self._node.copy()])

    def _reduce[op: Int](self) raises -> Self:
        var total = self._node[].data.total()
        comptime if op == _MEAN:
            total = total.scale(1 / Float32(self._node[].data.size))
        return self._result(total^, [], op, [self._node.copy()])

    def sum(self) raises -> Self:
        return self._reduce[_SUM]()

    def mean(self) raises -> Self:
        return self._reduce[_MEAN]()

    def backward(self) raises:
        """Differentiate a scalar output and accumulate gradients on tracked leaves.
        """
        if self._node[].shape or not self._node[].tracked:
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
            if node.op != _LEAF or node.grad.size == 0:
                node.grad = node.data.filled(node.data.size, 0)
            stack.append((entry[0].copy(), True))
            for parent in node.parents:
                if parent[].tracked:
                    stack.append((parent.copy(), False))

        self._node[].accumulate(self._node[].data.filled(1, 1))
        for i in reversed(range(len(order))):
            _propagate(order[i][])

    def zero_grad(self):
        self._node[].grad = _Array([])

    def sgd(self, learning_rate: Float32) raises -> Self:
        """Return an updated parameter as a fresh leaf, preserving saved forward values.
        """
        ref node = self._node[]
        if node.op != _LEAF or node.grad.size == 0:
            raise Error("sgd requires a leaf with a gradient")
        return Self(
            node.data.binary[SUB](node.grad.scale(learning_rate)),
            self.shape(),
            True,
        )


def _propagate(node: _Node) raises:
    if node.op == _LEAF:
        return
    ref a = node.parents[0][]
    if node.op == MAT:
        ref b = node.parents[1][]
        var m = a.shape[0]
        var k = a.shape[1]
        var n = b.shape[1]
        if a.tracked:
            a.accumulate(node.grad.matmul[MAT_BT](b.data, m, n, k))
        if b.tracked:
            b.accumulate(a.data.matmul[MAT_AT](node.grad, k, m, n))
    elif len(node.parents) == 2:
        for side in range(2):
            ref parent = node.parents[side][]
            if not parent.tracked:
                continue
            var update = node.grad.copy()
            if node.op == MUL:
                ref other = node.parents[1 - side][]
                var factor = other.data.remap[False](
                    other.shape, node.shape, node.data.size
                )
                update = update.binary[MUL](factor)
            elif side == 1 and node.op == SUB:
                update = update.scale(-1)
            parent.accumulate(
                update.remap[True](parent.shape, node.shape, parent.data.size)
            )
    elif node.op == _SUM or node.op == _MEAN:
        var seed = node.grad.copy()
        if node.op == _MEAN:
            seed = seed.scale(1 / Float32(a.data.size))
        a.accumulate(seed.remap[False](node.shape, a.shape, a.data.size))
    elif node.op == RELU:
        a.accumulate(node.grad.binary[RELU_BACK](a.data))
    else:
        a.accumulate(node.grad)
