"""Shape planning and scalar folds for logical row-major reductions."""

from std.math import inf

from .layout import _axis, _size


comptime _ADD_REDUCE = 0
comptime _MUL_REDUCE = 1
comptime _MAX_REDUCE = 2
comptime _MIN_REDUCE = 3


def _reduce_axis(axis: Int, rank: Int) raises -> Int:
    return _axis(axis, max(1, rank))


def _all_axes(rank: Int) -> List[Int]:
    var axes = List[Int](capacity=rank)
    for axis in range(rank):
        axes.append(axis)
    return axes^


def _swap_last_axes(rank: Int) -> List[Int]:
    """The permutation that transposes the last two of `rank` axes."""
    var axes = _all_axes(rank)
    axes[rank - 2] = rank - 1
    axes[rank - 1] = rank - 2
    return axes^


struct _Reduction:
    var kept: List[Int]
    var shape: List[Int]
    var size: Int
    var count: Int

    def __init__(
        out self, shape: List[Int], axes: List[Int], keepdim: Bool
    ) raises:
        var reduced = List[Bool](length=len(shape), fill=False)
        for axis in axes:
            var normalized = _reduce_axis(axis, len(shape))
            if len(shape) > 0:
                if reduced[normalized] and shape[normalized] != 1:
                    raise Error("duplicate reduction axis")
                reduced[normalized] = True

        self.kept = shape.copy()
        self.shape = []
        var dimensions = List[Int]()
        for i in range(len(shape)):
            if reduced[i]:
                self.kept[i] = 1
                dimensions.append(shape[i])
            if not reduced[i] or keepdim:
                self.shape.append(self.kept[i])
        self.size = _size(self.shape)
        self.count = 0 if self.size == 0 else _size(dimensions)


def _fold_identity[dtype: DType, op: Int]() -> Scalar[dtype]:
    comptime if op == _ADD_REDUCE:
        return 0
    elif op == _MUL_REDUCE:
        return 1
    elif dtype.is_floating_point():
        return -inf[dtype]() if op == _MAX_REDUCE else inf[dtype]()
    elif dtype == DType.bool:
        return 1 if op == _MIN_REDUCE else 0
    else:
        return Scalar[dtype].MIN if op == _MAX_REDUCE else Scalar[dtype].MAX


def _fold[
    dtype: DType, //, op: Int
](left: Scalar[dtype], right: Scalar[dtype]) -> Scalar[dtype]:
    comptime if op == _ADD_REDUCE:
        comptime if dtype == DType.bool:
            return left | right
        else:
            return left + right
    elif op == _MUL_REDUCE:
        comptime if dtype == DType.bool:
            return left & right
        else:
            return left * right
    elif op == _MAX_REDUCE:
        return left.lt(right).select(right, left)
    else:
        comptime assert op == _MIN_REDUCE
        return right.lt(left).select(right, left)


def _reduction_offset(
    group: Int, index: Int, dims: ImmPointer[Int64, _], rank: Int
) -> Int:
    # Kept and reduced coordinates are independently row-major. A kept
    # singleton always contributes coordinate zero, just like a reduced one.
    var kept = group
    var reduced = index
    var offset = 0
    var stride = 1
    for axis in reversed(range(rank)):
        var small = Int(dims[unsafe_offset=axis])
        var large = Int(dims[unsafe_offset=axis + rank])
        if small == 1:
            offset += reduced % large * stride
            reduced //= large
        else:
            offset += kept % small * stride
            kept //= small
        stride *= large
    return offset


def _reduce_group[
    dtype: DType, //, op: Int
](
    group: Int,
    data: ImmPointer[Scalar[dtype], _],
    dims: ImmPointer[Int64, _],
    rank: Int,
    count: Int,
) -> Scalar[dtype]:
    var accumulator = _fold_identity[dtype, op]()
    var start = 0
    comptime if op != _ADD_REDUCE:
        if count > 0:
            accumulator = data[
                unsafe_offset=_reduction_offset(group, 0, dims, rank)
            ]
            start = 1
    for i in range(start, count):
        var offset = _reduction_offset(group, i, dims, rank)
        accumulator = _fold[op=op](accumulator, data[unsafe_offset=offset])
    return accumulator


def _reduction_dims(kept: List[Int], shape: List[Int]) -> List[Int64]:
    var rank = len(shape)
    var dims = List[Int64](length=2 * rank, fill=1)
    for i in range(len(kept)):
        dims[rank - len(kept) + i] = Int64(kept[i])
    for i in range(rank):
        dims[rank + i] = Int64(shape[i])
    return dims^


struct _AxisLines:
    var axis: Int
    var length: Int
    var stride: Int
    var count: Int

    def __init__(out self, shape: List[Int], axis: Int, size: Int) raises:
        self.axis = _reduce_axis(axis, len(shape))
        self.length = 1 if not shape else shape[self.axis]
        self.count = 0 if size == 0 else size // self.length
        self.stride = 1
        if size > 0:
            for i in range(self.axis + 1, len(shape)):
                self.stride *= shape[i]

    def start(self, line: Int) -> Int:
        return _line_start(line, self.length, self.stride)


def _line_start(line: Int, length: Int, stride: Int) -> Int:
    return line // stride * length * stride + line % stride


def _sum_acc_dtype[dtype: DType]() -> DType:
    if dtype == DType.bool or dtype == DType.int8 or dtype == DType.int16:
        return DType.int32
    if dtype == DType.uint8 or dtype == DType.uint16:
        return DType.uint32
    if dtype == DType.float16 or dtype == DType.bfloat16:
        return DType.float32
    return dtype


def _sum_dtype[dtype: DType]() -> DType:
    return dtype if dtype.is_floating_point() else _sum_acc_dtype[dtype]()


def _ordered_before[
    dtype: DType, //, op: Int
](left: Scalar[dtype], right: Scalar[dtype]) -> Bool:
    comptime if op == _MAX_REDUCE:
        return left > right
    else:
        comptime assert op == _MIN_REDUCE
        return left < right


def _sort_line[
    dtype: DType, //
](
    data: List[Scalar[dtype]],
    start: Int,
    stride: Int,
    length: Int,
    descending: Bool,
) -> List[Int]:
    var indices = List[Int](capacity=length)
    for i in range(length):
        indices.append(i)
    var merged = indices.copy()
    var width = 1
    while width < length:
        var first = 0
        while first < length:
            var middle = first + min(width, length - first)
            var end = middle + min(width, length - middle)
            var left = first
            var right = middle
            for i in range(first, end):
                var use_right = left == middle
                if left < middle and right < end:
                    var a = data[start + indices[left] * stride]
                    var b = data[start + indices[right] * stride]
                    # Keep equal keys in input order in both directions.
                    use_right = b > a if descending else b < a
                if use_right:
                    merged[i] = indices[right]
                    right += 1
                else:
                    merged[i] = indices[left]
                    left += 1
            first = end
        var previous = indices^
        indices = merged^
        merged = previous^
        width += min(width, length - width)
    return indices^
