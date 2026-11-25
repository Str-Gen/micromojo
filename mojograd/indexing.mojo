"""Index plans work in logical row-major order, independent of storage."""

from .layout import Slice, _Layout, _axis, _dense_strides, _expand, _size


@fieldwise_init
struct _Selection:
    var shape: List[Int]
    # -1 denotes a read of the fill value or an ignored write.
    var positions: List[Int]


def _gather_plan(
    layout: _Layout, axis: Int, shape: List[Int], indices: List[Int]
) raises -> _Selection:
    var rank = len(layout.shape)
    var dim = _axis(axis, rank)
    if len(shape) != rank:
        raise Error("gather index must have the same rank as the tensor")
    for d in range(rank):
        if d != dim and shape[d] > layout.shape[d]:
            raise Error("gather index exceeds a non-indexed dimension")
    var strides = _dense_strides(layout.shape, layout.size)
    var positions = List[Int](capacity=len(indices))
    for flat in range(len(indices)):
        var index = indices[flat]
        if index < 0 or index >= layout.shape[dim]:
            positions.append(-1)
            continue
        var position = index * strides[dim]
        var remaining = flat
        for d in reversed(range(rank)):
            if d != dim:
                position += (remaining % shape[d]) * strides[d]
            remaining //= shape[d]
        positions.append(position)
    return _Selection(shape.copy(), positions^)


def _advanced_axes(axes: List[Int], rank: Int) raises -> List[Int]:
    if not axes:
        raise Error("advanced indexing requires at least one axis")
    var result = List[Int](capacity=len(axes))
    for axis in axes:
        var dim = _axis(axis, rank)
        if result and dim <= result[len(result) - 1]:
            raise Error("advanced indexing axes must be distinct and in order")
        result.append(dim)
    return result^


def _advanced_plan(
    layout: _Layout,
    dims: List[Int],
    index_shape: List[Int],
    indices: List[List[Int]],
) raises -> _Selection:
    var rank = len(layout.shape)
    var first = dims[0]
    var consecutive = dims[len(dims) - 1] - first + 1 == len(dims)
    var strides = _dense_strides(layout.shape, layout.size)
    # Adjacent indexed axes are replaced in place. Separated axes move the
    # broadcast index dimensions to the front.
    var insertion = first if consecutive else 0
    var shape = List[Int]()
    var outer_strides = List[Int]()
    var next_indexed = 0
    for d in range(rank):
        if d == insertion:
            for length in index_shape:
                shape.append(length)
                outer_strides.append(0)
        if next_indexed < len(dims) and dims[next_indexed] == d:
            next_indexed += 1
        else:
            shape.append(layout.shape[d])
            outer_strides.append(strides[d])
    var size = _size(shape)
    var positions = List[Int](capacity=size)
    if size == 0:
        return _Selection(shape^, positions^)

    var offsets = List[Int](capacity=len(indices[0]))
    for i in range(len(indices[0])):
        var offset = 0
        for j in range(len(dims)):
            var dim = dims[j]
            var width = layout.shape[dim]
            var index = indices[j][i]
            if index < 0:
                index += width
            if index < 0 or index >= width:
                offset = -1
                break
            offset += index * strides[dim]
        offsets.append(offset)

    var index_count = len(offsets)
    var after = 1
    for d in range(insertion + len(index_shape), len(shape)):
        after *= shape[d]
    for i in range(size):
        var position = offsets[(i // after) % index_count]
        if position >= 0:
            var remaining = i
            for d in reversed(range(len(shape))):
                position += (remaining % shape[d]) * outer_strides[d]
                remaining //= shape[d]
        positions.append(position)
    return _Selection(shape^, positions^)


def _mask_plan(
    shape: List[Int],
    mask_layout: _Layout,
    flags: List[Scalar[.bool]],
    size: Optional[Int],
) raises -> _Selection:
    if len(mask_layout.shape) > len(shape):
        raise Error("mask cannot broadcast to the tensor shape")
    var expanded = _expand(mask_layout, shape.copy())
    var limit = size.or_else(expanded.size)
    if limit < 0:
        raise Error("masked selection size must be nonnegative")
    var positions = List[Int](capacity=min(limit, expanded.size))
    for i in range(expanded.size):
        if len(positions) == limit:
            break
        var position = expanded.position(i)
        if position >= 0 and flags[position]:
            positions.append(i)
    if size:
        while len(positions) < limit:
            positions.append(-1)
    return _Selection([len(positions)], positions^)


def _last_writes(mut positions: List[Int], target_size: Int):
    var owners = List[Int](length=target_size, fill=-1)
    for i in reversed(range(len(positions))):
        var position = positions[i]
        if position >= 0:
            if owners[position] < 0:
                owners[position] = i
            else:
                positions[i] = -1


def _check_scatter_source(shape: List[Int], index_shape: List[Int]) raises:
    if len(shape) != len(index_shape):
        raise Error("scatter source must have the same rank as the index")
    for axis in range(len(shape)):
        if shape[axis] < index_shape[axis]:
            raise Error("scatter index exceeds a source dimension")


def _prefix_slices(shape: List[Int]) -> List[Slice]:
    var slices = List[Slice](capacity=len(shape))
    for length in shape:
        slices.append(Slice(0, length))
    return slices^


def _cat_shape(
    left: List[Int], right: List[Int], axis: Int
) raises -> List[Int]:
    if len(left) != len(right):
        raise Error("concatenation requires equal ranks")
    for d in range(len(left)):
        if d != axis and left[d] != right[d]:
            raise Error("concatenation requires matching non-axis dimensions")
    if left[axis] > Int.MAX - right[axis]:
        raise Error("concatenation axis exceeds Int")
    var shape = left.copy()
    shape[axis] += right[axis]
    return shape^


def _split_sizes(length: Int, size: Int) raises -> List[Int]:
    if size < 0 or (size == 0 and length > 0):
        raise Error("split size must be positive for a nonempty axis")
    if length == 0:
        return [0]
    var sizes = List[Int]()
    var remaining = length
    while remaining > 0:
        var count = min(remaining, size)
        sizes.append(count)
        remaining -= count
    return sizes^


def _split_slices(
    shape: List[Int], sizes: List[Int], axis: Int
) raises -> List[List[Slice]]:
    var slices = List[List[Slice]](capacity=len(sizes))
    var start = 0
    for count in sizes:
        if count < 0 or count > shape[axis] - start:
            raise Error(
                "split sizes must be nonnegative and sum to axis length"
            )
        var stop = start + count
        var part = List[Slice](length=axis + 1, fill=Slice())
        part[axis] = Slice(start, stop)
        slices.append(part^)
        start = stop
    if start != shape[axis]:
        raise Error("split sizes must sum to axis length")
    return slices^
