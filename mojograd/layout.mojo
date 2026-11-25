"""Logical tensor layouts and composable index transformations."""


def _size(shape: List[Int]) raises -> Int:
    var empty = False
    for dim in shape:
        if dim < 0:
            raise Error("shape dimensions must be nonnegative")
        empty = empty or dim == 0
    if empty:
        return 0
    var size = 1
    for dim in shape:
        if size > Int.MAX // dim:
            raise Error("shape size exceeds Int")
        size *= dim
    return size


def _dense_strides(shape: List[Int], size: Int) -> List[Int]:
    var strides = List[Int](length=len(shape), fill=0)
    if size > 0:
        var stride = 1
        for axis in reversed(range(len(shape))):
            strides[axis] = stride
            stride *= shape[axis]
    return strides^


def _axis(axis: Int, rank: Int) raises -> Int:
    var normalized = axis + rank if axis < 0 else axis
    if normalized < 0 or normalized >= rank:
        raise Error("axis is outside tensor rank")
    return normalized


struct Slice(Copyable):
    """A half-open slice with Python bounds, including omitted endpoints."""

    var start: Optional[Int]
    var stop: Optional[Int]
    var step: Int

    def __init__(
        out self,
        start: Optional[Int] = None,
        stop: Optional[Int] = None,
        step: Int = 1,
    ):
        self.start = start
        self.stop = stop
        self.step = step

    def _bound(self, bound: Optional[Int], size: Int, default: Int) -> Int:
        if case .Some(index) = bound:
            var normalized = index + size if index < 0 else index
            if self.step > 0:
                return max(0, min(size, normalized))
            return max(-1, min(size - 1, normalized))
        return default

    def _normalize(self, size: Int) raises -> Tuple[Int, Int, Int]:
        if self.step == 0:
            raise Error("slice step must be nonzero")
        var start = self._bound(
            self.start, size, 0 if self.step > 0 else size - 1
        )
        var stop = self._bound(self.stop, size, size if self.step > 0 else -1)
        var distance = stop - start if self.step > 0 else start - stop
        if distance <= 0:
            return (0, 1, 0)
        # Int.MIN can select at most one element. Canonicalize singleton steps
        # before multiplying by any physical or logical stride.
        var count = (
            1 if self.step == Int.MIN else (distance - 1) // abs(self.step) + 1
        )
        return (start, self.step if count > 1 else 1, count)


@fieldwise_init
struct _IndexAxis(Copyable):
    var stride: Int
    var origin: Int
    var step: Int
    var count: Int


struct _IndexMap(Copyable):
    """Map an output coordinate to a logical input index, or to padding.

    A coordinate contributes ((coordinate - origin) / step) * stride.
    Coordinates outside the arithmetic progression select the fill value.
    """

    var shape: List[Int]
    var axes: List[_IndexAxis]
    var offset: Int

    def __init__(
        out self, var shape: List[Int], strides: List[Int], offset: Int = 0
    ):
        self.axes = List[_IndexAxis](capacity=len(shape))
        for axis in range(len(shape)):
            self.axes.append(_IndexAxis(strides[axis], 0, 1, shape[axis]))
        self.shape = shape^
        self.offset = offset

    def is_interval(self, size: Int) -> Bool:
        var dense = _dense_strides(self.shape, size)
        for i in range(len(dense)):
            ref axis = self.axes[i]
            if (
                axis.origin != 0
                or axis.step != 1
                or axis.count != self.shape[i]
            ):
                return False
            if self.shape[i] > 1 and axis.stride != dense[i]:
                return False
        return True


comptime _AXIS_FIELDS = 5
comptime _MAP_FOOTER_FIELDS = 2


struct _Layout(Copyable):
    var shape: List[Int]
    var size: Int
    var offset: Int
    # Each stage ends with its rank and offset. Traverse stages in reverse
    # order so a reshape only needs to change the shape of the layout.
    var maps: List[Int64]

    def __init__(out self, var shape: List[Int], size: Int, offset: Int = 0):
        self.shape = shape^
        self.size = size
        self.offset = offset
        self.maps = []

    def axis_size(self, axis: Int) raises -> Int:
        return self.shape[_axis(axis, len(self.shape))]

    def nbytes(self, element_size: Int) raises -> Int:
        if self.size > Int.MAX // element_size:
            raise Error("logical byte size exceeds Int")
        return self.size * element_size

    @staticmethod
    def strided(
        var shape: List[Int], strides: List[Int], offset: Int, capacity: Int
    ) raises -> Self:
        if len(shape) != len(strides):
            raise Error("view requires one stride per axis")
        var size = _size(shape)
        if offset < 0 or offset > capacity or (size > 0 and offset == capacity):
            raise Error("view offset is outside storage")
        var available = capacity - offset - 1
        for axis in range(len(shape)):
            var stride = strides[axis]
            if stride < 0:
                raise Error("view strides must be nonnegative")
            if size > 0 and shape[axis] > 1:
                var extent = shape[axis] - 1
                if stride > available // extent:
                    raise Error("view exceeds storage")
                available -= extent * stride
        var result = Self(shape.copy(), size, offset)
        if size > 0:
            result._append_map(_IndexMap(shape^, strides))
        return result^

    def mapped(self, mapping: _IndexMap) raises -> Self:
        var size = _size(mapping.shape)
        var result = Self(mapping.shape.copy(), size, self.offset)
        if size > 0:
            result.maps = self.maps.copy()
            result._append_map(mapping)
        return result^

    def _append_map(mut self, mapping: _IndexMap):
        if (not self.maps or mapping.offset == 0) and mapping.is_interval(
            self.size
        ):
            self.offset += mapping.offset
            return
        for i in range(len(mapping.shape)):
            ref axis = mapping.axes[i]
            self.maps.append(Int64(mapping.shape[i]))
            self.maps.append(Int64(axis.stride))
            self.maps.append(Int64(axis.origin))
            self.maps.append(Int64(axis.step))
            self.maps.append(Int64(axis.count))
        self.maps.append(Int64(len(mapping.shape)))
        self.maps.append(Int64(mapping.offset))

    def permuted(self, order: List[Int], mapping: _IndexMap) raises -> Self:
        # A permutation can reorder the axes of the previous map directly.
        # After a reshape, the last map may have a different coordinate space.
        var rank = len(order)
        var end = len(self.maps)
        if end == 0 or Int(self.maps[end - _MAP_FOOTER_FIELDS]) != rank:
            return self.mapped(mapping)
        var start = end - _MAP_FOOTER_FIELDS - rank * _AXIS_FIELDS
        for i in range(rank):
            if Int(self.maps[start + i * _AXIS_FIELDS]) != self.shape[i]:
                return self.mapped(mapping)
        var fused = mapping.copy()
        fused.offset = Int(self.maps[end - 1])
        for i in range(rank):
            var slot = start + order[i] * _AXIS_FIELDS
            fused.axes[i] = _IndexAxis(
                Int(self.maps[slot + 1]),
                Int(self.maps[slot + 2]),
                Int(self.maps[slot + 3]),
                Int(self.maps[slot + 4]),
            )
        var result = Self(mapping.shape.copy(), self.size, self.offset)
        for i in range(start):
            result.maps.append(self.maps[i])
        result._append_map(fused)
        return result^

    def reshaped(self, var shape: List[Int]) raises -> Self:
        var inferred = -1
        for axis in range(len(shape)):
            if shape[axis] == -1:
                if inferred >= 0:
                    raise Error("only one reshape dimension can be inferred")
                inferred = axis
        if inferred >= 0:
            shape[inferred] = 1
            var known = _size(shape)
            if known == 0 or self.size % known != 0:
                raise Error("data length does not match shape")
            shape[inferred] = self.size // known
        if _size(shape) != self.size:
            raise Error("data length does not match shape")
        var result = self.copy()
        result.shape = shape^
        return result^

    def position(self, index: Int) -> Int:
        return _layout_position(
            index, self.maps.unsafe_ptr(), len(self.maps), self.offset
        )

    def contiguous(self) -> Bool:
        return not self.maps


def _layout_position(
    index: Int, maps: ImmPointer[Int64, _], length: Int, offset: Int
) -> Int:
    var position = index
    var end = length
    while end > 0:
        var rank = Int(maps[unsafe_offset=end - _MAP_FOOTER_FIELDS])
        var input = Int(maps[unsafe_offset=end - 1])
        end -= _MAP_FOOTER_FIELDS
        for _ in range(rank):
            end -= _AXIS_FIELDS
            var dim = Int(maps[unsafe_offset=end])
            var delta = position % dim - Int(maps[unsafe_offset=end + 2])
            var step = Int(maps[unsafe_offset=end + 3])
            var coord = delta // step
            if (
                delta % step != 0
                or coord < 0
                or coord >= Int(maps[unsafe_offset=end + 4])
            ):
                return -1
            input += coord * Int(maps[unsafe_offset=end + 1])
            position //= dim
        position = input
    return offset + position


@fieldwise_init
struct _Movement:
    var forward: _Layout
    var backward: _Layout


def _slice(layout: _Layout, slices: List[Slice]) raises -> _Movement:
    var rank = len(layout.shape)
    if len(slices) > rank:
        raise Error("too many slices for tensor rank")
    var starts = List[Int](length=rank, fill=0)
    var steps = List[Int](length=rank, fill=1)
    var shape = layout.shape.copy()
    for i in range(len(slices)):
        var (start, step, count) = slices[i]._normalize(shape[i])
        starts[i] = start
        steps[i] = step
        shape[i] = count
    return _region(layout, shape, starts, steps)


def _select(layout: _Layout, axis: Int, index: Int) raises -> _Movement:
    var shape = layout.shape.copy()
    var dim = _axis(axis, len(shape))
    var position = index + shape[dim] if index < 0 else index
    if position < 0 or position >= shape[dim]:
        raise Error("index is outside tensor shape")
    var slices = List[Slice](length=dim + 1, fill=Slice())
    slices[dim] = Slice(position, position + 1)
    _ = shape.pop(dim)
    var movement = _slice(layout, slices)
    movement.forward = movement.forward.reshaped(shape^)
    return movement^


def _unsqueeze(layout: _Layout, axis: Int) raises -> _Layout:
    var shape = layout.shape.copy()
    shape.insert(_axis(axis, len(shape) + 1), 1)
    return layout.reshaped(shape^)


def _shrink(layout: _Layout, bounds: List[Tuple[Int, Int]]) raises -> _Movement:
    if len(bounds) != len(layout.shape):
        raise Error("shrink requires one pair per axis")
    var shape = layout.shape.copy()
    var starts = List[Int](capacity=len(bounds))
    for i in range(len(bounds)):
        var (start, stop) = bounds[i]
        if start < 0 or stop < start or stop > shape[i]:
            raise Error("shrink bounds are outside tensor shape")
        starts.append(start)
        shape[i] = stop - start
    return _region(layout, shape, starts, List[Int](length=len(bounds), fill=1))


def _region(
    layout: _Layout, shape: List[Int], starts: List[Int], steps: List[Int]
) raises -> _Movement:
    var size = _size(shape)
    var strides = _dense_strides(layout.shape, layout.size)
    var forward = _IndexMap(shape.copy(), strides)
    var backward = _IndexMap(layout.shape.copy(), _dense_strides(shape, size))
    for i in range(len(shape)):
        if size > 0:
            forward.offset += starts[i] * strides[i]
            forward.axes[i].stride *= steps[i]
        ref inverse = backward.axes[i]
        inverse.origin = starts[i]
        inverse.step = steps[i]
        inverse.count = shape[i]
    return _Movement(
        layout.mapped(forward), _Layout(shape.copy(), size).mapped(backward)
    )


def _permute(layout: _Layout, order: List[Int]) raises -> _Movement:
    var rank = len(layout.shape)
    if len(order) != rank:
        raise Error("expected a permutation of every axis")
    var strides = _dense_strides(layout.shape, layout.size)
    var shape = List[Int](capacity=rank)
    var permuted = List[Int](capacity=rank)
    var inverse = List[Int](length=rank, fill=-1)
    var normalized = List[Int](capacity=rank)
    for i in range(rank):
        var axis = _axis(order[i], rank)
        if inverse[axis] >= 0:
            raise Error("permutation repeats an axis")
        shape.append(layout.shape[axis])
        permuted.append(strides[axis])
        inverse[axis] = i
        normalized.append(axis)
    var output_strides = _dense_strides(shape, layout.size)
    for i in range(rank):
        inverse[i] = output_strides[inverse[i]]
    return _Movement(
        layout.permuted(normalized, _IndexMap(shape.copy(), permuted)),
        _Layout(shape^, layout.size).mapped(
            _IndexMap(layout.shape.copy(), inverse)
        ),
    )


def _expand(layout: _Layout, var shape: List[Int]) raises -> _Layout:
    var shift = len(shape) - len(layout.shape)
    if shift < 0:
        # Tinygrad right-aligns shorter requests by supplying leading ones.
        var aligned = List[Int](length=len(layout.shape), fill=1)
        for i in range(len(shape)):
            aligned[i - shift] = shape[i]
        shape = aligned^
        shift = 0
    var strides = _dense_strides(layout.shape, layout.size)
    var expanded = List[Int](length=len(shape), fill=0)
    for i in range(len(shape)):
        var source = i - shift
        var dim = 1 if source < 0 else layout.shape[source]
        if shape[i] == -1:
            shape[i] = dim
        if dim != 1 and dim != shape[i]:
            raise Error("incompatible expand shape")
        if source >= 0 and dim != 1:
            expanded[i] = strides[source]
    return layout.mapped(_IndexMap(shape^, expanded))


def _pad(
    layout: _Layout, pads: List[Tuple[Int, Int]], materialize_input: Bool
) raises -> Tuple[_Movement, _Movement]:
    if len(pads) != len(layout.shape):
        raise Error("pad requires one pair per axis")
    var bounds = List[Tuple[Int, Int]](capacity=len(pads))
    for i in range(len(pads)):
        var (before, after) = pads[i]
        if before == Int.MIN:
            raise Error("padding exceeds shape")
        bounds.append((max(-before, 0), layout.shape[i] + min(after, 0)))
    var crop = _shrink(layout, bounds)
    ref cropped = crop.forward
    var shape = cropped.shape.copy()
    for i in range(len(pads)):
        var (before, after) = pads[i]
        if Int.MAX - shape[i] < max(before, 0):
            raise Error("padded dimension exceeds Int")
        shape[i] += max(before, 0)
        if Int.MAX - shape[i] < max(after, 0):
            raise Error("padded dimension exceeds Int")
        shape[i] += max(after, 0)
    var size = _size(shape)
    var forward = _IndexMap(
        shape.copy(), _dense_strides(cropped.shape, cropped.size)
    )
    var backward = _IndexMap(cropped.shape.copy(), _dense_strides(shape, size))
    for i in range(len(pads)):
        var before = max(pads[i][0], 0)
        forward.axes[i].origin = before
        forward.axes[i].count = cropped.shape[i]
        if cropped.size > 0:
            backward.offset += before * backward.axes[i].stride
    var base = _Layout(
        cropped.shape.copy(), cropped.size
    ) if materialize_input else cropped.copy()
    var pad = _Movement(
        base.mapped(forward), _Layout(shape^, size).mapped(backward)
    )
    return (crop^, pad^)
