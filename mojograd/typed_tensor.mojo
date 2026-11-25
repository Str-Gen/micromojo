"""Eager, untracked tensors backed by typed storage."""

from .dtype import _cast_value, _scalar_dtype, _supported, _width, promote_dtype
from .storage import (
    ADD,
    MUL,
    SUB,
    GPU,
    _Buffer,
    _broadcast_shape,
    _position,
)

from .layout import (
    Slice,
    _Layout,
    _size,
    _dense_strides,
    _slice,
    _select,
    _unsqueeze,
    _shrink,
    _permute,
    _expand,
    _pad,
)


def _broadcast_layout(layout: _Layout, shape: List[Int]) -> List[Int64]:
    var dims = List[Int64](length=2 * len(shape), fill=0)
    var shift = len(shape) - len(layout.shape)
    var strides = _dense_strides(layout.shape, layout.size)
    for axis in range(len(shape)):
        dims[2 * axis] = Int64(shape[axis])
        if axis >= shift and layout.shape[axis - shift] != 1:
            dims[2 * axis + 1] = Int64(strides[axis - shift])
    return dims^


def _apply[
    dtype: DType, //, op: Int
](a: Scalar[dtype], b: Scalar[dtype]) -> Scalar[dtype]:
    comptime if dtype == DType.bool:
        comptime if op == ADD:
            return a | b
        elif op == SUB:
            return a | ~b
        else:
            return a & b
    elif op == ADD:
        return a + b
    elif op == SUB:
        return a - b
    else:
        return a * b


struct TypedTensor[element: DType = DType.float32](Copyable):
    """A concrete-dtype tensor. Device operations stage through the host."""

    var _buffer: _Buffer[Self.element]
    var _layout: _Layout

    def __init__(
        out self,
        var data: List[Scalar[Self.element]],
        var shape: List[Int],
        *,
        device: Optional[GPU] = None,
    ) raises:
        comptime assert _supported(Self.element), "unsupported tensor dtype"
        var size = _size(shape)
        if len(data) != size:
            raise Error("data length does not match shape")
        self._layout = _Layout(shape^, size)
        if case .Some(gpu) = device:
            self._buffer = _Buffer[Self.element].upload(gpu, data)
        else:
            self._buffer = _Buffer[Self.element](data^)

    def __init__(
        out self, var buffer: _Buffer[Self.element], var layout: _Layout
    ):
        self._buffer = buffer^
        self._layout = layout^

    @staticmethod
    def scalar(
        value: Scalar[Self.element], *, device: Optional[GPU] = None
    ) raises -> Self:
        return Self([value], [], device=device)

    @staticmethod
    def full[
        src: DType, //
    ](
        var shape: List[Int],
        value: Scalar[src],
        *,
        device: Optional[GPU] = None,
    ) raises -> Self:
        var data = List[Scalar[Self.element]](
            length=_size(shape), fill=_cast_value[Self.element](value)
        )
        return Self(data^, shape^, device=device)

    @staticmethod
    def zeros(
        var shape: List[Int], *, device: Optional[GPU] = None
    ) raises -> Self:
        return Self.full(shape^, UInt8(0), device=device)

    @staticmethod
    def ones(
        var shape: List[Int], *, device: Optional[GPU] = None
    ) raises -> Self:
        return Self.full(shape^, UInt8(1), device=device)

    @staticmethod
    def arange(stop: Int, *, device: Optional[GPU] = None) raises -> Self:
        """Create an integer range from zero to stop."""
        return Self.arange(0, stop, device=device)

    @staticmethod
    def arange(
        start: Int, stop: Int, step: Int = 1, *, device: Optional[GPU] = None
    ) raises -> Self:
        """Create a half-open range with integer arguments and elements."""
        comptime assert Self.element.is_integral() and _supported(
            Self.element
        ), "arange requires an integer dtype"
        if step == 0:
            raise Error("arange step must be nonzero")
        if (step > 0 and stop < Int.MIN + step) or (
            step < 0 and stop > Int.MAX + step
        ):
            raise Error("arange bounds exceed Int")
        # tinygrad checks start and stop - step before determining the length.
        var boundary = stop - step
        for value in [start, boundary]:
            var converted = Int64(value).cast[Self.element]()
            if converted.cast[DType.int64]() != Int64(value) or (
                not Self.element.is_signed() and value < 0
            ):
                raise Error("arange bounds are not representable in dtype")
        if (step > 0 and start >= stop) or (step < 0 and start <= stop):
            return Self([], [0], device=device)
        # The distance can exceed Int.MAX even when the element count fits.
        var distance = UInt(stop) - UInt(start)
        var stride = UInt(step)
        if step < 0:
            distance = UInt(0) - distance
            stride = UInt(0) - stride
        var count = (distance - 1) // stride + 1
        if count > UInt(Int.MAX):
            raise Error("arange size exceeds Int")
        var size = Int(count)
        var data = List[Scalar[Self.element]](capacity=size)
        var value = start
        for i in range(size):
            data.append(Int64(value).cast[Self.element]())
            if i + 1 < size:
                value += step
        return Self(data^, [size], device=device)

    def dtype(self) -> DType:
        return Self.element

    def element_size(self) -> Int:
        return _width[Self.element]()

    def shape(self) -> List[Int]:
        return self._layout.shape.copy()

    def is_gpu(self) -> Bool:
        return Bool(self._buffer.device)

    def values(self) raises -> List[Scalar[Self.element]]:
        return self._buffer.dense(self._layout).read()

    def item(self) raises -> Scalar[Self.element]:
        if self._layout.size != 1:
            raise Error("item requires exactly one element")
        return self.values()[0]

    def shares_storage(self, other: Self) -> Bool:
        return self._buffer.shares_storage(other._buffer)

    def _view(self, var layout: _Layout) -> Self:
        return Self(self._buffer.copy(), layout^)

    def reshape(self, var shape: List[Int]) raises -> Self:
        return self._view(self._layout.reshaped(shape^))

    def slice(self, slices: List[Slice]) raises -> Self:
        return self._view(_slice(self._layout, slices).forward.copy())

    def shrink(self, bounds: List[Tuple[Int, Int]]) raises -> Self:
        return self._view(_shrink(self._layout, bounds).forward.copy())

    def select(self, axis: Int, index: Int) raises -> Self:
        return self._view(_select(self._layout, axis, index).forward.copy())

    def unsqueeze(self, axis: Int) raises -> Self:
        return self._view(_unsqueeze(self._layout, axis))

    def permute(self, order: List[Int]) raises -> Self:
        return self._view(_permute(self._layout, order).forward.copy())

    def expand(self, var shape: List[Int]) raises -> Self:
        return self._view(_expand(self._layout, shape^))

    def pad(
        self, pads: List[Tuple[Int, Int]], value: Scalar[Self.element] = 0
    ) raises -> Self:
        var movements = _pad(self._layout, pads, value != 0)
        ref crop = movements[0]
        ref pad = movements[1]
        if value == 0:
            return self._view(pad.forward.copy())
        if crop.forward.shape == pad.forward.shape:
            return self._view(crop.forward.copy())
        var buffer = self._buffer.dense(crop.forward).dense(pad.forward, value)
        return Self(
            buffer^, _Layout(pad.forward.shape.copy(), pad.forward.size)
        )

    def realize(self) -> Self:
        return self.copy()

    def contiguous(self) raises -> Self:
        if self._layout.contiguous():
            return self.copy()
        return Self(
            self._buffer.dense(self._layout),
            _Layout(self.shape(), self._layout.size),
        )

    def set_element(self, index: Int, value: Scalar[Self.element]) raises:
        self._buffer.write_view_element(self._layout, index, value)

    def cast[to: DType](self) raises -> TypedTensor[to]:
        comptime assert _supported(to), "unsupported tensor dtype"
        comptime if to == Self.element:
            return rebind[TypedTensor[to]](self).copy()
        else:
            var values = self.values()
            var result = List[Scalar[to]](capacity=len(values))
            for value in values:
                result.append(_cast_value[to](value))
            return TypedTensor[to](
                result^, self.shape(), device=self._buffer.device.copy()
            )

    def bitcast[to: DType](self) raises -> TypedTensor[to]:
        """Copy the logical bytes and rescale the last axis if widths differ."""
        comptime assert _supported(to), "unsupported tensor dtype"
        comptime if to == Self.element:
            return rebind[TypedTensor[to]](self).copy()
        else:
            comptime input_width = _width[Self.element]()
            comptime output_width = _width[to]()
            var shape = self.shape()
            comptime if input_width != output_width:
                if not shape:
                    raise Error("scalar bitcast requires equal element sizes")
                var last = len(shape) - 1
                if shape[last] > Int.MAX // input_width:
                    raise Error("bitcast row size exceeds Int")
                var row_bytes = shape[last] * input_width
                if row_bytes % output_width != 0:
                    raise Error("unsupported size in bitcast")
                shape[last] = row_bytes // output_width
            var size = _size(shape)
            var result = List[Scalar[to]](capacity=size)
            if size != 0:
                var values = self.values()
                var bytes = values.unsafe_ptr().unsafe_bitcast[UInt8]()
                for i in range(size):
                    comptime if to == DType.bool:
                        # Canonicalize the raw byte to the stored bool value.
                        result.append((bytes[unsafe_offset=i] & 1).cast[to]())
                    else:
                        var value: Scalar[to] = 0
                        var dest = Pointer(to=value).unsafe_bitcast[UInt8]()
                        comptime for byte in range(output_width):
                            dest[unsafe_offset=byte] = bytes[
                                unsafe_offset=i * output_width + byte
                            ]
                        result.append(value)
            return TypedTensor[to](
                result^, shape^, device=self._buffer.device.copy()
            )

    def _binary[
        other: DType, //, op: Int
    ](self, rhs: TypedTensor[other]) raises -> TypedTensor[
        promote_dtype[Self.element, other]()
    ]:
        comptime result_dtype = promote_dtype[Self.element, other]()
        self._buffer.check_device(rhs._buffer)
        var shape = _broadcast_shape(self._layout.shape, rhs._layout.shape)
        var size = _size(shape)
        var result = List[Scalar[result_dtype]](capacity=size)
        if size > 0:
            var left = self.values()
            var right = rhs.values()
            var left_dims = _broadcast_layout(self._layout, shape)
            var right_dims = _broadcast_layout(rhs._layout, shape)
            for i in range(size):
                var a = left[
                    _position(i, left_dims.unsafe_ptr(), len(shape), 0)
                ]
                var b = right[
                    _position(i, right_dims.unsafe_ptr(), len(shape), 0)
                ]
                result.append(
                    _apply[op](
                        _cast_value[result_dtype](a),
                        _cast_value[result_dtype](b),
                    )
                )
        return TypedTensor[result_dtype](
            result^, shape^, device=self._buffer.device.copy()
        )

    def __add__[
        other: DType
    ](self, rhs: TypedTensor[other]) raises -> TypedTensor[
        promote_dtype[Self.element, other]()
    ]:
        return self._binary[ADD](rhs)

    def __sub__[
        other: DType
    ](self, rhs: TypedTensor[other]) raises -> TypedTensor[
        promote_dtype[Self.element, other]()
    ]:
        return self._binary[SUB](rhs)

    def __mul__[
        other: DType
    ](self, rhs: TypedTensor[other]) raises -> TypedTensor[
        promote_dtype[Self.element, other]()
    ]:
        return self._binary[MUL](rhs)

    def _with_scalar[
        src: DType, //, op: Int
    ](self, rhs: Scalar[src], reverse: Bool) raises -> TypedTensor[
        _scalar_dtype[Self.element, src]()
    ]:
        comptime result_dtype = _scalar_dtype[Self.element, src]()
        var values = self.values()
        var result = List[Scalar[result_dtype]](capacity=len(values))
        var b = _cast_value[result_dtype](rhs)
        for value in values:
            var a = _cast_value[result_dtype](value)
            result.append(_apply[op](b, a) if reverse else _apply[op](a, b))
        return TypedTensor[result_dtype](
            result^, self.shape(), device=self._buffer.device.copy()
        )

    def add_scalar[
        src: DType
    ](self, rhs: Scalar[src]) raises -> TypedTensor[
        _scalar_dtype[Self.element, src]()
    ]:
        return self._with_scalar[ADD](rhs, False)

    def sub_scalar[
        src: DType
    ](self, rhs: Scalar[src], *, reverse: Bool = False) raises -> TypedTensor[
        _scalar_dtype[Self.element, src]()
    ]:
        return self._with_scalar[SUB](rhs, reverse)

    def mul_scalar[
        src: DType
    ](self, rhs: Scalar[src]) raises -> TypedTensor[
        _scalar_dtype[Self.element, src]()
    ]:
        return self._with_scalar[MUL](rhs, False)
