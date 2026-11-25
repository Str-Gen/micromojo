"""Eager, untracked tensors backed by typed storage."""

from std.math import inf
from std.sys import llvm_intrinsic

from ._keccak import _keccak_bytes, _tree_hash
from .dtype import _cast_value, _scalar_dtype, _supported, _width, promote_dtype
from .storage import (
    ADD,
    MUL,
    SUB,
    GPU,
    _Buffer,
    _broadcast_shape,
    _position,
    _same_device,
)

from .pointwise import (
    _float_unary,
    RECIPROCAL,
    SQRT,
    SIN,
    COS,
    EXP,
    EXP2,
    LOG,
    LOG2,
    TRUNC,
    FLOOR,
    CEIL,
    ROUND,
)

from .reduction import (
    _Reduction,
    _all_axes,
    _AxisLines,
    _ADD_REDUCE,
    _MUL_REDUCE,
    _MIN_REDUCE,
    _MAX_REDUCE,
    _fold,
    _reduce_group,
    _reduction_dims,
    _sum_dtype,
    _sum_acc_dtype,
    _ordered_before,
    _sort_line,
)

from .indexing import (
    _Selection,
    _gather_plan,
    _advanced_axes,
    _advanced_plan,
    _mask_plan,
    _check_scatter_source,
    _prefix_slices,
    _cat_shape,
    _split_sizes,
    _split_slices,
)
from .layout import (
    Slice,
    _Layout,
    _size,
    _axis,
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


comptime _AND = 4
comptime _OR = 5
comptime _XOR = 6
comptime _SHL = 7
comptime _SHR = 8
comptime _MAX = 9
comptime _DIV = 10
comptime _FLOORDIV = 11
comptime _TRUNCDIV = 12
comptime _MOD = 13
comptime _FMOD = 14
comptime _POW = 15

# Comparison tags are separate from arithmetic operation tags.
comptime _LT = 16
comptime _NE = 17


def _float_dtype[dtype: DType]() -> DType:
    return dtype if dtype.is_floating_point() else DType.float32


def _rounded_dtype[dtype: DType]() -> DType:
    return DType.float32 if dtype == DType.bool else dtype


def _apply[
    dtype: DType, //, op: Int
](a: Scalar[dtype], b: Scalar[dtype]) raises -> Scalar[dtype]:
    comptime match op:
        case == ADD:
            comptime if dtype == DType.bool:
                return a | b
            else:
                return a + b
        case == SUB:
            comptime if dtype == DType.bool:
                return a | ~b
            else:
                return a - b
        case == MUL:
            comptime if dtype == DType.bool:
                return a & b
            else:
                return a * b
        case == _MAX:
            return b if a < b else a
        case == _AND | == _OR | == _XOR:
            comptime if dtype.is_floating_point():
                raise Error(
                    "bitwise operations require integer or bool operands"
                )
            elif op == _AND:
                return a & b
            elif op == _OR:
                return a | b
            else:
                return a ^ b
        case == _SHL | == _SHR:
            comptime if not dtype.is_integral():
                raise Error("shift requires integer operands")
            else:
                if b < 0 or b.cast[.uint64]() >= UInt64(8 * _width[dtype]()):
                    raise Error("shift count is outside the element width")
                return a << b if op == _SHL else a >> b
        case == _DIV | == _FLOORDIV | == _TRUNCDIV | == _MOD | == _FMOD:
            comptime if dtype.is_floating_point():
                comptime work = _float_dtype[
                    promote_dtype[dtype, DType.float32]()
                ]()
                var x = a.cast[work]()
                var y = b.cast[work]()
                var quotient = x * _float_unary[RECIPROCAL](y)
                comptime if op == _FLOORDIV or op == _MOD:
                    quotient = _float_unary[FLOOR](quotient)
                elif op == _TRUNCDIV or op == _FMOD:
                    quotient = _float_unary[TRUNC](quotient)
                comptime if op == _MOD or op == _FMOD:
                    return (x - quotient * y).cast[dtype]()
                else:
                    return quotient.cast[dtype]()
            else:
                if b == 0:
                    raise Error("integer division by zero")
                # Widened semantics for the one quotient that overflows a
                # signed lane. Handle it before executing the division.
                comptime if dtype.is_signed():
                    if b == -1:
                        return -a if op == _TRUNCDIV or op == _FLOORDIV else 0
                comptime if op == _FLOORDIV:
                    return a // b
                var remainder = a % b
                comptime if op == _MOD:
                    return remainder
                else:
                    var adjust = False
                    comptime if dtype.is_signed():
                        adjust = remainder != 0 and ((a < 0) != (b < 0))
                    comptime if op == _FMOD:
                        return remainder - b if adjust else remainder
                    else:
                        return a // b + 1 if adjust else a // b
        case == _POW:
            comptime if dtype.is_floating_point():
                comptime work = promote_dtype[dtype, DType.float32]()
                comptime assert work.is_floating_point()
                return llvm_intrinsic[
                    "llvm.pow", Scalar[work], has_side_effect=False
                ](a.cast[work](), b.cast[work]()).cast[dtype]()
            else:
                comptime if dtype == DType.bool:
                    return a | ~b
                else:
                    if b < 0:
                        raise Error(
                            "negative exponent requires a floating-point base"
                        )
                    var result: Scalar[dtype] = 1
                    var base = a
                    var exponent = b.cast[.uint64]()
                    while exponent != 0:
                        if exponent & 1 != 0:
                            result *= base
                        exponent >>= 1
                        base *= base
                    return result
        case _:
            comptime assert False, "unknown binary operation"


def _bitcast_shape[
    input_width: Int, output_width: Int
](var shape: List[Int]) raises -> List[Int]:
    comptime if input_width != output_width:
        if not shape:
            raise Error("scalar bitcast requires equal element sizes")
        var axis = len(shape) - 1
        if shape[axis] > Int.MAX // input_width:
            raise Error("bitcast row size exceeds Int")
        var row_bytes = shape[axis] * input_width
        if row_bytes % output_width != 0:
            raise Error("unsupported size in bitcast")
        shape[axis] = row_bytes // output_width
    return shape^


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

    @staticmethod
    def linspace(
        start: Float64,
        stop: Float64,
        steps: Int,
        *,
        device: Optional[GPU] = None,
    ) raises -> Self:
        """Create an inclusive linear sequence using FP32 interpolation."""
        if steps < 0:
            raise Error("number of steps must be nonnegative")
        if Self.element == DType.bool:
            raise Error("linspace does not support bool")
        if steps == 0:
            return Self([], [0], device=device)
        if steps == 1:
            return Self.full([1], start, device=device)
        var step = Float32((stop - start) / Float64(steps - 1))
        var first = Float32(start)
        var data = List[Scalar[Self.element]](capacity=steps)
        for i in range(steps):
            var value = first + Float32(i) * step
            data.append(_cast_value[Self.element](value))
        return Self(data^, [steps], device=device)

    @staticmethod
    def eye(rows: Int, *, device: Optional[GPU] = None) raises -> Self:
        """Create a square identity matrix."""
        return Self.eye(rows, rows, device=device)

    @staticmethod
    def eye(
        rows: Int, cols: Int, *, device: Optional[GPU] = None
    ) raises -> Self:
        """Create a matrix with ones on its main diagonal."""
        var shape: List[Int] = [rows, cols]
        var data = List[Scalar[Self.element]](
            length=_size(shape), fill=Scalar[Self.element](0)
        )
        for i in range(min(rows, cols)):
            data[i * cols + i] = Scalar[Self.element](1)
        return Self(data^, shape^, device=device)

    def dtype(self) -> DType:
        return Self.element

    def element_size(self) -> Int:
        return _width[Self.element]()

    def shape(self) -> List[Int]:
        return self._layout.shape.copy()

    def ndim(self) -> Int:
        return len(self._layout.shape)

    def numel(self) -> Int:
        return self._layout.size

    def size(self, axis: Int) raises -> Int:
        return self._layout.axis_size(axis)

    def nbytes(self) raises -> Int:
        """Count bytes of logical elements, including repeated elements."""
        return self._layout.nbytes(self.element_size())

    def is_gpu(self) -> Bool:
        return Bool(self._buffer.device)

    def device(self) -> Optional[GPU]:
        return self._buffer.device.copy()

    def to(self, device: Optional[GPU] = None) raises -> Self:
        """Move logical values to a device (None is CPU), preserving dtype."""
        if _same_device(self._buffer.device, device):
            return self.copy()
        return Self(
            self._buffer.transfer(self._layout, device),
            _Layout(self.shape(), self._layout.size),
        )

    def values(self) raises -> List[Scalar[Self.element]]:
        return self._buffer.dense(self._layout).read()

    def item(self) raises -> Scalar[Self.element]:
        if self._layout.size != 1:
            raise Error("item requires exactly one element")
        return self.values()[0]

    def keccak(self, mode: String = "sha3_256") raises -> TypedTensor[.uint8]:
        """Hash each last-axis byte sequence independently."""
        match mode:
            case "sha3_224":
                return self.keccak(144, 6)
            case "sha3_256":
                return self.keccak(136, 6)
            case "shake_128":
                return self.keccak(168, 31)
            case _:
                raise Error(t"unknown Keccak mode {mode}")

    def keccak(self, rate: Int, domain: UInt8) raises -> TypedTensor[.uint8]:
        """Use a custom rate in bytes and the supplied domain byte."""
        if _width[Self.element]() != 1 or self.ndim() == 0:
            raise Error("Keccak requires byte-sized elements and a last axis")
        if rate <= 0 or rate > 200:
            raise Error("Keccak rate must be between 1 and 200 bytes")
        var shape = self.shape()
        var width = shape.pop()
        var digest_size = (200 - rate) // 2
        shape.append(digest_size)
        var output_size = _size(shape)
        var output = List[UInt8](capacity=output_size)
        if output_size > 0:
            var bytes = self.to().bitcast[.uint8]().values()
            var span = Span(bytes)
            for row in range(output_size // digest_size):
                var start = row * width
                _keccak_bytes(
                    span[start : start + width], width, rate, domain, output
                )
        return TypedTensor[.uint8](output^, shape^, device=self.device())

    def hash(self) raises -> TypedTensor[.uint8]:
        """Hash the logical bytes using the TINYFS tree format."""
        var bytes = self.to().reshape([self.numel()]).bitcast[.uint8]().values()
        return TypedTensor[.uint8](
            _tree_hash(bytes^), [16], device=self.device()
        )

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

    def _index_values(self) raises -> List[Int]:
        comptime if not Self.element.is_integral() or Self.element == .bool:
            raise Error("index tensor must have an integer dtype")
        else:
            var values = self.values()
            var indices = List[Int](capacity=len(values))
            for value in values:
                comptime if Self.element == .uint64:
                    indices.append(
                        Int(min(value.cast[.uint64](), UInt64(Int.MAX)))
                    )
                else:
                    indices.append(Int(value))
            return indices^

    def _gather_selection[
        idx: DType
    ](self, axis: Int, index: TypedTensor[idx]) raises -> _Selection:
        self._buffer.check_device(index._buffer)
        return _gather_plan(
            self._layout, axis, index._layout.shape, index._index_values()
        )

    def _advanced_selection[
        idx: DType
    ](
        self, axes: List[Int], indices: List[TypedTensor[idx]]
    ) raises -> _Selection:
        if len(axes) != len(indices):
            raise Error("expected one index tensor per indexed axis")
        var dims = _advanced_axes(axes, len(self._layout.shape))
        var shape = List[Int]()
        for index in indices:
            self._buffer.check_device(index._buffer)
            shape = _broadcast_shape(shape, index._layout.shape)
        var values = List[List[Int]](capacity=len(indices))
        for index in indices:
            values.append(index.expand(shape.copy())._index_values())
        return _advanced_plan(self._layout, dims, shape, values)

    def _mask_selection[
        mask: DType
    ](
        self, condition: TypedTensor[mask], size: Optional[Int]
    ) raises -> _Selection:
        comptime if mask != .bool:
            raise Error("masked selection requires a bool mask")
        else:
            self._buffer.check_device(condition._buffer)
            return _mask_plan(
                self._layout.shape,
                condition._layout,
                rebind[List[Scalar[.bool]]](condition._buffer.read()),
                size,
            )

    def _take(
        self, selection: _Selection, fill: Scalar[Self.element] = 0
    ) raises -> Self:
        var result = List[Scalar[Self.element]](
            capacity=len(selection.positions)
        )
        if selection.positions:
            var source = self.values()
            for position in selection.positions:
                result.append(fill if position < 0 else source[position])
        return Self(
            self._buffer.from_host(result^),
            _Layout(selection.shape.copy(), len(selection.positions)),
        )

    def gather[
        idx: DType
    ](self, axis: Int, index: TypedTensor[idx]) raises -> Self:
        """Gather per coordinate on one axis. Out-of-range indices read zero."""
        return self._take(self._gather_selection(axis, index))

    def index[
        idx: DType
    ](self, axes: List[Int], indices: List[TypedTensor[idx]]) raises -> Self:
        """Read broadcast integer indices on the given axes. Negative indices wrap once.
        """
        return self._take(self._advanced_selection(axes, indices))

    def masked_select[
        mask: DType
    ](
        self,
        condition: TypedTensor[mask],
        size: Optional[Int] = None,
        fill_value: Scalar[Self.element] = 0,
    ) raises -> Self:
        """Read true positions in logical order, with an optional fixed output size.
        """
        return self._take(self._mask_selection(condition, size), fill_value)

    def _scatter(self, selection: _Selection, source: Self) raises -> Self:
        var output = self.values()
        var values = source.values()
        for i in range(len(selection.positions)):
            var position = selection.positions[i]
            if position >= 0:
                output[position] = values[i]
        return Self(
            self._buffer.from_host(output^),
            _Layout(self.shape(), self._layout.size),
        )

    def scatter[
        idx: DType
    ](self, axis: Int, index: TypedTensor[idx], source: Self) raises -> Self:
        """Replace indexed elements with the last source value at each destination.
        """
        self._buffer.check_device(source._buffer)
        var selection = self._gather_selection(axis, index)
        _check_scatter_source(source._layout.shape, selection.shape)
        return self._scatter(
            selection, source.slice(_prefix_slices(selection.shape))
        )

    def _scatter_sum(
        self, selection: _Selection, source: Self, include_self: Bool
    ) raises -> TypedTensor[_sum_dtype[Self.element]()]:
        comptime result_dtype = _sum_dtype[Self.element]()
        comptime acc_dtype = _sum_acc_dtype[Self.element]()
        var base = self.values()
        var values = source.values()
        var sums = List[Scalar[acc_dtype]](length=len(base), fill=0)
        var touched = List[Bool](length=len(base), fill=False)
        for i in range(len(selection.positions)):
            var position = selection.positions[i]
            if position >= 0:
                sums[position] += _cast_value[acc_dtype](values[i])
                touched[position] = True
        var result = List[Scalar[result_dtype]](capacity=len(base))
        for i in range(len(base)):
            var original = _cast_value[result_dtype](
                base[i]
            ) if include_self or not touched[i] else Scalar[result_dtype](0)
            result.append(_cast_value[result_dtype](sums[i]) + original)
        return TypedTensor[result_dtype](
            result^, self.shape(), device=self._buffer.device.copy()
        )

    def scatter_sum[
        idx: DType
    ](
        self,
        axis: Int,
        index: TypedTensor[idx],
        source: Self,
        *,
        include_self: Bool = True,
    ) raises -> TypedTensor[_sum_dtype[Self.element]()]:
        """Sum repeated updates, optionally excluding the original at written positions.
        """
        self._buffer.check_device(source._buffer)
        var selection = self._gather_selection(axis, index)
        _check_scatter_source(source._layout.shape, selection.shape)
        return self._scatter_sum(
            selection,
            source.slice(_prefix_slices(selection.shape)),
            include_self,
        )

    def _assign(self, selection: _Selection, source: Self) raises:
        self._buffer.check_device(source._buffer)
        if len(source._layout.shape) > len(selection.shape):
            raise Error(
                "assignment source cannot broadcast to the indexed shape"
            )
        var expanded = source.expand(selection.shape.copy())
        var physical = List[Int](capacity=len(selection.positions))
        for position in selection.positions:
            if position < 0:
                physical.append(-1)
                continue
            var address = self._layout.position(position)
            if address < 0:
                raise Error("cannot write to padding")
            physical.append(address)
        if physical:
            self._buffer.write_positions(physical, expanded.values())

    def assign(self, source: Self) raises:
        """Write broadcast values through this view after snapshotting the source.
        """
        var positions = List[Int](capacity=self._layout.size)
        for i in range(self._layout.size):
            positions.append(i)
        self._assign(_Selection(self.shape(), positions^), source)

    def set_index[
        idx: DType
    ](
        self, axes: List[Int], indices: List[TypedTensor[idx]], source: Self
    ) raises:
        """Apply advanced indexed assignment to the shared backing storage."""
        self._assign(self._advanced_selection(axes, indices), source)

    def cat[
        other: DType
    ](self, right: TypedTensor[other], axis: Int = 0) raises -> TypedTensor[
        promote_dtype[Self.element, other]()
    ]:
        """Concatenate two tensors along an existing axis."""
        self._buffer.check_device(right._buffer)
        var dim = _axis(axis, len(self._layout.shape))
        var shape = _cat_shape(self._layout.shape, right._layout.shape, dim)
        var size = _size(shape)
        comptime result_dtype = promote_dtype[Self.element, other]()
        var output = List[Scalar[result_dtype]](capacity=size)
        if size > 0:
            var left_values = self.values()
            var right_values = right.values()
            var strides = _dense_strides(shape, size)
            var left_width = self._layout.shape[dim] * strides[dim]
            var right_width = right._layout.shape[dim] * strides[dim]
            for row in range(size // (left_width + right_width)):
                for i in range(left_width):
                    output.append(
                        _cast_value[result_dtype](
                            left_values[row * left_width + i]
                        )
                    )
                for i in range(right_width):
                    output.append(
                        _cast_value[result_dtype](
                            right_values[row * right_width + i]
                        )
                    )
        return TypedTensor[result_dtype](
            output^, shape^, device=self._buffer.device.copy()
        )

    def split(self, sizes: List[Int], axis: Int = 0) raises -> List[Self]:
        """Return storage-sharing slices of the given sizes."""
        var dim = _axis(axis, len(self._layout.shape))
        var parts = List[Self](capacity=len(sizes))
        for slices in _split_slices(self._layout.shape, sizes, dim):
            parts.append(self.slice(slices))
        return parts^

    def split(self, size: Int, axis: Int = 0) raises -> List[Self]:
        var dim = _axis(axis, len(self._layout.shape))
        return self.split(_split_sizes(self._layout.shape[dim], size), dim)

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
            var shape = _bitcast_shape[input_width, output_width](
                self.shape()
            )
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
        other: DType,
        //,
        op: Int,
        operand: DType = promote_dtype[Self.element, other](),
        result_dtype: DType = DType.bool if op == _LT or op == _NE else operand,
    ](
        self, rhs: TypedTensor[other], *, reverse: Bool = False
    ) raises -> TypedTensor[result_dtype]:
        self._buffer.check_device(rhs._buffer)
        comptime if op == _AND or op == _OR or op == _XOR:
            if operand.is_floating_point():
                raise Error(
                    "bitwise operations require integer or bool operands"
                )
        elif op == _SHL or op == _SHR:
            if not operand.is_integral():
                raise Error("shift requires integer operands")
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
                var x = _cast_value[operand](a)
                var y = _cast_value[operand](b)
                comptime if op == _LT:
                    result.append(
                        Scalar[.bool]((y < x) if reverse else (x < y)).cast[
                            result_dtype
                        ]()
                    )
                elif op == _NE:
                    result.append(Scalar[.bool](x != y).cast[result_dtype]())
                else:
                    var value = _apply[op](y, x) if reverse else _apply[op](
                        x, y
                    )
                    result.append(value.cast[result_dtype]())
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

    def div[
        other: DType
    ](self, rhs: TypedTensor[other]) raises -> TypedTensor[
        _float_dtype[promote_dtype[Self.element, other]()]()
    ]:
        return self._binary[
            _DIV, _float_dtype[promote_dtype[Self.element, other]()]()
        ](rhs)

    def floor_div[
        other: DType
    ](self, rhs: TypedTensor[other]) raises -> TypedTensor[
        _rounded_dtype[promote_dtype[Self.element, other]()]()
    ]:
        return self._binary[
            _FLOORDIV, _rounded_dtype[promote_dtype[Self.element, other]()]()
        ](rhs)

    def trunc_div[
        other: DType
    ](self, rhs: TypedTensor[other]) raises -> TypedTensor[
        _rounded_dtype[promote_dtype[Self.element, other]()]()
    ]:
        return self._binary[
            _TRUNCDIV, _rounded_dtype[promote_dtype[Self.element, other]()]()
        ](rhs)

    def mod[
        other: DType
    ](self, rhs: TypedTensor[other]) raises -> TypedTensor[
        _rounded_dtype[promote_dtype[Self.element, other]()]()
    ]:
        return self._binary[
            _MOD, _rounded_dtype[promote_dtype[Self.element, other]()]()
        ](rhs)

    def fmod[
        other: DType
    ](self, rhs: TypedTensor[other]) raises -> TypedTensor[
        _rounded_dtype[promote_dtype[Self.element, other]()]()
    ]:
        return self._binary[
            _FMOD, _rounded_dtype[promote_dtype[Self.element, other]()]()
        ](rhs)

    def pow[
        other: DType
    ](self, rhs: TypedTensor[other]) raises -> TypedTensor[
        promote_dtype[Self.element, other]()
    ]:
        return self._binary[_POW](rhs)

    def maximum[
        other: DType
    ](self, rhs: TypedTensor[other]) raises -> TypedTensor[
        promote_dtype[Self.element, other]()
    ]:
        return self._binary[_MAX](rhs)

    def bitwise_and[
        other: DType
    ](self, rhs: TypedTensor[other]) raises -> TypedTensor[
        promote_dtype[Self.element, other]()
    ]:
        return self._binary[_AND](rhs)

    def bitwise_or[
        other: DType
    ](self, rhs: TypedTensor[other]) raises -> TypedTensor[
        promote_dtype[Self.element, other]()
    ]:
        return self._binary[_OR](rhs)

    def bitwise_xor[
        other: DType
    ](self, rhs: TypedTensor[other]) raises -> TypedTensor[
        promote_dtype[Self.element, other]()
    ]:
        return self._binary[_XOR](rhs)

    def lshift[
        other: DType
    ](self, rhs: TypedTensor[other]) raises -> TypedTensor[
        promote_dtype[Self.element, other]()
    ]:
        return self._binary[_SHL](rhs)

    def rshift[
        other: DType
    ](self, rhs: TypedTensor[other]) raises -> TypedTensor[
        promote_dtype[Self.element, other]()
    ]:
        return self._binary[_SHR](rhs)

    def __truediv__[
        other: DType
    ](self, rhs: TypedTensor[other]) raises -> TypedTensor[
        _float_dtype[promote_dtype[Self.element, other]()]()
    ]:
        return self.div(rhs)

    def __floordiv__[
        other: DType
    ](self, rhs: TypedTensor[other]) raises -> TypedTensor[
        _rounded_dtype[promote_dtype[Self.element, other]()]()
    ]:
        return self.floor_div(rhs)

    def __mod__[
        other: DType
    ](self, rhs: TypedTensor[other]) raises -> TypedTensor[
        _rounded_dtype[promote_dtype[Self.element, other]()]()
    ]:
        return self.mod(rhs)

    def eq[
        other: DType
    ](self, rhs: TypedTensor[other]) raises -> TypedTensor[.bool]:
        return self.ne(rhs).bitwise_not()

    def ne[
        other: DType
    ](self, rhs: TypedTensor[other]) raises -> TypedTensor[.bool]:
        return self._binary[_NE](rhs)

    def lt[
        other: DType
    ](self, rhs: TypedTensor[other]) raises -> TypedTensor[.bool]:
        return self._binary[_LT](rhs)

    def gt[
        other: DType
    ](self, rhs: TypedTensor[other]) raises -> TypedTensor[.bool]:
        return self._binary[_LT](rhs, reverse=True)

    def le[
        other: DType
    ](self, rhs: TypedTensor[other]) raises -> TypedTensor[.bool]:
        return self.gt(rhs).bitwise_not()

    def ge[
        other: DType
    ](self, rhs: TypedTensor[other]) raises -> TypedTensor[.bool]:
        return self.lt(rhs).bitwise_not()

    def where[
        yes: DType, no: DType
    ](
        self, when_true: TypedTensor[yes], when_false: TypedTensor[no]
    ) raises -> TypedTensor[promote_dtype[yes, no]()]:
        comptime result_dtype = promote_dtype[yes, no]()
        comptime if Self.element != DType.bool:
            raise Error("where condition must be bool")
        else:
            self._buffer.check_device(when_true._buffer)
            self._buffer.check_device(when_false._buffer)
            var shape = _broadcast_shape(
                self._layout.shape,
                _broadcast_shape(
                    when_true._layout.shape, when_false._layout.shape
                ),
            )
            var size = _size(shape)
            var result = List[Scalar[result_dtype]](capacity=size)
            if size > 0:
                var flags = self.values()
                var left = when_true.values()
                var right = when_false.values()
                var flag_dims = _broadcast_layout(self._layout, shape)
                var left_dims = _broadcast_layout(when_true._layout, shape)
                var right_dims = _broadcast_layout(when_false._layout, shape)
                var rank = len(shape)
                for i in range(size):
                    if flags[_position(i, flag_dims.unsafe_ptr(), rank, 0)]:
                        var index = _position(
                            i, left_dims.unsafe_ptr(), rank, 0
                        )
                        result.append(_cast_value[result_dtype](left[index]))
                    else:
                        var index = _position(
                            i, right_dims.unsafe_ptr(), rank, 0
                        )
                        result.append(_cast_value[result_dtype](right[index]))
            return TypedTensor[result_dtype](
                result^, shape^, device=self._buffer.device.copy()
            )

    def masked_fill[
        mask: DType, value: DType
    ](
        self, condition: TypedTensor[mask], replacement: TypedTensor[value]
    ) raises -> TypedTensor[promote_dtype[value, Self.element]()]:
        return condition.where(replacement, self)

    def bitwise_not(self) raises -> Self:
        comptime if Self.element.is_floating_point():
            raise Error("bitwise operations require integer or bool operands")
        else:
            return self._with_scalar[_XOR](
                ~Scalar[Self.element](0), False
            ).cast[Self.element]()

    def logical_not(self) raises -> TypedTensor[.bool]:
        return self.cast[.bool]().bitwise_not()

    def __neg__(self) raises -> Self:
        comptime if Self.element == DType.bool:
            return self.bitwise_not()
        else:
            return self._with_scalar[MUL](
                Scalar[Self.element](0) - 1, False
            ).cast[Self.element]()

    def square(self) raises -> Self:
        return (self * self).cast[Self.element]()

    def minimum[
        other: DType
    ](self, rhs: TypedTensor[other]) raises -> TypedTensor[
        promote_dtype[other, Self.element]()
    ]:
        return rhs.lt(self).where(rhs, self)

    def sign(self) raises -> Self:
        var device = self._buffer.device.copy()
        var zero = Self.scalar(0, device=device)
        comptime if Self.element.is_signed():
            var one = Self.scalar(1, device=device)
            return (
                self.ne(zero)
                .where(self.lt(zero).where(-one, one), zero)
                .cast[Self.element]()
            )
        else:
            return self.ne(zero).cast[Self.element]()

    def abs(self) raises -> Self:
        return (self * self.sign()).cast[Self.element]()

    def relu(self) raises -> Self:
        var zero = Self.scalar(0, device=self._buffer.device.copy())
        return self.gt(zero).where(self, zero).cast[Self.element]()

    def isnan(self) raises -> TypedTensor[.bool]:
        return self.ne(self)

    def isinf(
        self, *, detect_positive: Bool = True, detect_negative: Bool = True
    ) raises -> TypedTensor[.bool]:
        var device = self._buffer.device.copy()
        comptime if Self.element.is_floating_point():
            var positive = Self.scalar(inf[Self.element](), device=device)
            var negative = -positive
            var high = self.eq(positive) if detect_positive else TypedTensor[
                .bool
            ].zeros([], device=device)
            var low = self.eq(negative) if detect_negative else TypedTensor[
                .bool
            ].zeros([], device=device)
            # If both signs are disabled, preserve the input shape.
            return high.bitwise_or(low).cast[.bool]().expand(self.shape())
        else:
            return TypedTensor[.bool].zeros(self.shape(), device=device)

    def isfinite(self) raises -> TypedTensor[.bool]:
        return self.isinf().bitwise_or(self.isnan()).cast[.bool]().bitwise_not()

    def _unary_float[
        op: Int, result_dtype: DType = _float_dtype[Self.element]()
    ](self) raises -> TypedTensor[result_dtype]:
        var values = self.values()
        var result = List[Scalar[result_dtype]](capacity=len(values))
        for value in values:
            result.append(_float_unary[op](value.cast[result_dtype]()))
        return TypedTensor[result_dtype](
            result^, self.shape(), device=self._buffer.device.copy()
        )

    def reciprocal(self) raises -> TypedTensor[_float_dtype[Self.element]()]:
        return self._unary_float[RECIPROCAL]()

    def sqrt(self) raises -> TypedTensor[_float_dtype[Self.element]()]:
        return self._unary_float[SQRT]()

    def sin(self) raises -> TypedTensor[_float_dtype[Self.element]()]:
        return self._unary_float[SIN]()

    def cos(self) raises -> TypedTensor[_float_dtype[Self.element]()]:
        return self._unary_float[COS]()

    def exp(self) raises -> TypedTensor[_float_dtype[Self.element]()]:
        return self._unary_float[EXP]()

    def exp2(self) raises -> TypedTensor[_float_dtype[Self.element]()]:
        return self._unary_float[EXP2]()

    def log(self) raises -> TypedTensor[_float_dtype[Self.element]()]:
        return self._unary_float[LOG]()

    def log2(self) raises -> TypedTensor[_float_dtype[Self.element]()]:
        return self._unary_float[LOG2]()

    def round(self) raises -> TypedTensor[_float_dtype[Self.element]()]:
        return self._unary_float[ROUND]()

    def trunc(self) raises -> Self:
        comptime if Self.element.is_floating_point():
            return self._unary_float[TRUNC, Self.element]()
        else:
            return self.copy()

    def floor(self) raises -> Self:
        comptime if Self.element.is_floating_point():
            return self._unary_float[FLOOR, Self.element]()
        else:
            return self.copy()

    def ceil(self) raises -> Self:
        comptime if Self.element.is_floating_point():
            return self._unary_float[CEIL, Self.element]()
        else:
            return self.copy()

    def rsqrt(self) raises -> TypedTensor[_float_dtype[Self.element]()]:
        return self.sqrt().reciprocal().cast[_float_dtype[Self.element]()]()

    def tan(self) raises -> TypedTensor[_float_dtype[Self.element]()]:
        return (self.sin() / self.cos()).cast[_float_dtype[Self.element]()]()

    def sigmoid(self) raises -> TypedTensor[_float_dtype[Self.element]()]:
        var x = self.cast[_float_dtype[Self.element]()]()
        return (
            (-x)
            .exp()
            .add_scalar(Float32(1))
            .reciprocal()
            .cast[_float_dtype[Self.element]()]()
        )

    def tanh(self) raises -> TypedTensor[_float_dtype[Self.element]()]:
        return (
            self.mul_scalar(Float32(2))
            .sigmoid()
            .mul_scalar(Float32(2))
            .sub_scalar(Float32(1))
            .cast[_float_dtype[Self.element]()]()
        )

    def _reduce[op: Int](self, plan: _Reduction) raises -> Self:
        if plan.count == 1:
            return self.reshape(plan.shape.copy())
        var values = self.values()
        var dims = _reduction_dims(plan.kept, self._layout.shape)
        var data = List[Scalar[Self.element]](capacity=plan.size)
        for group in range(plan.size):
            data.append(
                _reduce_group[op=op](
                    group,
                    values.unsafe_ptr(),
                    dims.unsafe_ptr(),
                    len(plan.kept),
                    plan.count,
                )
            )
        return Self(data^, plan.shape.copy(), device=self._buffer.device)

    def sum(
        self, *, keepdim: Bool = False
    ) raises -> TypedTensor[_sum_dtype[Self.element]()]:
        return self.sum(_all_axes(len(self._layout.shape)), keepdim=keepdim)

    def sum(
        self, axes: List[Int], *, keepdim: Bool = False
    ) raises -> TypedTensor[_sum_dtype[Self.element]()]:
        var plan = _Reduction(self._layout.shape, axes, keepdim)
        return (
            self.cast[_sum_acc_dtype[Self.element]()]()
            ._reduce[_ADD_REDUCE](plan)
            .cast[_sum_dtype[Self.element]()]()
        )

    def sum(
        self, axis: Int, *, keepdim: Bool = False
    ) raises -> TypedTensor[_sum_dtype[Self.element]()]:
        return self.sum(axes=[axis], keepdim=keepdim)

    def sum_as[
        dtype: DType
    ](self, *, keepdim: Bool = False) raises -> TypedTensor[dtype]:
        return self.sum_as[dtype](
            _all_axes(len(self._layout.shape)), keepdim=keepdim
        )

    def sum_as[
        dtype: DType
    ](self, axes: List[Int], *, keepdim: Bool = False) raises -> TypedTensor[
        dtype
    ]:
        """Specify the accumulation and result dtype."""
        return self.cast[dtype]()._reduce[_ADD_REDUCE](
            _Reduction(self._layout.shape, axes, keepdim)
        )

    def prod(self, *, keepdim: Bool = False) raises -> Self:
        return self.prod(_all_axes(len(self._layout.shape)), keepdim=keepdim)

    def prod(self, axes: List[Int], *, keepdim: Bool = False) raises -> Self:
        return self._reduce[_MUL_REDUCE](
            _Reduction(self._layout.shape, axes, keepdim)
        )

    def prod(self, axis: Int, *, keepdim: Bool = False) raises -> Self:
        return self.prod(axes=[axis], keepdim=keepdim)

    def prod_as[
        dtype: DType
    ](self, *, keepdim: Bool = False) raises -> TypedTensor[dtype]:
        return self.prod_as[dtype](
            _all_axes(len(self._layout.shape)), keepdim=keepdim
        )

    def prod_as[
        dtype: DType
    ](self, axes: List[Int], *, keepdim: Bool = False) raises -> TypedTensor[
        dtype
    ]:
        return self.cast[dtype]().prod(axes, keepdim=keepdim)

    def max(self, *, keepdim: Bool = False) raises -> Self:
        return self.max(_all_axes(len(self._layout.shape)), keepdim=keepdim)

    def max(self, axes: List[Int], *, keepdim: Bool = False) raises -> Self:
        return self._reduce[_MAX_REDUCE](
            _Reduction(self._layout.shape, axes, keepdim)
        )

    def max(self, axis: Int, *, keepdim: Bool = False) raises -> Self:
        return self.max(axes=[axis], keepdim=keepdim)

    def min(self, *, keepdim: Bool = False) raises -> Self:
        return self.min(_all_axes(len(self._layout.shape)), keepdim=keepdim)

    def min(self, axes: List[Int], *, keepdim: Bool = False) raises -> Self:
        return self._reduce[_MIN_REDUCE](
            _Reduction(self._layout.shape, axes, keepdim)
        )

    def min(self, axis: Int, *, keepdim: Bool = False) raises -> Self:
        return self.min(axes=[axis], keepdim=keepdim)

    def any(self, *, keepdim: Bool = False) raises -> TypedTensor[DType.bool]:
        return self.any(_all_axes(len(self._layout.shape)), keepdim=keepdim)

    def any(
        self, axes: List[Int], *, keepdim: Bool = False
    ) raises -> TypedTensor[DType.bool]:
        return self.cast[DType.bool]().max(axes, keepdim=keepdim)

    def any(
        self, axis: Int, *, keepdim: Bool = False
    ) raises -> TypedTensor[DType.bool]:
        return self.any(axes=[axis], keepdim=keepdim)

    def all(self, *, keepdim: Bool = False) raises -> TypedTensor[DType.bool]:
        return self.all(_all_axes(len(self._layout.shape)), keepdim=keepdim)

    def all(
        self, axes: List[Int], *, keepdim: Bool = False
    ) raises -> TypedTensor[DType.bool]:
        return self.cast[DType.bool]().min(axes, keepdim=keepdim)

    def all(
        self, axis: Int, *, keepdim: Bool = False
    ) raises -> TypedTensor[DType.bool]:
        return self.all(axes=[axis], keepdim=keepdim)

    def mean(
        self, *, keepdim: Bool = False
    ) raises -> TypedTensor[_float_dtype[Self.element]()]:
        return self.mean(_all_axes(len(self._layout.shape)), keepdim=keepdim)

    def mean(
        self, axes: List[Int], *, keepdim: Bool = False
    ) raises -> TypedTensor[_float_dtype[Self.element]()]:
        var plan = _Reduction(self._layout.shape, axes, keepdim)
        var total = self.cast[_sum_acc_dtype[Self.element]()]()._reduce[
            _ADD_REDUCE
        ](plan)
        comptime dtype = _float_dtype[_sum_acc_dtype[Self.element]()]()
        var divisor = TypedTensor[dtype].scalar(
            Int64(plan.count).cast[dtype](), device=self._buffer.device
        )
        return (total.cast[dtype]() / divisor).cast[
            _float_dtype[Self.element]()
        ]()

    def mean(
        self, axis: Int, *, keepdim: Bool = False
    ) raises -> TypedTensor[_float_dtype[Self.element]()]:
        return self.mean(axes=[axis], keepdim=keepdim)

    def _scan[op: Int](self, axis: Int) raises -> Self:
        var lines = _AxisLines(self._layout.shape, axis, self._layout.size)
        var data = self.values()
        for line in range(lines.count):
            var start = lines.start(line)
            for i in range(1, lines.length):
                var position = start + i * lines.stride
                data[position] = _fold[op=op](
                    data[position - lines.stride], data[position]
                )
        return Self(data^, self.shape(), device=self._buffer.device)

    def cumsum(
        self, axis: Int = 0
    ) raises -> TypedTensor[_sum_dtype[Self.element]()]:
        return (
            self.cast[_sum_acc_dtype[Self.element]()]()
            ._scan[_ADD_REDUCE](axis)
            .cast[_sum_dtype[Self.element]()]()
        )

    def cumprod(self, axis: Int) raises -> Self:
        return self._scan[_MUL_REDUCE](axis)

    def _cumextreme[
        op: Int
    ](self, axis: Int) raises -> Tuple[Self, TypedTensor[DType.int32]]:
        var lines = _AxisLines(self._layout.shape, axis, self._layout.size)
        var data = self.values()
        var indices = List[Int32](length=len(data), fill=0)
        for line in range(lines.count):
            var start = lines.start(line)
            var best = data[start]
            var index = 0
            for i in range(lines.length):
                var position = start + i * lines.stride
                if _ordered_before[op=op](data[position], best):
                    best = data[position]
                    index = i
                data[position] = best
                indices[position] = Int32(
                    index if best == best else lines.length
                )
        return (
            Self(data^, self.shape(), device=self._buffer.device),
            TypedTensor[DType.int32](
                indices^, self.shape(), device=self._buffer.device
            ),
        )

    def cummax(
        self, axis: Int = 0
    ) raises -> Tuple[Self, TypedTensor[DType.int32]]:
        return self._cumextreme[_MAX_REDUCE](axis)

    def cummin(
        self, axis: Int = 0
    ) raises -> Tuple[Self, TypedTensor[DType.int32]]:
        return self._cumextreme[_MIN_REDUCE](axis)

    def _argextreme[
        op: Int
    ](self, axis: Optional[Int], keepdim: Bool) raises -> TypedTensor[
        DType.int32
    ]:
        if case .Some(dim) = axis:
            return self._argextreme[op](dim, keepdim)
        return self.reshape([self._layout.size])._argextreme[op](0, False)

    def _argextreme[
        op: Int
    ](self, dim: Int, keepdim: Bool) raises -> TypedTensor[DType.int32]:
        if not self._layout.shape:
            raise Error(
                "index reduction requires an axis of a nonscalar tensor"
            )
        var lines = _AxisLines(self._layout.shape, dim, self._layout.size)
        var plan = _Reduction(self._layout.shape, [dim], keepdim)
        var indices = List[Int32](length=plan.size, fill=Int32.MIN)
        if lines.length > 0:
            var data = self.values()
            for line in range(lines.count):
                var start = lines.start(line)
                var best = data[start]
                var index = 0
                for i in range(1, lines.length):
                    var value = data[start + i * lines.stride]
                    if _ordered_before[op=op](value, best):
                        best = value
                        index = i
                indices[line] = Int32(index if best == best else lines.length)
        return TypedTensor[DType.int32](
            indices^, plan.shape.copy(), device=self._buffer.device
        )

    def argmax(
        self, axis: Optional[Int] = None, *, keepdim: Bool = False
    ) raises -> TypedTensor[DType.int32]:
        return self._argextreme[_MAX_REDUCE](axis, keepdim)

    def argmin(
        self, axis: Optional[Int] = None, *, keepdim: Bool = False
    ) raises -> TypedTensor[DType.int32]:
        return self._argextreme[_MIN_REDUCE](axis, keepdim)

    def sort(
        self, dim: Int = -1, *, descending: Bool = False
    ) raises -> Tuple[Self, TypedTensor[DType.int32]]:
        if not self._layout.shape:
            raise Error("sort requires a nonscalar tensor")
        var lines = _AxisLines(self._layout.shape, dim, self._layout.size)
        var input = self.values()
        var sorted_values = input.copy()
        var sorted_indices = List[Int32](length=len(input), fill=0)
        for line in range(lines.count):
            var start = lines.start(line)
            var indices = _sort_line(
                input, start, lines.stride, lines.length, descending
            )
            for i in range(lines.length):
                sorted_values[start + i * lines.stride] = input[
                    start + indices[i] * lines.stride
                ]
                sorted_indices[start + i * lines.stride] = Int32(indices[i])
        return (
            Self(sorted_values^, self.shape(), device=self._buffer.device),
            TypedTensor[DType.int32](
                sorted_indices^, self.shape(), device=self._buffer.device
            ),
        )

    def argsort(
        self, dim: Int = -1, *, descending: Bool = False
    ) raises -> TypedTensor[DType.int32]:
        return self.sort(dim, descending=descending)[1].copy()

    def topk(
        self,
        k: Int,
        dim: Int = -1,
        *,
        largest: Bool = True,
        sorted_: Bool = True,
    ) raises -> Tuple[Self, TypedTensor[DType.int32]]:
        if not sorted_:
            raise Error("topk with sorted_=False is not supported")
        if not self._layout.shape:
            raise Error("topk requires a nonscalar tensor")
        var lines = _AxisLines(self._layout.shape, dim, self._layout.size)
        if k < 0 or k > lines.length:
            raise Error("topk count is outside axis length")
        var cuts = List[Slice](length=lines.axis + 1, fill=Slice())
        cuts[lines.axis] = Slice(stop=k)
        var ordered = self.sort(dim, descending=largest)
        return (ordered[0].slice(cuts), ordered[1].slice(cuts))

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
