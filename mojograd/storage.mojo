"""Typed buffer allocation and dense FP32 kernels."""

from max.gpu import global_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from std.math import ceildiv, sqrt
from std.memory import ArcPointer
from std.sys import has_accelerator

comptime ADD = 1
comptime SUB = 2
comptime MUL = 3
comptime MAT = 4
comptime RELU = 5
comptime RELU_BACK = 6
comptime AXPBY = 7
comptime DIV_SQRT = 8
comptime INV_NORM = 9
comptime SUM_CHUNK = 10
comptime MAT_AT = 11  # A transpose times B
comptime MAT_BT = 12  # A times B transpose
comptime SCALE = 13
comptime _BLOCK = 128


struct GPU(Copyable):
    """A shared execution stream. Use one instance for tensors in a graph."""

    var _ctx: ArcPointer[DeviceContext]

    def __init__(out self) raises:
        comptime if has_accelerator():
            self._ctx = ArcPointer(DeviceContext())
        else:
            raise Error("Mojo could not detect a GPU")


@fieldwise_init
struct _Allocation[dtype: DType]:
    var host: List[Scalar[Self.dtype]]
    var device: Optional[ArcPointer[DeviceBuffer[Self.dtype]]]


struct _Buffer[dtype: DType](Copyable):
    """Shared allocation of typed elements, with independent device placement.
    """

    var size: Int
    var device: Optional[GPU]
    var _allocation: ArcPointer[_Allocation[Self.dtype]]

    def __init__(out self, var data: List[Scalar[Self.dtype]]):
        self.size = len(data)
        self.device = None
        self._allocation = ArcPointer(_Allocation[Self.dtype](data^, None))

    def __init__(out self, device: GPU, size: Int) raises:
        if size < 0:
            raise Error("buffer size must be nonnegative")
        self.size = size
        self.device = device.copy()
        # Keep the stream and shared identity even when no bytes are needed.
        var allocation: Optional[ArcPointer[DeviceBuffer[Self.dtype]]] = None
        if size > 0:
            allocation = ArcPointer(
                device._ctx[].enqueue_create_buffer[Self.dtype](size)
            )
        self._allocation = ArcPointer(_Allocation[Self.dtype]([], allocation^))

    def resident(self) raises -> ArcPointer[DeviceBuffer[Self.dtype]]:
        if case .Some(allocation) = self._allocation[].device:
            return allocation.copy()
        raise Error("expected a nonempty GPU buffer")

    @staticmethod
    def upload(device: GPU, data: List[Scalar[Self.dtype]]) raises -> Self:
        var result = Self(device, len(data))
        if data:
            ref ctx = device._ctx[]
            var staging = ctx.enqueue_create_host_buffer[Self.dtype](len(data))
            for i in range(len(data)):
                staging[i] = data[i]
            ctx.enqueue_copy(result.resident()[], staging)
        return result^

    def read(self) raises -> List[Scalar[Self.dtype]]:
        if self.size == 0:
            return []
        if case .Some(device) = self.device:
            ref ctx = device._ctx[]
            var staging = ctx.enqueue_create_host_buffer[Self.dtype](self.size)
            ctx.enqueue_copy(staging, self.resident()[])
            ctx.synchronize()
            var data = List[Scalar[Self.dtype]](capacity=self.size)
            for i in range(self.size):
                data.append(staging[i])
            return data^
        return self._allocation[].host.copy()

    def write_element(self, index: Int, value: Scalar[Self.dtype]) raises:
        if index < 0 or index >= self.size:
            raise Error("element index is outside storage")
        comptime if has_accelerator():
            if case .Some(device) = self.device:
                comptime kernel = _write_element_kernel[Self.dtype]
                device._ctx[].enqueue_function[kernel](
                    self.resident()[],
                    Int64(index),
                    value,
                    grid_dim=1,
                    block_dim=1,
                )
                return
        self._allocation[].host[index] = value

    def check_device[
        other_dtype: DType
    ](self, other: _Buffer[other_dtype]) raises:
        if Bool(self.device) != Bool(other.device):
            raise Error("tensors must use the same device")
        if case .Some(device) = self.device:
            if case .Some(other_device) = other.device:
                if Pointer(to=device._ctx[]) != Pointer(to=other_device._ctx[]):
                    raise Error("tensors must use the same GPU context")

    def shares_storage(self, other: Self) -> Bool:
        return Pointer(to=self._allocation[]) == Pointer(to=other._allocation[])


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
        shape[axis] = y if x == 1 else x
    return shape^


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


struct _Layout(Copyable):
    var shape: List[Int]
    var strides: List[Int]
    var offset: Int
    var size: Int
    var contiguous: Bool

    def __init__(out self, var shape: List[Int], size: Int, offset: Int = 0):
        var strides = List[Int](length=len(shape), fill=0)
        if size > 0:
            var stride = 1
            for axis in reversed(range(len(shape))):
                strides[axis] = stride
                stride *= shape[axis]
        self.shape = shape^
        self.strides = strides^
        self.offset = offset
        self.size = size
        self.contiguous = True

    def __init__(
        out self,
        var shape: List[Int],
        var strides: List[Int],
        offset: Int,
        capacity: Int,
    ) raises:
        if len(shape) != len(strides):
            raise Error("view requires one stride per axis")
        var size = _size(shape)
        if offset < 0 or offset > capacity or (size > 0 and offset == capacity):
            raise Error("view offset is outside storage")
        var available = capacity - offset - 1
        var contiguous = True
        var expected = 1
        for axis in reversed(range(len(shape))):
            var stride = strides[axis]
            if stride < 0:
                raise Error("view strides must be nonnegative")
            if size > 0:
                var extent = shape[axis] - 1
                if extent > 0:
                    if stride > available // extent:
                        raise Error("view exceeds storage")
                    available -= extent * stride
                    contiguous = contiguous and stride == expected
                expected *= shape[axis]
        self.shape = shape^
        self.strides = strides^
        self.offset = offset
        self.size = size
        self.contiguous = contiguous

    def metadata(self) -> List[Int64]:
        var pairs = List[Int64](capacity=2 * len(self.shape))
        for axis in range(len(self.shape)):
            pairs.append(Int64(self.shape[axis]))
            pairs.append(Int64(self.strides[axis]))
        return pairs^


def _position(
    i: Int, dims: ImmPointer[Int64, _], rank: Int, offset: Int
) -> Int:
    var index = i
    var position = offset
    for axis in reversed(range(rank)):
        var dim = Int(dims[unsafe_offset=2 * axis])
        position += index % dim * Int(dims[unsafe_offset=2 * axis + 1])
        index //= dim
    return position


def _gather_kernel(
    src: ImmPointer[Float32, ImmUntrackedOrigin],
    dims: ImmPointer[Int64, ImmUntrackedOrigin],
    dst: MutPointer[Float32, MutUntrackedOrigin],
    size: Int64,
    rank: Int64,
    offset: Int64,
):
    var i = global_idx.x
    if i < Int(size):
        dst[unsafe_offset=i] = src[
            unsafe_offset=_position(i, dims, Int(rank), Int(offset))
        ]


def _write_element_kernel[
    dtype: DType
](
    dst: MutPointer[Scalar[dtype], MutUntrackedOrigin],
    index: Int64,
    value: Scalar[dtype],
):
    dst[unsafe_offset=Int(index)] = value


def _evaluate[
    op: Int
](
    i: Int,
    a: ImmPointer[Float32, _],
    b: ImmPointer[Float32, _],
    n: Int,
    k: Int,
    m: Int,
    s: Float32,
    t: Float32,
) -> Float32:
    comptime if op == MAT or op == MAT_AT or op == MAT_BT:
        var row = i // n
        var col = i % n
        var total: Float32 = 0
        for j in range(k):
            var ai = j * m + row if op == MAT_AT else row * k + j
            var bi = col * k + j if op == MAT_BT else j * n + col
            total += a[unsafe_offset=ai] * b[unsafe_offset=bi]
        return total
    elif op == SUM_CHUNK:
        var total: Float32 = 0
        for j in range(i * _BLOCK, min((i + 1) * _BLOCK, n)):
            total += a[unsafe_offset=j]
        return total
    elif op == SCALE:
        return a[unsafe_offset=i] * s
    elif op == INV_NORM:
        return 1 / (sqrt(a[unsafe_offset=i]) + s)
    elif op == RELU:
        return max(a[unsafe_offset=i], 0)
    else:
        var x = a[unsafe_offset=i if n != 1 else 0]
        var y = b[unsafe_offset=i if k != 1 else 0]
        comptime if op == ADD:
            return x + y
        elif op == SUB:
            return x - y
        elif op == MUL:
            return x * y
        elif op == AXPBY:
            return s * x + t * y
        elif op == DIV_SQRT:
            return x / (sqrt(y) + s)
        else:
            comptime assert op == RELU_BACK
            return x if y > 0 else 0


def _kernel[
    op: Int
](
    a: ImmPointer[Float32, ImmUntrackedOrigin],
    b: ImmPointer[Float32, ImmUntrackedOrigin],
    dst: MutPointer[Float32, MutUntrackedOrigin],
    size: Int64,
    n: Int64,
    k: Int64,
    m: Int64,
    s: Float32,
    t: Float32,
):
    var i = global_idx.x
    if i < Int(size):
        dst[unsafe_offset=i] = _evaluate[op](
            i, a, b, Int(n), Int(k), Int(m), s, t
        )


def _remap[
    reduce: Bool
](
    i: Int,
    src: ImmPointer[Float32, _],
    dims: ImmPointer[Int64, _],
    rank: Int,
    repeats: Int,
) -> Float32:
    # dims stores aligned small and expanded shapes. Enumerate only coordinates
    # that contribute to this output, so each thread owns one gradient.
    var total: Float32 = 0
    for j in range(repeats):
        var coord = i
        var repeated = j
        var offset = 0
        var stride = 1
        for ax in reversed(range(rank)):
            var small = Int(dims[unsafe_offset=ax])
            var large = Int(dims[unsafe_offset=ax + rank])
            comptime if reduce:
                if small == 1:
                    offset += repeated % large * stride
                    repeated //= large
                else:
                    offset += coord % small * stride
                    coord //= small
                stride *= large
            else:
                if small != 1:
                    offset += coord % large * stride
                coord //= large
                stride *= small
        total += src[unsafe_offset=offset]
    return total


def _remap_kernel[
    reduce: Bool
](
    src: ImmPointer[Float32, ImmUntrackedOrigin],
    dims: ImmPointer[Int64, ImmUntrackedOrigin],
    dst: MutPointer[Float32, MutUntrackedOrigin],
    size: Int64,
    rank: Int64,
    repeats: Int64,
):
    var i = global_idx.x
    if i < Int(size):
        dst[unsafe_offset=i] = _remap[reduce](
            i, src, dims, Int(rank), Int(repeats)
        )


struct _Array(Copyable):
    var buffer: _Buffer[.float32]

    def __init__(out self, var data: List[Float32]):
        self.buffer = _Buffer[.float32](data^)

    def __init__(out self, device: GPU, size: Int) raises:
        self.buffer = _Buffer[.float32](device, size)

    @staticmethod
    def upload(device: GPU, data: List[Float32]) raises -> Self:
        return Self(_Buffer[.float32].upload(device, data))

    def __init__(out self, var buffer: _Buffer[.float32]):
        self.buffer = buffer^

    def size(self) -> Int:
        return self.buffer.size

    def read(self) raises -> List[Float32]:
        return self.buffer.read()

    def dense(self, layout: _Layout) raises -> Self:
        if (
            layout.contiguous
            and layout.offset == 0
            and layout.size == self.size()
        ):
            return self.copy()
        if layout.size == 0:
            return self.filled(0, 0)

        var dims = layout.metadata()
        var rank = len(layout.shape)
        comptime if has_accelerator():
            if case .Some(device) = self.buffer.device:
                ref ctx = device._ctx[]
                # Supply a valid metadata pointer for rank-zero offset views.
                if not dims:
                    dims.append(0)
                var metadata = _Buffer[.int64].upload(device, dims)
                var result = Self(device, layout.size)
                ctx.enqueue_function[_gather_kernel](
                    self.buffer.resident()[],
                    metadata.resident()[],
                    result.buffer.resident()[],
                    Int64(layout.size),
                    Int64(rank),
                    Int64(layout.offset),
                    grid_dim=ceildiv(layout.size, _BLOCK),
                    block_dim=_BLOCK,
                )
                return result^
        ref data = self.buffer._allocation[].host
        var values = List[Float32](capacity=layout.size)
        for i in range(layout.size):
            values.append(
                data[_position(i, dims.unsafe_ptr(), rank, layout.offset)]
            )
        return Self(values^)

    def write_element(self, layout: _Layout, index: Int, value: Float32) raises:
        if index < 0 or index >= layout.size:
            raise Error("element index is outside view")
        var dims = layout.metadata()
        self.buffer.write_element(
            _position(
                index, dims.unsafe_ptr(), len(layout.shape), layout.offset
            ),
            value,
        )

    def check_device(self, other: Self) raises:
        self.buffer.check_device(other.buffer)

    def filled(self, size: Int, value: Float32) raises -> Self:
        if case .Some(device) = self.buffer.device:
            var result = Self(device, size)
            if size > 0:
                result.buffer.resident()[].enqueue_fill(value)
            return result^
        return Self(List[Float32](length=size, fill=value))

    def _run[
        op: Int
    ](
        self,
        b: Self,
        size: Int,
        n: Int,
        k: Int,
        m: Int = 0,
        s: Float32 = 1,
        t: Float32 = 1,
    ) raises -> Self:
        self.check_device(b)
        if size == 0:
            return self.filled(0, 0)
        comptime if has_accelerator():
            if case .Some(device) = self.buffer.device:
                var result = Self(device, size)
                comptime kernel = _kernel[op]
                device._ctx[].enqueue_function[kernel](
                    self.buffer.resident()[],
                    b.buffer.resident()[],
                    result.buffer.resident()[],
                    Int64(size),
                    Int64(n),
                    Int64(k),
                    Int64(m),
                    s,
                    t,
                    grid_dim=ceildiv(size, _BLOCK),
                    block_dim=_BLOCK,
                )
                return result^
        var result = List[Float32](capacity=size)
        for i in range(size):
            result.append(
                _evaluate[op](
                    i,
                    self.buffer._allocation[].host.unsafe_ptr(),
                    b.buffer._allocation[].host.unsafe_ptr(),
                    n,
                    k,
                    m,
                    s,
                    t,
                )
            )
        return Self(result^)

    def matmul[
        op: Int
    ](self, b: Self, rows: Int, inner: Int, cols: Int) raises -> Self:
        comptime assert op == MAT or op == MAT_AT or op == MAT_BT
        if cols > 0 and rows > Int.MAX // cols:
            raise Error("matmul result size exceeds Int")
        if inner == 0:
            self.check_device(b)
            return self.filled(rows * cols, 0)
        return self._run[op](b, rows * cols, cols, inner, rows)

    def binary[
        op: Int
    ](self, b: Self, s: Float32 = 1, t: Float32 = 1) raises -> Self:
        var size = 0 if self.size() == 0 or b.size() == 0 else max(
            self.size(), b.size()
        )
        return self._run[op](b, size, self.size(), b.size(), s=s, t=t)

    def scale(self, value: Float32) raises -> Self:
        return self.binary[SCALE](self, value)

    def total(self) raises -> Self:
        if self.size() == 0:
            return self.filled(1, 0)
        var x = self.copy()
        while x.size() > 1:
            x = x._run[SUM_CHUNK](x, ceildiv(x.size(), _BLOCK), x.size(), 0)
        return x^

    def remap[
        reduce: Bool
    ](self, small: List[Int], large: List[Int], size: Int) raises -> Self:
        if size == self.size():
            return self.copy()
        if size == 0 or self.size() == 0:
            return self.filled(size, 0)
        comptime if reduce:
            if size == 1:
                return self.total()
        var rank = len(large)
        var dims = List[Int64](length=2 * rank, fill=1)
        for i in range(len(small)):
            dims[rank - len(small) + i] = Int64(small[i])
        for i in range(rank):
            dims[rank + i] = Int64(large[i])
        var repeats = self.size() // size if reduce else 1
        comptime if has_accelerator():
            if case .Some(device) = self.buffer.device:
                ref ctx = device._ctx[]
                var metadata = _Buffer[.int64].upload(device, dims)
                var result = Self(device, size)
                comptime kernel = _remap_kernel[reduce]
                ctx.enqueue_function[kernel](
                    self.buffer.resident()[],
                    metadata.resident()[],
                    result.buffer.resident()[],
                    Int64(size),
                    Int64(rank),
                    Int64(repeats),
                    grid_dim=ceildiv(size, _BLOCK),
                    block_dim=_BLOCK,
                )
                return result^
        var data = List[Float32](capacity=size)
        for i in range(size):
            data.append(
                _remap[reduce](
                    i,
                    self.buffer._allocation[].host.unsafe_ptr(),
                    dims.unsafe_ptr(),
                    rank,
                    repeats,
                )
            )
        return Self(data^)
