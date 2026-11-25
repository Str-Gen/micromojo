"""Dense FP32 storage and numerical kernels shared by tensors and optimizers."""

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
struct _Resident:
    var device: GPU
    var buf: DeviceBuffer[.float32]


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
    var size: Int
    var host: List[Float32]
    var gpu: Optional[ArcPointer[_Resident]]

    def __init__(out self, var data: List[Float32]):
        self.size = len(data)
        self.host = data^
        self.gpu = None

    def __init__(out self, device: GPU, size: Int) raises:
        self.size = size
        self.host = []
        self.gpu = ArcPointer(
            _Resident(
                device.copy(),
                device._ctx[].enqueue_create_buffer[.float32](size),
            )
        )

    def resident(self) raises -> ArcPointer[_Resident]:
        if case .Some(handle) = self.gpu:
            return handle.copy()
        raise Error("expected a GPU buffer")

    @staticmethod
    def upload(device: GPU, data: List[Float32]) raises -> Self:
        var result = Self(device, len(data))
        var staging = device._ctx[].enqueue_create_host_buffer[.float32](
            len(data)
        )
        for i in range(len(data)):
            staging[i] = data[i]
        device._ctx[].enqueue_copy(result.resident()[].buf, staging)
        return result^

    def read(self) raises -> List[Float32]:
        if case .Some(handle) = self.gpu:
            ref ctx = handle[].device._ctx[]
            var staging = ctx.enqueue_create_host_buffer[.float32](self.size)
            ctx.enqueue_copy(staging, handle[].buf)
            ctx.synchronize()
            var data = List[Float32](capacity=self.size)
            for i in range(self.size):
                data.append(staging[i])
            return data^
        return self.host.copy()

    def check_device(self, b: Self) raises:
        if Bool(self.gpu) != Bool(b.gpu):
            raise Error("tensors must use the same device")
        if case .Some(handle) = self.gpu:
            var other = b.resident()
            if Pointer(to=handle[].device._ctx[]) != Pointer(
                to=other[].device._ctx[]
            ):
                raise Error("tensors must use the same GPU context")

    def filled(self, size: Int, value: Float32) raises -> Self:
        comptime if has_accelerator():
            if case .Some(handle) = self.gpu:
                var outbuf = Self(handle[].device, size)
                outbuf.resident()[].buf.enqueue_fill(value)
                return outbuf^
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
        comptime if has_accelerator():
            if case .Some(handle) = self.gpu:
                ref resident = handle[]
                var result = Self(resident.device, size)
                resident.device._ctx[].enqueue_function[_kernel[op]](
                    resident.buf,
                    b.resident()[].buf,
                    result.resident()[].buf,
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
                    self.host.unsafe_ptr(),
                    b.host.unsafe_ptr(),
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
        if rows > Int.MAX // cols:
            raise Error("matmul result size exceeds Int")
        return self._run[op](b, rows * cols, cols, inner, rows)

    def binary[
        op: Int
    ](self, b: Self, s: Float32 = 1, t: Float32 = 1) raises -> Self:
        return self._run[op](
            b, max(self.size, b.size), self.size, b.size, s=s, t=t
        )

    def scale(self, value: Float32) raises -> Self:
        return self.binary[SCALE](self, value)

    def total(self) raises -> Self:
        var x = self.copy()
        while x.size > 1:
            x = x._run[SUM_CHUNK](x, ceildiv(x.size, _BLOCK), x.size, 0)
        return x^

    def remap[
        reduce: Bool
    ](self, small: List[Int], large: List[Int], size: Int) raises -> Self:
        if size == self.size:
            return self.copy()
        comptime if reduce:
            if size == 1:
                return self.total()
        var rank = len(large)
        var dims = List[Int64](length=2 * rank, fill=1)
        for i in range(len(small)):
            dims[rank - len(small) + i] = Int64(small[i])
        for i in range(rank):
            dims[rank + i] = Int64(large[i])
        var repeats = self.size // size if reduce else 1
        comptime if has_accelerator():
            if case .Some(handle) = self.gpu:
                ref resident = handle[]
                ref ctx = resident.device._ctx[]
                var metadata = ctx.enqueue_create_buffer[.int64](len(dims))
                var staging = ctx.enqueue_create_host_buffer[.int64](len(dims))
                for i in range(len(dims)):
                    staging[i] = dims[i]
                ctx.enqueue_copy(metadata, staging)
                var result = Self(resident.device, size)
                ctx.enqueue_function[_remap_kernel[reduce]](
                    resident.buf,
                    metadata,
                    result.resident()[].buf,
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
                    i, self.host.unsafe_ptr(), dims.unsafe_ptr(), rank, repeats
                )
            )
        return Self(data^)
