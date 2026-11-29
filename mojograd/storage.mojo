"""Typed buffer allocation and dense FP32 kernels."""

from max.gpu import global_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from max.gpu.host.info import get_gpu_target
from std.math import ceildiv, sqrt
from std.memory import ArcPointer
from std.sys import has_accelerator, size_of

from max.algorithm import sync_parallelize
from std.sys import num_logical_cores, simd_width_of

from ._gemm import cpu_gemm, gpu_gemm
from .layout import _Layout, _layout_position
from .pointwise import _float_unary, RECIPROCAL, LOG2, SIGMOID, TANH
from .reduction import (
    _ADD_REDUCE,
    _AxisLines,
    _line_start,
    _fold_identity,
    _reduce_group,
    _reduction_dims,
)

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
comptime EQUAL = 26
comptime MASK_EQUAL = 27
comptime LARS_RATIO = 40
comptime LAMB_RATIO = 41
comptime _BLOCK = 128
# CPU matmuls below this many multiply-adds use the sequential-K loop.
comptime _CPU_GEMM_MIN_WORK = 1 << 18
# Below this many elements a CPU loop stays on the calling thread.
comptime _PARALLEL_GRAIN = 1 << 14


def _host_copy[
    dtype: DType
](source: List[Scalar[dtype]]) -> List[Scalar[dtype]]:
    """Parallel copy of a host buffer."""
    var size = len(source)
    var result = List[Scalar[dtype]](unsafe_uninit_length=size)
    var src = source.unsafe_ptr()
    var dst = result.unsafe_ptr()

    def element(i: Int) {imm}:
        dst[unsafe_offset=i] = src[unsafe_offset=i]

    _parallel_for(size, element)
    return result^


def _host_fill[
    dtype: DType
](size: Int, value: Scalar[dtype]) -> List[Scalar[dtype]]:
    """Parallel constant fill, so worker threads first-touch their pages."""
    var result = List[Scalar[dtype]](unsafe_uninit_length=size)
    var dst = result.unsafe_ptr()

    def element(i: Int) {imm}:
        dst[unsafe_offset=i] = value

    _parallel_for(size, element)
    return result^


def _cpu_chunks(size: Int, cost: Int = 1) -> Int:
    """Number of parallel work items for `size` iterations of `cost` work."""
    var work = size * max(cost, 1)
    if size < 2 or work < 2 * _PARALLEL_GRAIN:
        return 1
    return min(num_logical_cores() * 4, size, ceildiv(work, _PARALLEL_GRAIN))


comptime _SIMD_WIDTH = simd_width_of[DType.float32]()


def _simd_op[op: Int]() -> Bool:
    return (
        op == ADD
        or op == SUB
        or op == MUL
        or op == SCALE
        or op == RELU
        or op == RELU_BACK
        or op == AXPBY
        or op == DIV_SQRT
    )


@inline(.always)
def _simd_evaluate[
    op: Int, w: Int
](x: SIMD[DType.float32, w], y: SIMD[DType.float32, w], s: Float32, t: Float32) -> SIMD[
    DType.float32, w
]:
    # Mirrors `_evaluate` exactly, including NaN and signed-zero handling.
    comptime if op == ADD:
        return x + y
    elif op == SUB:
        return x - y
    elif op == MUL:
        return x * y
    elif op == SCALE:
        return x * s
    elif op == RELU:
        return x.gt(0).select(x, 0)
    elif op == RELU_BACK:
        return y.gt(0).select(x, 0)
    elif op == AXPBY:
        return s * x + t * y
    else:
        comptime assert op == DIV_SQRT
        return x / (sqrt(y) + s)


def _simd_elementwise[
    op: Int
](
    a: ImmPointer[Float32, _],
    b: ImmPointer[Float32, _],
    dst: MutPointer[Float32, _],
    size: Int,
    n: Int,
    k: Int,
    s: Float32,
    t: Float32,
):
    """Vectorized, parallel `_evaluate[op]` for full-size or scalar operands."""
    comptime W = _SIMD_WIDTH
    var a_scalar = n == 1
    var b_scalar = k == 1
    var chunks = _cpu_chunks(size)
    var chunk = ceildiv(ceildiv(size, chunks), W) * W

    def work(c: Int) {imm}:
        var start = c * chunk
        var stop = min(start + chunk, size)
        var i = start
        while i + W <= stop:
            var x = SIMD[DType.float32, W](
                a[unsafe_offset=0]
            ) if a_scalar else a.unsafe_offset(i).unsafe_load[width=W]()
            var y = SIMD[DType.float32, W](
                b[unsafe_offset=0]
            ) if b_scalar else b.unsafe_offset(i).unsafe_load[width=W]()
            dst.unsafe_offset(i).unsafe_store(_simd_evaluate[op, W](x, y, s, t))
            i += W
        while i < stop:
            var x = a[unsafe_offset=0 if a_scalar else i]
            var y = b[unsafe_offset=0 if b_scalar else i]
            dst[unsafe_offset=i] = _simd_evaluate[op, 1](x, y, s, t)
            i += 1

    sync_parallelize(work, ceildiv(size, chunk))


def _parallel_for[F: def(Int) -> None](size: Int, f: F, cost: Int = 1):
    """Run `f(i)` for every `i` in `[0, size)` across the CPU worker pool.

    Iterations must be independent. Small loops stay on the calling thread.
    """
    var chunks = _cpu_chunks(size, cost)
    if chunks == 1:
        for i in range(size):
            f(i)
        return
    var chunk = ceildiv(size, chunks)

    def work(c: Int) {imm}:
        for i in range(c * chunk, min((c + 1) * chunk, size)):
            f(i)

    sync_parallelize(work, chunks)


@fieldwise_init
struct GPUExecutionStats(Copyable):
    """Per-stream enqueues and bytes owned by live mojograd GPU allocations."""

    var kernel_launches: Int
    var host_to_device: Int
    var device_to_host: Int
    var device_to_device: Int
    var fills: Int
    var live_bytes: Int
    var peak_live_bytes: Int

    @staticmethod
    def _starting_at(live_bytes: Int) -> Self:
        return Self(0, 0, 0, 0, 0, live_bytes, live_bytes)


struct GPU(Copyable):
    """A shared execution stream on a process-visible GPU ordinal."""

    var _ctx: ArcPointer[type_of(DeviceContext())]
    var _stats: ArcPointer[GPUExecutionStats]
    var _ordinal: Int

    def __init__(out self, ordinal: Int = 0) raises:
        if ordinal < 0:
            raise Error("GPU ordinal must be nonnegative")
        comptime if has_accelerator():
            self._ctx = ArcPointer(DeviceContext(ordinal))
            self._stats = ArcPointer(GPUExecutionStats._starting_at(0))
            self._ordinal = ordinal
        else:
            raise Error("Mojo could not detect a GPU")

    def ordinal(self) -> Int:
        return self._ordinal

    def api(self) -> String:
        """Return the backend API reported by MAX for this GPU context."""
        return self._ctx[].api()

    def name(self) -> String:
        """Return the GPU model reported by the backend."""
        return self._ctx[].name()

    def is_same_stream(self, other: Self) -> Bool:
        return Pointer(to=self._ctx[]) == Pointer(to=other._ctx[])

    def synchronize(self) raises:
        self._ctx[].synchronize()

    def execution_stats(self) -> GPUExecutionStats:
        return self._stats[].copy()

    def reset_execution_stats(self):
        self._stats[] = GPUExecutionStats._starting_at(self._stats[].live_bytes)


def _same_device(left: Optional[GPU], right: Optional[GPU]) -> Bool:
    if Bool(left) != Bool(right):
        return False
    if case .Some(device) = left:
        if case .Some(other) = right:
            return device.is_same_stream(other)
    return True


def _check_device(left: Optional[GPU], right: Optional[GPU]) raises:
    if not _same_device(left, right):
        if Bool(left) and Bool(right):
            raise Error("tensors must use the same GPU context")
        raise Error("tensors must use the same device")


@fieldwise_init
struct _Allocation[dtype: DType]:
    var host: List[Scalar[Self.dtype]]
    var device: Optional[ArcPointer[DeviceBuffer[Self.dtype]]]
    var stats: Optional[ArcPointer[GPUExecutionStats]]
    var bytes: Int

    def __deinit__(deinit self):
        if case .Some(stats) = self.stats:
            stats[].live_bytes -= self.bytes


struct _Buffer[dtype: DType](Copyable):
    """Shared allocation of typed elements, with independent device placement.
    """

    # Metal cannot lower an FP64 kernel argument. Keep these CPU paths
    # available when the same binary also contains Metal kernels.
    comptime _gpu_supported = (
        Self.dtype != DType.float64 or not get_gpu_target().is_apple_gpu()
    )

    var size: Int
    var device: Optional[GPU]
    var _allocation: ArcPointer[_Allocation[Self.dtype]]

    @staticmethod
    def _check_gpu_dtype(on_gpu: Bool) raises:
        comptime if not Self._gpu_supported:
            if on_gpu:
                raise Error("Metal does not support float64 GPU tensors")

    def __init__(out self, var data: List[Scalar[Self.dtype]]):
        self.size = len(data)
        self.device = None
        self._allocation = ArcPointer(
            _Allocation[Self.dtype](data^, None, None, 0)
        )

    def __init__(out self, device: GPU, size: Int) raises:
        Self._check_gpu_dtype(True)
        if size < 0:
            raise Error("buffer size must be nonnegative")
        comptime element_bytes = size_of[Scalar[Self.dtype]]()
        if size > Int.MAX // element_bytes:
            raise Error("device buffer byte size exceeds Int")
        self.size = size
        self.device = device.copy()
        # Keep the stream and shared identity even when no bytes are needed.
        var allocation: Optional[ArcPointer[DeviceBuffer[Self.dtype]]] = None
        if size > 0:
            allocation = ArcPointer(
                device._ctx[].enqueue_create_buffer[Self.dtype](size)
            )
        var bytes = size * element_bytes
        ref stats = device._stats[]
        stats.live_bytes += bytes
        stats.peak_live_bytes = max(stats.peak_live_bytes, stats.live_bytes)
        self._allocation = ArcPointer(
            _Allocation[Self.dtype](
                [], allocation^, device._stats.copy(), bytes
            )
        )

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
            device._stats[].host_to_device += 1
        return result^

    def from_host(self, var data: List[Scalar[Self.dtype]]) raises -> Self:
        if case .Some(device) = self.device:
            return Self.upload(device, data)
        return Self(data^)

    def transfer(self, layout: _Layout, device: Optional[GPU]) raises -> Self:
        # read() waits for the producer and its download before we enqueue
        # the upload on a different stream. Each buffer uses its own context.
        var data = self.dense(layout).read()
        if case .Some(gpu) = device:
            return Self.upload(gpu, data)
        return Self(data^)

    def copy_from(self, source: Self) raises:
        self.check_device(source)
        if self.size != source.size:
            raise Error("buffer copy requires equal sizes")
        if self.size == 0 or self.shares_storage(source):
            return
        if case .Some(device) = self.device:
            device._ctx[].enqueue_copy(self.resident()[], source.resident()[])
            device._stats[].device_to_device += 1
        else:
            self._allocation[].host = _host_copy(source._allocation[].host)

    def write_positions(
        self, positions: List[Int], values: List[Scalar[Self.dtype]]
    ) raises:
        # The caller snapshots the RHS and validates addresses before writing.
        if case .Some(device) = self.device:
            if self.size == 0:
                return
            var data = self.read()
            for i in range(len(positions)):
                if positions[i] >= 0:
                    data[positions[i]] = values[i]
            ref ctx = device._ctx[]
            var staging = ctx.enqueue_create_host_buffer[Self.dtype](self.size)
            for i in range(self.size):
                staging[i] = data[i]
            ctx.enqueue_copy(self.resident()[], staging)
            device._stats[].host_to_device += 1
            return
        for i in range(len(positions)):
            if positions[i] >= 0:
                self._allocation[].host[positions[i]] = values[i]

    def read(self) raises -> List[Scalar[Self.dtype]]:
        if self.size == 0:
            return []
        if case .Some(device) = self.device:
            ref ctx = device._ctx[]
            var staging = ctx.enqueue_create_host_buffer[Self.dtype](self.size)
            ctx.enqueue_copy(staging, self.resident()[])
            device._stats[].device_to_host += 1
            ctx.synchronize()
            var data = List[Scalar[Self.dtype]](capacity=self.size)
            for i in range(self.size):
                data.append(staging[i])
            return data^
        return _host_copy(self._allocation[].host)

    def take(
        self, positions: List[Int], fill: Scalar[Self.dtype]
    ) raises -> Self:
        var count = len(positions)
        if count == 0 or self.size == 0:
            return self.from_host(
                List[Scalar[Self.dtype]](length=count, fill=fill)
            )
        comptime if has_accelerator() and Self._gpu_supported:
            if case .Some(device) = self.device:
                var indices = _upload_positions(device, positions)
                var result = Self(device, count)
                comptime kernel = _take_kernel[Self.dtype]
                device._ctx[].enqueue_function[kernel](
                    self.resident()[],
                    indices.resident()[],
                    result.resident()[],
                    Int64(count),
                    fill,
                    grid_dim=ceildiv(count, _BLOCK),
                    block_dim=_BLOCK,
                )
                device._stats[].kernel_launches += 1
                return result^
        ref source = self._allocation[].host
        var values = List[Scalar[Self.dtype]](capacity=count)
        for position in positions:
            values.append(fill if position < 0 else source[position])
        return Self(values^)

    def dense(
        self,
        layout: _Layout,
        fill: Scalar[Self.dtype] = UInt8(0).cast[Self.dtype](),
        *,
        copy: Bool = False,
    ) raises -> Self:
        if (
            layout.contiguous()
            and layout.offset == 0
            and layout.size == self.size
        ):
            if not copy:
                return self.copy()
            if case .Some(device) = self.device:
                var result = Self(device, self.size)
                if self.size > 0:
                    device._ctx[].enqueue_copy(
                        result.resident()[], self.resident()[]
                    )
                    device._stats[].device_to_device += 1
                return result^
            return Self(_host_copy(self._allocation[].host))
        if layout.size == 0 or self.size == 0:
            if case .Some(device) = self.device:
                if layout.size == 0:
                    return Self(device, 0)
                comptime if Self.dtype == DType.bool:
                    # The generic DeviceBuffer fill does not lower for bool.
                    return Self.upload(
                        device,
                        List[Scalar[Self.dtype]](length=layout.size, fill=fill),
                    )
                else:
                    var result = Self(device, layout.size)
                    result.resident()[].enqueue_fill(fill)
                    device._stats[].fills += 1
                    return result^
            return Self(_host_fill(layout.size, fill))

        var length = len(layout.maps)
        comptime if has_accelerator() and Self._gpu_supported:
            if case .Some(device) = self.device:
                var maps = layout.maps.copy()
                if not maps:
                    maps.append(0)
                var metadata = _Buffer[.int64].upload(device, maps)
                var result = Self(device, layout.size)
                comptime kernel = _gather_kernel[Self.dtype]
                device._ctx[].enqueue_function[kernel](
                    self.resident()[],
                    metadata.resident()[],
                    result.resident()[],
                    Int64(layout.size),
                    Int64(length),
                    Int64(layout.offset),
                    fill,
                    grid_dim=ceildiv(layout.size, _BLOCK),
                    block_dim=_BLOCK,
                )
                device._stats[].kernel_launches += 1
                return result^
        var src = self._allocation[].host.unsafe_ptr()
        var values = List[Scalar[Self.dtype]](unsafe_uninit_length=layout.size)
        var out = values.unsafe_ptr()

        def gather(i: Int) {imm}:
            var position = layout.position(i)
            out[unsafe_offset=i] = (
                fill if position < 0 else src[unsafe_offset=position]
            )

        _parallel_for(layout.size, gather, len(layout.maps) + 1)
        _ = self
        return Self(values^)

    def write_view_element(
        self, layout: _Layout, index: Int, value: Scalar[Self.dtype]
    ) raises:
        if index < 0 or index >= layout.size:
            raise Error("element index is outside view")
        var position = layout.position(index)
        if position < 0:
            raise Error("cannot write to padding")
        self.write_element(position, value)

    def write_element(self, index: Int, value: Scalar[Self.dtype]) raises:
        if index < 0 or index >= self.size:
            raise Error("element index is outside storage")
        comptime if has_accelerator() and Self._gpu_supported:
            if case .Some(device) = self.device:
                comptime kernel = _write_element_kernel[Self.dtype]
                device._ctx[].enqueue_function[kernel](
                    self.resident()[],
                    Int64(index),
                    value,
                    grid_dim=1,
                    block_dim=1,
                )
                device._stats[].kernel_launches += 1
                return
        self._allocation[].host[index] = value

    def check_device[
        other_dtype: DType
    ](self, other: _Buffer[other_dtype]) raises:
        _check_device(self.device, other.device)

    def shares_storage(self, other: Self) -> Bool:
        return Pointer(to=self._allocation[]) == Pointer(to=other._allocation[])

    def gather_rows(self, rows: List[Int], width: Int) raises -> Self:
        """Copy whole `width`-element rows of a dense buffer, in `rows` order.

        Only the row indices cross the host/device boundary, so a GPU
        minibatch costs one small upload and one kernel.
        """
        var count = len(rows)
        var size = count * width
        for r in rows:
            if r < 0 or (r + 1) * width > self.size:
                raise Error("row index is outside the buffer")
        comptime if has_accelerator() and Self._gpu_supported:
            if case .Some(device) = self.device:
                var result = Self(device, size)
                if size > 0:
                    var indices = _upload_positions(device, rows)
                    comptime kernel = _gather_rows_kernel[Self.dtype]
                    device._ctx[].enqueue_function[kernel](
                        self.resident()[],
                        indices.resident()[],
                        result.resident()[],
                        Int64(size),
                        Int64(width),
                        grid_dim=ceildiv(size, _BLOCK),
                        block_dim=_BLOCK,
                    )
                    device._stats[].kernel_launches += 1
                return result^
        var src = self._allocation[].host.unsafe_ptr()
        var values = List[Scalar[Self.dtype]](unsafe_uninit_length=size)
        var dst = values.unsafe_ptr()
        var row_ptr = rows.unsafe_ptr()

        def copy_row(r: Int) {imm}:
            var base = row_ptr[unsafe_offset=r] * width
            for j in range(width):
                dst[unsafe_offset=r * width + j] = src[unsafe_offset=base + j]

        _parallel_for(count, copy_row, width)
        _ = self
        return Self(values^)

    def to_float32(self) raises -> _Buffer[.float32]:
        """Elementwise cast of a dense buffer without leaving its device."""
        comptime if Self.dtype == DType.float32:
            return rebind[_Buffer[.float32]](self).copy()
        else:
            comptime if has_accelerator() and Self._gpu_supported:
                if case .Some(device) = self.device:
                    var result = _Buffer[.float32](device, self.size)
                    if self.size > 0:
                        comptime kernel = _to_float32_kernel[Self.dtype]
                        device._ctx[].enqueue_function[kernel](
                            self.resident()[],
                            result.resident()[],
                            Int64(self.size),
                            grid_dim=ceildiv(self.size, _BLOCK),
                            block_dim=_BLOCK,
                        )
                        device._stats[].kernel_launches += 1
                    return result^
            var src = self._allocation[].host.unsafe_ptr()
            var values = List[Float32](unsafe_uninit_length=self.size)
            var dst = values.unsafe_ptr()

            def element(i: Int) {imm}:
                dst[unsafe_offset=i] = src[unsafe_offset=i].cast[DType.float32]()

            _parallel_for(self.size, element)
            _ = self
            return _Buffer[.float32](values^)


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


def _to_float32_kernel[
    dtype: DType
](
    src: ImmPointer[Scalar[dtype], ImmUntrackedOrigin],
    dst: MutPointer[Float32, MutUntrackedOrigin],
    size: Int64,
):
    var i = global_idx.x
    if i < Int(size):
        dst[unsafe_offset=i] = src[unsafe_offset=i].cast[DType.float32]()


def _gather_rows_kernel[
    dtype: DType
](
    src: ImmPointer[Scalar[dtype], ImmUntrackedOrigin],
    rows: ImmPointer[Int64, ImmUntrackedOrigin],
    dst: MutPointer[Scalar[dtype], MutUntrackedOrigin],
    size: Int64,
    row: Int64,
):
    var i = global_idx.x
    if i < Int(size):
        var width = Int(row)
        var source_row = Int(rows[unsafe_offset=i // width])
        dst[unsafe_offset=i] = src[unsafe_offset=source_row * width + i % width]


def _gather_kernel[
    dtype: DType
](
    src: ImmPointer[Scalar[dtype], ImmUntrackedOrigin],
    maps: ImmPointer[Int64, ImmUntrackedOrigin],
    dst: MutPointer[Scalar[dtype], MutUntrackedOrigin],
    size: Int64,
    length: Int64,
    offset: Int64,
    fill: Scalar[dtype],
):
    var i = global_idx.x
    if i < Int(size):
        var position = _layout_position(i, maps, Int(length), Int(offset))
        dst[unsafe_offset=i] = (
            fill if position < 0 else src[unsafe_offset=position]
        )


def _upload_positions(
    device: GPU, positions: List[Int]
) raises -> _Buffer[.int64]:
    var indices = List[Int64](capacity=len(positions))
    for position in positions:
        indices.append(Int64(position))
    return _Buffer[.int64].upload(device, indices)


def _take_kernel[
    dtype: DType
](
    src: ImmPointer[Scalar[dtype], ImmUntrackedOrigin],
    indices: ImmPointer[Int64, ImmUntrackedOrigin],
    dst: MutPointer[Scalar[dtype], MutUntrackedOrigin],
    size: Int64,
    fill: Scalar[dtype],
):
    var i = global_idx.x
    if i < Int(size):
        var position = Int(indices[unsafe_offset=i])
        dst[unsafe_offset=i] = (
            fill if position < 0 else src[unsafe_offset=position]
        )


def _take_adjoint_kernel(
    src: ImmPointer[Float32, ImmUntrackedOrigin],
    offsets: ImmPointer[Int64, ImmUntrackedOrigin],
    indices: ImmPointer[Int64, ImmUntrackedOrigin],
    dst: MutPointer[Float32, MutUntrackedOrigin],
    size: Int64,
):
    var i = global_idx.x
    if i < Int(size):
        var total: Float32 = 0
        for j in range(
            Int(offsets[unsafe_offset=i]), Int(offsets[unsafe_offset=i + 1])
        ):
            total += src[unsafe_offset=Int(indices[unsafe_offset=j])]
        dst[unsafe_offset=i] = total


def _pool_index(
    windows: ImmPointer[Float32, _],
    positions: ImmPointer[Int64, _],
    maximum: Float32,
    start: Int,
    first: Int,
    taps: Int,
    plane: Int,
) -> Int32:
    # tinygrad scores valid positions in descending order, so a maximum
    # selects the earliest spatial index. An unmatched tap contributes zero.
    var score = Int.MIN
    for tap in range(taps):
        if windows[unsafe_offset=start + tap] == maximum:
            var position = Int(positions[unsafe_offset=first + tap])
            if position >= 0:
                return Int32(position)
            score = max(score, Int(Int32.MIN))
        else:
            score = max(score, 0)
    return Int32(plane - score)


def _pool_indices_kernel(
    windows: ImmPointer[Float32, ImmUntrackedOrigin],
    maxima: ImmPointer[Float32, ImmUntrackedOrigin],
    positions: ImmPointer[Int64, ImmUntrackedOrigin],
    dst: MutPointer[Int32, MutUntrackedOrigin],
    count: Int64,
    plane_windows: Int64,
    taps: Int64,
    plane: Int64,
):
    var i = global_idx.x
    if i < Int(count):
        var start = i * Int(taps)
        dst[unsafe_offset=i] = _pool_index(
            windows,
            positions,
            maxima[unsafe_offset=i],
            start,
            start % Int(plane_windows),
            Int(taps),
            Int(plane),
        )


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
        var matrix_row = i // n
        var batch = matrix_row // m
        var row = matrix_row % m
        var col = i % n
        var a_offset = batch * m * k
        var b_offset = batch * k * n
        var total: Float32 = 0
        for j in range(k):
            var ai = j * m + row if op == MAT_AT else row * k + j
            var bi = col * k + j if op == MAT_BT else j * n + col
            total += (
                a[unsafe_offset=a_offset + ai] * b[unsafe_offset=b_offset + bi]
            )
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
        var x = a[unsafe_offset=i]
        return x if x > 0 else 0
    elif RECIPROCAL <= op <= LOG2 or op == SIGMOID or op == TANH:
        return _float_unary[op](a[unsafe_offset=i])
    else:
        var x = a[unsafe_offset=i if n != 1 else 0]
        var y = b[unsafe_offset=i if k != 1 else 0]
        comptime if op == ADD:
            return x + y
        elif op == SUB:
            return x - y
        elif op == MUL:
            return x * y
        elif op == EQUAL:
            return 1 if x == y else 0
        elif op == MASK_EQUAL:
            return y if x == s else 0
        elif op == AXPBY:
            return s * x + t * y
        elif op == LARS_RATIO or op == LAMB_RATIO:
            var weight_norm = sqrt(x)
            var update_norm = sqrt(y)
            if weight_norm > 0 and update_norm > 0:
                comptime if op == LARS_RATIO:
                    return s * weight_norm / (update_norm + t * weight_norm)
                else:
                    return weight_norm / update_norm
            return 1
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
    reduce: Bool, op: Int
](
    i: Int,
    src: ImmPointer[Float32, _],
    dims: ImmPointer[Int64, _],
    rank: Int,
    repeats: Int,
) -> Float32:
    comptime if reduce:
        return _reduce_group[op=op](i, src, dims, rank, repeats)
    else:
        var coord = i
        var offset = 0
        var stride = 1
        for axis in reversed(range(rank)):
            var small = Int(dims[unsafe_offset=axis])
            var large = Int(dims[unsafe_offset=axis + rank])
            if small != 1:
                offset += coord % large * stride
            coord //= large
            stride *= small
        return src[unsafe_offset=offset]


def _remap_kernel[
    reduce: Bool, op: Int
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
        dst[unsafe_offset=i] = _remap[reduce, op](
            i, src, dims, Int(rank), Int(repeats)
        )


def _scan_sum_line[
    reverse: Bool
](
    line: Int,
    src: ImmPointer[Float32, _],
    dst: MutPointer[Float32, _],
    length: Int,
    stride: Int,
):
    var start = _line_start(line, length, stride)
    var step = stride
    comptime if reverse:
        start += (length - 1) * stride
        step = -stride
    var total = src[unsafe_offset=start]
    dst[unsafe_offset=start] = total
    for i in range(1, length):
        var position = start + i * step
        total += src[unsafe_offset=position]
        dst[unsafe_offset=position] = total


def _scan_sum_kernel[
    reverse: Bool
](
    src: ImmPointer[Float32, ImmUntrackedOrigin],
    dst: MutPointer[Float32, MutUntrackedOrigin],
    count: Int64,
    length: Int64,
    stride: Int64,
):
    var line = global_idx.x
    if line < Int(count):
        _scan_sum_line[reverse](line, src, dst, Int(length), Int(stride))


comptime _KernelInput = ImmPointer[Float32, ImmUntrackedOrigin]
comptime _BinaryKernel = def(
    Int, _KernelInput, _KernelInput, Int, Int
) thin -> Float32


def _binary_custom_device[
    compute: _BinaryKernel
](
    lhs: _KernelInput,
    rhs: _KernelInput,
    dst: MutPointer[Float32, MutUntrackedOrigin],
    size: Int64,
    first: Int64,
    second: Int64,
):
    var index = global_idx.x
    if index < Int(size):
        dst[unsafe_offset=index] = compute(
            index, lhs, rhs, Int(first), Int(second)
        )


def _launch_binary_custom[
    compute: _BinaryKernel
](
    lhs: _Array, rhs: _Array, size: Int, parameters: Tuple[Int, Int]
) raises -> _Array:
    lhs.check_device(rhs)
    if size == 0:
        return lhs.filled(0, 0)
    if lhs.size() == 0 or rhs.size() == 0:
        raise Error("a nonempty custom launch requires nonempty inputs")
    comptime if has_accelerator():
        if case .Some(gpu) = lhs.buffer.device:
            var result = _Array(gpu, size)
            comptime kernel = _binary_custom_device[compute]
            gpu._ctx[].enqueue_function[kernel](
                lhs.buffer.resident()[],
                rhs.buffer.resident()[],
                result.buffer.resident()[],
                Int64(size),
                Int64(parameters[0]),
                Int64(parameters[1]),
                grid_dim=ceildiv(size, _BLOCK),
                block_dim=_BLOCK,
            )
            gpu._stats[].kernel_launches += 1
            return result^
    ref left = lhs.buffer._allocation[].host
    ref right = rhs.buffer._allocation[].host
    var left_ptr: _KernelInput = left.unsafe_ptr().unsafe_origin_cast[
        MutUntrackedOrigin
    ]()
    var right_ptr: _KernelInput = right.unsafe_ptr().unsafe_origin_cast[
        MutUntrackedOrigin
    ]()
    var values = List[Float32](capacity=size)
    for index in range(size):
        values.append(
            compute(index, left_ptr, right_ptr, parameters[0], parameters[1])
        )
    # The callback's untracked pointers are valid for these calls only.
    _ = left
    _ = right
    return _Array(values^)


@inline(.always)
def _adam_element(
    i: Int,
    w: MutPointer[Float32, _],
    m: MutPointer[Float32, _],
    v: MutPointer[Float32, _],
    g: ImmPointer[Float32, _],
    c1: Float32,
    c2: Float32,
    b1: Float32,
    b2: Float32,
    eps: Float32,
    wd: Float32,
    lr: Float32,
):
    # Same operation order as the unfused AXPBY / DIV_SQRT chain in optim.
    var grad = g[unsafe_offset=i]
    var weight = w[unsafe_offset=i]
    var first = b1 * m[unsafe_offset=i] + (1 - b1) * grad
    var second = b2 * v[unsafe_offset=i] + (1 - b2) * (grad * grad)
    var direction = (first * c1) / (sqrt(second * c2) + eps)
    direction = direction + wd * weight
    m[unsafe_offset=i] = first
    v[unsafe_offset=i] = second
    w[unsafe_offset=i] = weight + (-lr) * direction


def _adam_kernel(
    w: MutPointer[Float32, MutUntrackedOrigin],
    m: MutPointer[Float32, MutUntrackedOrigin],
    v: MutPointer[Float32, MutUntrackedOrigin],
    g: ImmPointer[Float32, ImmUntrackedOrigin],
    correction1: ImmPointer[Float32, ImmUntrackedOrigin],
    correction2: ImmPointer[Float32, ImmUntrackedOrigin],
    size: Int64,
    b1: Float32,
    b2: Float32,
    eps: Float32,
    wd: Float32,
    lr: Float32,
):
    var i = global_idx.x
    if i < Int(size):
        _adam_element(
            i,
            w,
            m,
            v,
            g,
            correction1[unsafe_offset=0],
            correction2[unsafe_offset=0],
            b1,
            b2,
            eps,
            wd,
            lr,
        )


def _adam_update(
    weight: _Array,
    first: _Array,
    second: _Array,
    grad: _Array,
    correction1: _Array,
    correction2: _Array,
    b1: Float32,
    b2: Float32,
    eps: Float32,
    weight_decay: Float32,
    lr: Float32,
) raises:
    """Fused in-place AdamW update of dense `weight`, `first` and `second`.

    The bias-correction reciprocals are one-element arrays on the same device.
    """
    weight.check_device(grad)
    weight.check_device(first)
    weight.check_device(second)
    weight.check_device(correction1)
    weight.check_device(correction2)
    var size = weight.size()
    if size == 0:
        return
    comptime if has_accelerator():
        if case .Some(device) = weight.buffer.device:
            device._ctx[].enqueue_function[_adam_kernel](
                weight.buffer.resident()[],
                first.buffer.resident()[],
                second.buffer.resident()[],
                grad.buffer.resident()[],
                correction1.buffer.resident()[],
                correction2.buffer.resident()[],
                Int64(size),
                b1,
                b2,
                eps,
                weight_decay,
                lr,
                grid_dim=ceildiv(size, _BLOCK),
                block_dim=_BLOCK,
            )
            device._stats[].kernel_launches += 1
            return
    var w = weight.buffer._allocation[].host.unsafe_ptr()
    var m = first.buffer._allocation[].host.unsafe_ptr()
    var v = second.buffer._allocation[].host.unsafe_ptr()
    var g = grad.buffer._allocation[].host.unsafe_ptr()
    var c1 = correction1.buffer._allocation[].host[0]
    var c2 = correction2.buffer._allocation[].host[0]

    def element(i: Int) {imm}:
        _adam_element(i, w, m, v, g, c1, c2, b1, b2, eps, weight_decay, lr)

    _parallel_for(size, element, 8)
    _ = weight
    _ = first
    _ = second
    _ = grad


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

    def dense(self, layout: _Layout, fill: Float32 = 0) raises -> Self:
        return Self(self.buffer.dense(layout, fill))

    def saved_from(self, source: Self) raises -> Self:
        # Gather and broadcast already allocate independent buffers.
        if not self.buffer.shares_storage(source.buffer):
            return self.copy()
        return Self(
            self.buffer.dense(_Layout([self.size()], self.size()), copy=True)
        )

    def write_element(self, layout: _Layout, index: Int, value: Float32) raises:
        self.buffer.write_view_element(layout, index, value)

    def check_device(self, other: Self) raises:
        self.buffer.check_device(other.buffer)

    def filled(self, size: Int, value: Float32) raises -> Self:
        if case .Some(device) = self.buffer.device:
            var result = Self(device, size)
            if size > 0:
                result.buffer.resident()[].enqueue_fill(value)
                device._stats[].fills += 1
            return result^
        return Self(_host_fill(size, value))

    def take_adjoint(self, size: Int, positions: List[Int]) raises -> Self:
        if size == 0 or not positions:
            return self.filled(size, 0)
        comptime if has_accelerator():
            if case .Some(device) = self.buffer.device:
                # Group incoming indices by destination in forward order.
                # Each GPU thread owns a sum, so repeated indices use no atomics.
                var offsets = List[Int](length=size, fill=0)
                for position in positions:
                    if position >= 0:
                        offsets[position] += 1
                var count = 0
                for i in range(size):
                    var length = offsets[i]
                    offsets[i] = count
                    count += length
                if count == 0:
                    return self.filled(size, 0)
                offsets.append(count)
                var ends = offsets.copy()
                var indices = List[Int](length=count, fill=0)
                for i in range(len(positions)):
                    var position = positions[i]
                    if position >= 0:
                        indices[ends[position]] = i
                        ends[position] += 1
                var gpu_offsets = _upload_positions(device, offsets)
                var gpu_indices = _upload_positions(device, indices)
                var result = Self(device, size)
                device._ctx[].enqueue_function[_take_adjoint_kernel](
                    self.buffer.resident()[],
                    gpu_offsets.resident()[],
                    gpu_indices.resident()[],
                    result.buffer.resident()[],
                    Int64(size),
                    grid_dim=ceildiv(size, _BLOCK),
                    block_dim=_BLOCK,
                )
                device._stats[].kernel_launches += 1
                return result^
        var update = List[Float32](length=size, fill=0)
        ref incoming = self.buffer._allocation[].host
        for i in range(len(positions)):
            var position = positions[i]
            if position >= 0:
                update[position] += incoming[i]
        return Self(update^)

    def pool_indices(
        self, maxima: Self, positions: List[Int], taps: Int, plane: Int
    ) raises -> _Buffer[.int32]:
        var count = maxima.size()
        comptime if has_accelerator():
            if case .Some(device) = self.buffer.device:
                var result = _Buffer[.int32](device, count)
                if count > 0:
                    var geometry = _upload_positions(device, positions)
                    device._ctx[].enqueue_function[_pool_indices_kernel](
                        self.buffer.resident()[],
                        maxima.buffer.resident()[],
                        geometry.resident()[],
                        result.resident()[],
                        Int64(count),
                        Int64(len(positions)),
                        Int64(taps),
                        Int64(plane),
                        grid_dim=ceildiv(count, _BLOCK),
                        block_dim=_BLOCK,
                    )
                    device._stats[].kernel_launches += 1
                return result^
        var geometry = List[Int64](capacity=len(positions))
        for position in positions:
            geometry.append(Int64(position))
        ref windows = self.buffer._allocation[].host
        ref max_values = maxima.buffer._allocation[].host
        var result = List[Int32](capacity=count)
        for i in range(count):
            var start = i * taps
            result.append(
                _pool_index(
                    windows.unsafe_ptr(),
                    geometry.unsafe_ptr(),
                    max_values[i],
                    start,
                    start % len(positions),
                    taps,
                    plane,
                )
            )
        return _Buffer[.int32](result^)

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
                device._stats[].kernel_launches += 1
                return result^
        var result = List[Float32](unsafe_uninit_length=size)
        var a_ptr = self.buffer._allocation[].host.unsafe_ptr()
        var b_ptr = b.buffer._allocation[].host.unsafe_ptr()
        var out = result.unsafe_ptr()
        comptime if _simd_op[op]():
            if (n == size or n == 1) and (k == size or k == 1):
                _simd_elementwise[op](a_ptr, b_ptr, out, size, n, k, s, t)
                _ = self
                _ = b
                return Self(result^)
        comptime cost = 64 if op == MAT or op == SUM_CHUNK else 1

        def element(i: Int) {imm}:
            out[unsafe_offset=i] = _evaluate[op](i, a_ptr, b_ptr, n, k, m, s, t)

        _parallel_for(size, element, cost)
        _ = self
        _ = b
        return Self(result^)

    def matmul[
        op: Int
    ](
        self, b: Self, rows: Int, inner: Int, cols: Int, batches: Int = 1
    ) raises -> Self:
        comptime assert op == MAT or op == MAT_AT or op == MAT_BT
        if batches == 0 or rows == 0 or cols == 0:
            self.check_device(b)
            return self.filled(0, 0)
        if rows > Int.MAX // cols or batches > Int.MAX // (rows * cols):
            raise Error("matmul result size exceeds Int")
        var size = batches * rows * cols
        self.check_device(b)
        if inner == 0:
            return self.filled(size, 0)
        comptime transpose_a = op == MAT_AT
        comptime transpose_b = op == MAT_BT
        comptime if has_accelerator():
            if case .Some(device) = self.buffer.device:
                var result = Self(device, size)
                gpu_gemm[transpose_a, transpose_b](
                    device._ctx[],
                    self.buffer.resident()[],
                    b.buffer.resident()[],
                    result.buffer.resident()[],
                    rows,
                    cols,
                    inner,
                    batches,
                )
                device._stats[].kernel_launches += 1
                return result^
        if batches * rows * cols * inner < _CPU_GEMM_MIN_WORK:
            # Small products: a sequential-K loop beats MAX's packing overhead
            # and keeps the per-element summation order of the reference path.
            return self._run[op](b, size, cols, inner, rows)
        var result = List[Float32](length=size, fill=0)
        cpu_gemm[transpose_a, transpose_b](
            self.buffer._allocation[].host.unsafe_ptr(),
            b.buffer._allocation[].host.unsafe_ptr(),
            result.unsafe_ptr(),
            rows,
            cols,
            inner,
            batches,
        )
        _ = self
        _ = b
        return Self(result^)

    def binary[
        op: Int
    ](self, b: Self, s: Float32 = 1, t: Float32 = 1) raises -> Self:
        var size = 0 if self.size() == 0 or b.size() == 0 else max(
            self.size(), b.size()
        )
        return self._run[op](b, size, self.size(), b.size(), s=s, t=t)

    def unary[op: Int](self) raises -> Self:
        return self.binary[op](self)

    def scale(self, value: Float32) raises -> Self:
        return self.binary[SCALE](self, value)

    def total(self) raises -> Self:
        if self.size() == 0:
            return self.filled(1, 0)
        var x = self.copy()
        while x.size() > 1:
            x = x._run[SUM_CHUNK](x, ceildiv(x.size(), _BLOCK), x.size(), 0)
        return x^

    def scan_sum[reverse: Bool = False](self, lines: _AxisLines) raises -> Self:
        if lines.count == 0 or lines.length == 1:
            return self.copy()
        comptime if has_accelerator():
            if case .Some(device) = self.buffer.device:
                var result = Self(device, self.size())
                comptime kernel = _scan_sum_kernel[reverse]
                device._ctx[].enqueue_function[kernel](
                    self.buffer.resident()[],
                    result.buffer.resident()[],
                    Int64(lines.count),
                    Int64(lines.length),
                    Int64(lines.stride),
                    grid_dim=ceildiv(lines.count, _BLOCK),
                    block_dim=_BLOCK,
                )
                device._stats[].kernel_launches += 1
                return result^
        var data = List[Float32](length=self.size(), fill=0)
        var src = self.buffer._allocation[].host.unsafe_ptr()
        var out = data.unsafe_ptr()
        var length = lines.length
        var stride = lines.stride

        def line(i: Int) {imm}:
            _scan_sum_line[reverse](i, src, out, length, stride)

        _parallel_for(lines.count, line, lines.length)
        _ = self
        return Self(data^)

    def remap[
        reduce: Bool, op: Int = _ADD_REDUCE
    ](self, small: List[Int], large: List[Int], size: Int) raises -> Self:
        if size == self.size():
            return self.copy()
        if size == 0 or self.size() == 0:
            comptime if reduce:
                return self.filled(size, _fold_identity[DType.float32, op]())
            else:
                return self.filled(size, 0)
        comptime if reduce and op == _ADD_REDUCE:
            if size == 1:
                return self.total()
        var rank = len(large)
        var dims = _reduction_dims(small, large)
        var repeats = self.size() // size if reduce else 1
        comptime if has_accelerator():
            if case .Some(device) = self.buffer.device:
                ref ctx = device._ctx[]
                var metadata = _Buffer[.int64].upload(device, dims)
                var result = Self(device, size)
                comptime kernel = _remap_kernel[reduce, op]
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
                device._stats[].kernel_launches += 1
                return result^
        var data = List[Float32](unsafe_uninit_length=size)
        var src = self.buffer._allocation[].host.unsafe_ptr()
        var dims_ptr = dims.unsafe_ptr()
        var out = data.unsafe_ptr()

        def element(i: Int) {imm}:
            out[unsafe_offset=i] = _remap[reduce, op](
                i, src, dims_ptr, rank, repeats
            )

        _parallel_for(size, element, repeats * rank)
        _ = self
        _ = dims^
        return Self(data^)


# A program starts with operand 0 and applies up to three pointwise steps.
# Each byte holds the eager opcode, RHS operand slot, and a swap bit.
comptime _FUSION_STEPS = 3


def _fused_pointwise(
    index: Int,
    a: ImmPointer[Float32, _],
    b: ImmPointer[Float32, _],
    c: ImmPointer[Float32, _],
    d: ImmPointer[Float32, _],
    program: UInt32,
    scalars: UInt32,
) -> Float32:
    var value = a[unsafe_offset=0 if scalars & 1 else index]
    comptime for step in range(_FUSION_STEPS):
        var instruction = (program >> UInt32(8 * step)) & 255
        var op = instruction & 15
        if op == RELU:
            value = value if value > 0 else 0
        elif op == RECIPROCAL:
            value = _float_unary[RECIPROCAL](value)
        elif op != 0:
            var slot = Int((instruction >> 4) & 3)
            var i = 0 if scalars & (UInt32(1) << UInt32(slot)) else index
            var rhs = b[unsafe_offset=i] if slot == 1 else (
                c[unsafe_offset=i] if slot == 2 else d[unsafe_offset=i]
            )
            var left = rhs if instruction & 64 else value
            var right = value if instruction & 64 else rhs
            match op:
                case == ADD:
                    value = left + right
                case == SUB:
                    value = left - right
                case == MUL:
                    value = left * right
                case == RELU_BACK:
                    value = left if right > 0 else 0
    return value


def _fused_pointwise_kernel(
    a: ImmPointer[Float32, ImmUntrackedOrigin],
    b: ImmPointer[Float32, ImmUntrackedOrigin],
    c: ImmPointer[Float32, ImmUntrackedOrigin],
    d: ImmPointer[Float32, ImmUntrackedOrigin],
    dst: MutPointer[Float32, MutUntrackedOrigin],
    size: Int64,
    program: UInt32,
    scalars: UInt32,
):
    var i = global_idx.x
    if i < Int(size):
        dst[unsafe_offset=i] = _fused_pointwise(i, a, b, c, d, program, scalars)


def _run_fused_pointwise(
    operands: List[_Array], size: Int, program: UInt32
) raises -> _Array:
    var scalars: UInt32 = 0
    for slot in range(len(operands)):
        if operands[slot].size() == 1:
            scalars |= UInt32(1) << UInt32(slot)
    ref a = operands[0].buffer
    ref b = operands[min(1, len(operands) - 1)].buffer
    ref c = operands[min(2, len(operands) - 1)].buffer
    ref d = operands[min(3, len(operands) - 1)].buffer
    comptime if has_accelerator():
        if case .Some(device) = a.device:
            var result = _Array(device, size)
            device._ctx[].enqueue_function[_fused_pointwise_kernel](
                a.resident()[],
                b.resident()[],
                c.resident()[],
                d.resident()[],
                result.buffer.resident()[],
                Int64(size),
                program,
                scalars,
                grid_dim=ceildiv(size, _BLOCK),
                block_dim=_BLOCK,
            )
            device._stats[].kernel_launches += 1
            return result^
    var data = List[Float32](unsafe_uninit_length=size)
    # The operands may alias one another; untracked pointers are valid until
    # the trailing `_ = a` .. `_ = d` keep-alives below.
    var pa: _KernelInput = a._allocation[].host.unsafe_ptr().unsafe_origin_cast[
        MutUntrackedOrigin
    ]()
    var pb: _KernelInput = b._allocation[].host.unsafe_ptr().unsafe_origin_cast[
        MutUntrackedOrigin
    ]()
    var pc: _KernelInput = c._allocation[].host.unsafe_ptr().unsafe_origin_cast[
        MutUntrackedOrigin
    ]()
    var pd: _KernelInput = d._allocation[].host.unsafe_ptr().unsafe_origin_cast[
        MutUntrackedOrigin
    ]()
    var out = data.unsafe_ptr()

    def element(i: Int) {imm}:
        out[unsafe_offset=i] = _fused_pointwise(
            i, pa, pb, pc, pd, program, scalars
        )

    _parallel_for(size, element, 4)
    _ = a
    _ = b
    _ = c
    _ = d
    return _Array(data^)
