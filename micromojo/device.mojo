"""CPU and GPU streams with device-owned storage.

Kernel closures capture by value before an asynchronous launch. Capturing
references could leave the device reading a returned stack frame.
"""

from std.algorithm import tile
from std.atomic import Atomic
from std.memory import ArcPointer, stack_allocation
from std.runtime import parallelism_level
from std.sys import simd_width_of, size_of
from max.gpu.host.info import default_accelerator, try_default_accelerator_succeeds
from std.utils import IndexList, StaticTuple, Variant
from std.math import ceildiv
from max.gpu import WARP_SIZE, barrier, block_idx, global_idx, thread_idx
from max.gpu.primitives import warp
from max.gpu.host import DeviceBuffer, DeviceContext, DeviceGraph, DeviceGraphBuilder
from layout import Coord

comptime MAX_RANK = 6
comptime _GRAIN = 1 << (13 if simd_width_of[DType.float32]() >= 8 else 16)
comptime Dims = IndexList[MAX_RANK]
comptime Ptr[dt: DType] = MutPointer[Scalar[dt], MutUntrackedOrigin]
comptime _Saved = ArcPointer[List[DeviceBuffer[.uint8]]]
comptime Kernel = (def[width: Int, alignment: Int = 1](Coord[...]) -> None)
comptime RowKernel = def[lanes: Int](Int, Int) -> None


def gpu_target_available() -> Bool:
    """Return whether this build has a usable MAX accelerator target."""
    # A nonempty architecture such as --target-accelerator=none can make
    # std.sys.has_accelerator() true even when MAX has no target entry.
    return try_default_accelerator_succeeds()


def _ada() -> Bool:
    comptime if gpu_target_available():
        return DeviceContext[].default_device_info.version == "sm_89"
    return False


def _large_ampere() -> Bool:
    """Ampere targets with at least 128 KiB of shared memory per SM."""
    comptime if gpu_target_available():
        return default_accelerator()._is_sm_8x() and (
            DeviceContext[].default_device_info.shared_memory_per_multiprocessor >= 128 * 1024
        )
    return False


def _gpu_supports[dt: DType]() -> Bool:
    # Metal cannot lower FP64 arithmetic, even in an unused GPU branch.
    comptime if gpu_target_available():
        return dt != .float64 or not default_accelerator().is_apple_gpu()
    return False


@fieldwise_init
struct Recording[Body: def() raises](Movable):
    """Fixed addresses and shapes. Keep captured arguments and scratch alive."""

    var _graph: DeviceGraph
    var _buffers: _Saved
    var _keep: Self.Body

    def replay(self) raises:
        self._graph.replay()


@fieldwise_init
struct _StreamState(Movable):
    """Graph mode and reusable FP32 buffers belonging to one stream."""

    var buffers: List[ArcPointer[DeviceBuffer[.float32]]]
    var capacity: Int
    var remaining: Int
    var busy: Atomic[Int32]
    var recording: Optional[_Saved]
    var no_grad: Int

    def __init__(out self, budget: Int):
        var capacity = budget // size_of[Float32]()
        self = Self([], capacity, capacity, busy=Atomic[Int32](0), recording=None, no_grad=0)

    def acquire(mut self, ctx: DeviceContext, n: Int) raises -> ArcPointer[DeviceBuffer[.float32]]:
        for buf in self.buffers:
            # Only the cache owns this allocation. Earlier launches on this
            # stream finish reading it before a subsequent write can run.
            if len(buf[]) == n and buf.count() == 1:
                return buf.copy()
        # Eviction only drops our reference. Live tensors keep their storage.
        while self.buffers and (self.remaining < n or len(self.buffers) >= 32):
            self.remaining += len(self.buffers.pop(0)[])
        var buf = ArcPointer(ctx.enqueue_create_buffer[.float32](n))
        self.remaining -= n
        self.buffers.append(buf.copy())
        return buf^


@fieldwise_init
struct _NoGrad(Movable):
    var device: Device

    def __enter__(self):
        self.device._state[].no_grad += 1

    def __exit__(self):
        self.device._state[].no_grad -= 1

    def __exit__(self, err: Error) -> Bool:
        self.__exit__()
        return False


comptime _Context = Variant[DeviceContext.CPU, DeviceContext[] if gpu_target_available() else NoneType]


struct Device(Copyable, Equatable):
    """A CPU or GPU stream. Copies share the stream."""

    var is_gpu: Bool
    # Mojo drops fields in order. Cached buffers enqueue frees on this context.
    var _state: ArcPointer[_StreamState]
    var _context: ArcPointer[_Context]

    def __init__(out self, *, gpu: Bool = False, ordinal: Int = 0, cache_bytes: Int = 0) raises:
        self._state = ArcPointer(_StreamState(cache_bytes))
        self.is_gpu = gpu
        if gpu:
            comptime if gpu_target_available():
                self._context = ArcPointer(_Context(DeviceContext(ordinal)))
            else:
                raise Error("Mojo could not detect a GPU")
        else:
            # Bind the host type before looking up the factory. At -O0
            # the default context can try to resolve an accelerator named "none".
            self._context = ArcPointer(_Context(DeviceContext.CPU.cpu()))

    def gpu_context(self) raises -> DeviceContext[]:
        """Return the active accelerator stream. Only valid on a GPU device."""
        if not self.is_gpu:
            raise Error("a CPU device has no accelerator context")
        return self._context[][DeviceContext[]].copy()

    @staticmethod
    def gpu(ordinal: Int = 0, *, cache_bytes: Int = 0) raises -> Self:
        return Self(gpu=True, ordinal=ordinal, cache_bytes=cache_bytes)

    def __eq__(self, other: Self) -> Bool:
        var same_stream = Pointer(to=self._context[]) == Pointer(to=other._context[])
        return self.is_gpu == other.is_gpu and (not self.is_gpu or same_stream)

    def name(self) -> String:
        comptime if gpu_target_available():
            if self.is_gpu:
                try:
                    return self.gpu_context().device().get_name()
                except:
                    return "gpu"
        return "cpu"

    def synchronize(self) raises:
        self._check_host_access()
        self._join()

    def _join(self) raises:
        comptime if gpu_target_available():
            if self.is_gpu:
                self.gpu_context().synchronize()
                return
        self._context[][DeviceContext.CPU].synchronize()

    def _check_host_access(self) raises:
        if self._state[].recording:
            raise Error("host transfers and synchronization are forbidden during capture")

    def no_grad(self) -> _NoGrad:
        """Suspend graph construction on this stream, including copies of the device."""
        return _NoGrad(self.copy())

    def grad_enabled(self) -> Bool:
        """Return False inside any no_grad scope on this stream."""
        return self._state[].no_grad == 0

    def capture[Body: def() raises](self, var body: Body) raises -> Recording[Body]:
        """Record device work once on an exclusive stream. Host state is fixed."""
        if not self.is_gpu or self._state[].recording:
            raise Error("capture needs an idle GPU stream")
        comptime if not gpu_target_available():
            raise Error("capture needs an idle GPU stream")
        else:
            var stream = self.gpu_context()
            var saved = _Saved([])

            def build[o: ImmOrigin](mut builder: DeviceGraphBuilder[o]) raises {imm}:
                self._context[][DeviceContext[]] = builder.recording_context()
                self._state[].recording = saved.copy()
                try:
                    body()
                finally:
                    self._state[].recording = None
                    self._context[][DeviceContext[]] = stream

            var graph = DeviceGraph.create(stream, build)
            return Recording[Body](graph, saved^, body^)

    def supports[dt: DType](self) -> Bool:
        """Check the device precision limit before requesting FP64 work."""
        return not self.is_gpu or _gpu_supports[dt]()

    def alloc[dt: DType](self, n: Int) raises -> DeviceBuffer[dt]:
        if not self.supports[dt]():
            raise Error("unsupported dtype on this accelerator")
        if not self.is_gpu:
            return self._context[][DeviceContext.CPU].enqueue_create_buffer[dt](max(n, 1))
        comptime if not gpu_target_available():
            raise Error("GPU unavailable")
        else:
            var buf = self._context[][DeviceContext[]].enqueue_create_buffer[dt](max(n, 1))
            if case .some(saved) = self._state[].recording:
                # Buffer views retain their parent. Recordings must never borrow
                # scratch from the eager stream's reusable buffer cache.
                saved[].append(buf.create_sub_buffer[.uint8](0, len(buf) * size_of[Scalar[dt]]()))
            return buf^

    def _storage[dt: DType](self, n: Int) raises -> ArcPointer[DeviceBuffer[dt]]:
        comptime if dt == .float32:
            ref cache = self._state[]
            var expected = Int32(0)
            if not cache.recording and 0 < n <= cache.capacity and cache.busy.compare_exchange(expected, 1):
                try:
                    comptime if gpu_target_available():
                        if self.is_gpu:
                            return rebind[ArcPointer[DeviceBuffer[dt]]](cache.acquire(self.gpu_context(), n))
                    return rebind[ArcPointer[DeviceBuffer[dt]]](cache.acquire(self._context[][DeviceContext.CPU], n))
                finally:
                    cache.busy.store(0)
        return ArcPointer(self.alloc[dt](n))

    def upload[dt: DType](self, data: List[Scalar[dt]]) raises -> DeviceBuffer[dt]:
        self._check_host_access()
        var buf = self.alloc[dt](len(data))
        if data:
            comptime if gpu_target_available():
                if self.is_gpu:
                    self.gpu_context().enqueue_copy(buf, data.unsafe_ptr())
                else:
                    self._context[][DeviceContext.CPU].enqueue_copy(buf, data.unsafe_ptr())
            else:
                self._context[][DeviceContext.CPU].enqueue_copy(buf, data.unsafe_ptr())
        # Host copies are asynchronous on the CPU stream too: `data` must
        # outlive the copy.
        self._join()
        _ = data
        return buf^

    def download[dt: DType](self, buf: DeviceBuffer[dt], n: Int) raises -> List[Scalar[dt]]:
        self._check_host_access()
        if n < 0 or (n and n != len(buf)):
            raise Error("the requested element count must match the buffer")
        var res = List[Scalar[dt]](length=n, fill=Scalar[dt](0))
        if n:
            comptime if gpu_target_available():
                if self.is_gpu:
                    self.gpu_context().enqueue_copy(res.unsafe_ptr(), buf)
                else:
                    self._context[][DeviceContext.CPU].enqueue_copy(res.unsafe_ptr(), buf)
            else:
                self._context[][DeviceContext.CPU].enqueue_copy(res.unsafe_ptr(), buf)
        self._join()
        return res^

    def _parallel[F: ImplicitlyCopyable & def(Int) -> None](self, f: F, count: Int) raises:
        """Run CPU tasks on this stream and join before their captures expire."""
        if count == 1:
            f(0)
        elif count > 1:
            ref cpu = self._context[][DeviceContext.CPU]
            cpu.enqueue_cpu_range(f, count)
            cpu.synchronize()

    def _chunks[F: def(Int, Int) -> None](self, n: Int, cost: Int, f: F) raises:
        """Split nonempty work into contiguous ranges. Keep small kernels local."""
        var tasks = max(1, min(parallelism_level(), n * cost // _GRAIN, n))
        var span = ceildiv(n, tasks)

        def task(i: Int) {imm}:
            f(i * span, min((i + 1) * span, n))

        self._parallel(task, ceildiv(n, span))

    def launch[
        F: Kernel & RegisterPassable & ImplicitlyCopyable, //, dt: DType = .float32, *,
        gpu_width: Int = 1, cpu_vectors: Int = 1,
    ](
        self, n: Int, f: F, cost: Int = 1
    ) raises:
        """Run f over [0, n). CPU chunks use estimated work per element."""
        if n <= 0:
            return
        comptime W = cpu_vectors * simd_width_of[dt]()
        if self.is_gpu:
            comptime if _gpu_supports[dt]():
                def kernel() {var}:
                    var i = global_idx.x * gpu_width
                    if i + gpu_width <= n:
                        f[gpu_width](Coord(i))
                    else:
                        for j in range(i, n):
                            f[1](Coord(j))

                self._context[][DeviceContext[]].enqueue_closure(kernel, grid_dim=ceildiv(n, 256 * gpu_width), block_dim=256)
            else:
                raise Error("unsupported dtype on this accelerator")
            return

        def task(first: Int, stop: Int) {var}:
            def work[w: Int](i: Int) {var}:
                f[w](Coord(i))

            tile[[W, 1]](first * W, min(stop * W, n), work)

        self._chunks(ceildiv(n, W), cost * W, task)

    def rows[F: RowKernel & RegisterPassable & ImplicitlyCopyable, //, dt: DType = .float32, *, block_threshold: Int = 0, wide: Bool = False](
        self, count: Int, cost: Int, f: F
    ) raises:
        """One CPU worker or cooperative GPU group per independent row."""
        if count == 0:
            return
        if self.is_gpu:
            comptime if _gpu_supports[dt]():
                comptime lanes = DeviceContext[].default_device_info.warp_size
                comptime for i in range((2 if wide else 1) if block_threshold else 0):
                    comptime threads = 512 if wide and not i else 128
                    if cost >= block_threshold * (threads // 128):
                        def kernel() {var}:
                            f[threads](block_idx.x, thread_idx.x)

                        self._context[][DeviceContext[]].enqueue_closure(kernel, grid_dim=count, block_dim=threads)
                        return

                def group() {var}:
                    var row, lane = divmod(global_idx.x, lanes)
                    if row < count:
                        f[lanes](row, lane)

                self._context[][DeviceContext[]].enqueue_closure(group, grid_dim=ceildiv(count * lanes, 256), block_dim=256)
                return

            raise Error("unsupported dtype on this accelerator")

        def chunk(first: Int, last: Int) {var}:
            for row in range(first, last):
                f[1](row, 0)

        self._chunks(count, cost, chunk)


@inline(.always)
def offset(i: Int, shape: Dims, strides: Dims) -> Int:
    """Storage offset of row-major element `i` of `shape` under `strides`."""
    var o, r = 0, i
    comptime for d in reversed(range(MAX_RANK)):
        if shape[d] != 1:  # padded axes would cost a division each
            o += (r % shape[d]) * strides[d]
            r //= shape[d]
    return o


def dims(shape: List[Int], fill: Int = 1) -> Dims:
    """Right-align `shape` in `MAX_RANK` slots, padding with `fill`."""
    var d = Dims(fill)
    for i in range(len(shape)):
        d[MAX_RANK - len(shape) + i] = shape[i]
    return d


def strides_for(shape: List[Int], res: List[Int] = []) -> Dims:
    """Contiguous strides, with zero strides on axes broadcast to `res`."""
    var s, stride = Dims(0), 1
    for i in reversed(range(len(shape))):
        var slot = MAX_RANK - len(shape) + i
        if not res or shape[i] == res[len(res) - len(shape) + i]:
            s[slot] = stride
        stride *= shape[i]
    return s


@inline(.always)
def ptr[dt: DType](buf: DeviceBuffer[dt]) -> Ptr[dt]:
    """The caller keeps a handle to the shared allocation alive through launch."""
    return buf.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin]()


@inline(.always)
def ptr[dt: DType](buf: ArcPointer[DeviceBuffer[dt]]) -> Ptr[dt]:
    return ptr(buf[])


@inline(.always)
def _load[w: Int, full: Bool, dt: DType](p: Pointer[Scalar[dt], ...], row: Int, d: Int, col: Int) -> SIMD[dt, w]:
    # SAFETY: row is in bounds. Missing lanes contribute zero to dot products.
    comptime if full and w >= 4 and dt == .float32:
        # A dense row of a multiple of four elements starts on a 16-byte boundary.
        return p.unsafe_offset(row * d + col).unsafe_load[width=w, alignment=16]()
    if col + w <= d:
        return p.unsafe_offset(row * d + col).unsafe_load[width=w]()
    # Constant lane indices keep partial vectors in registers.
    var v = SIMD[dt, w](0)
    comptime for j in range(w):
        if col + j < d:
            v[j] = p[unsafe_offset=row * d + col + j]
    return v


@inline(.always)
def _store[w: Int, dt: DType](p: Ptr[dt], row: Int, d: Int, col: Int, v: SIMD[dt, w]):
    if col + w <= d:
        p.unsafe_offset(row * d + col).unsafe_store(v)
    else:
        comptime for j in range(w):
            if col + j < d:
                p[unsafe_offset=row * d + col + j] = v[j]


@inline(.always)
def _merge[groups: Int, team: Int, w: Int, dt: DType](x: SIMD[dt, w]) -> SIMD[dt, w]:
    var result = x
    comptime if team < WARP_SIZE:
        comptime for j in range(w):
            result[j] = warp.lane_group_sum[num_lanes=WARP_SIZE // team, stride=team](x[j])
    comptime if groups * team > WARP_SIZE:
        # Shuffle within warps first. Team zero keeps its sum in registers.
        comptime span = max(WARP_SIZE, team)
        comptime count = groups * team // span - 1
        var tmp = stack_allocation[count * team * w, Scalar[dt], address_space=.shared, alignment=16]()
        var lane = thread_idx.x
        if lane >= span and lane % span < team:
            tmp.unsafe_offset(((lane // span - 1) * team + lane % span) * w).unsafe_store(result)
        barrier()
        if lane < team:
            comptime for i in range(count):
                result += tmp.unsafe_offset((i * team + lane) * w).unsafe_load[width=w]()
        barrier()
    return result


@fieldwise_init
struct _Span[T: TrivialRegisterPassable](TrivialRegisterPassable):
    var data: Self.T
    var size: Int


def _apply_spans[
    limit: Int, T: TrivialRegisterPassable, Make: def(Int) raises -> _Span[T],
    Op: (def[w: Int](T, Int) -> None) & RegisterPassable & ImplicitlyCopyable,
](dev: Device, i: Int, end: Int, make: Make, op: Op) raises -> Int:
    """Apply one elementwise operation to up to limit disjoint spans.

    Each span supplies its own pointers and count. The caller guarantees
    i < end and a single stream. Return the next span to process.
    """
    var parts = StaticTuple[_Span[T], limit](fill=make(i))
    var total, stop = parts[0].size, i + 1
    var width = 4 if dev.is_gpu else simd_width_of[DType.float32]()
    var aligned = True
    while stop < min(i + limit, end):
        if not dev.is_gpu and total % width:
            break
        aligned = aligned and total % width == 0
        parts[stop - i] = make(stop)
        total += parts[stop - i].size
        stop += 1

    def update[w: Int, al: Int = 1](c: Coord) {var}:
        var j, segment = Int(c[0]), parts[0]
        comptime for t in range(1, limit):
            if j >= segment.size:
                j -= segment.size
                segment = parts[t]
        op[w](segment.data, j)

    # A scalar GPU lane cannot cross a boundary between ragged parameters.
    if aligned:
        dev.launch[gpu_width=4](total, update)
    else:
        dev.launch(total, update)
    return stop
