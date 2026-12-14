"""One device abstraction for CPU and GPU.

A `Device` wraps a MAX `DeviceContext`: `DeviceContext(api="cpu")` for the
host, a GPU ordinal otherwise. Buffers are `DeviceBuffer`s on both, and every
kernel body is one closure that `launch` hands to MAX's `elementwise`. Kernel
closures capture by value (`{var}`): a GPU may read host memory, so a
by-reference capture would read the launcher's stack after it returned.
"""

from std.atomic import Atomic
from std.memory import ArcPointer
from std.sys import has_accelerator, simd_width_of, size_of
from std.utils import IndexList
from std.math import ceildiv
from std.sys import num_logical_cores
from max.algorithm import elementwise, sync_parallelize
from max.gpu.host import DeviceBuffer, DeviceContext
from layout import Coord

comptime MAX_RANK = 6
comptime _GRAIN = 1 << 14  # work units per CPU task
comptime Dims = IndexList[MAX_RANK]
comptime Ptr[dt: DType] = MutPointer[Scalar[dt], MutUntrackedOrigin]
comptime Kernel = (def[width: Int, alignment: Int = 1](Coord[...]) -> None)


struct _BufferCache(Movable):
    """Exact-size FP32 allocations belonging to one stream."""

    var buffers: List[ArcPointer[DeviceBuffer[.float32]]]
    var capacity: Int
    var remaining: Int
    var busy: Atomic[Int32]

    def __init__(out self, budget: Int):
        self.buffers = []
        self.capacity = budget // size_of[Float32]()
        self.remaining = self.capacity
        self.busy = Atomic[Int32](0)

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


struct Device(Copyable, Equatable):
    """A CPU or GPU stream. Copies share the stream."""

    var ctx: ArcPointer[DeviceContext]
    var is_gpu: Bool
    var _cache: ArcPointer[_BufferCache]

    def __init__(out self, *, gpu: Bool = False, ordinal: Int = 0, cache_bytes: Int = 0) raises:
        self._cache = ArcPointer(_BufferCache(cache_bytes))
        self.is_gpu = gpu
        if gpu:
            comptime if not has_accelerator():
                raise Error("Mojo could not detect a GPU")
            self.ctx = ArcPointer(DeviceContext(ordinal))
        else:
            self.ctx = ArcPointer(DeviceContext(api="cpu"))

    @staticmethod
    def gpu(ordinal: Int = 0, *, cache_bytes: Int = 0) raises -> Self:
        return Self(gpu=True, ordinal=ordinal, cache_bytes=cache_bytes)

    def __eq__(self, other: Self) -> Bool:
        if self.is_gpu != other.is_gpu:
            return False
        return not self.is_gpu or Pointer(to=self.ctx[]) == Pointer(to=other.ctx[])

    def name(self) -> String:
        return self.ctx[].name() if self.is_gpu else "cpu"

    def synchronize(self) raises:
        self.ctx[].synchronize()

    def alloc[dt: DType](self, n: Int) raises -> DeviceBuffer[dt]:
        return self.ctx[].enqueue_create_buffer[dt](max(n, 1))

    def _storage[dt: DType](self, n: Int) raises -> ArcPointer[DeviceBuffer[dt]]:
        comptime if dt == .float32:
            ref cache = self._cache[]
            var expected = Int32(0)
            if 0 < n <= cache.capacity and cache.busy.compare_exchange(expected, 1):
                try:
                    return rebind[ArcPointer[DeviceBuffer[dt]]](cache.acquire(self.ctx[], n))
                finally:
                    cache.busy.store(0)
        return ArcPointer(self.alloc[dt](n))

    def upload[dt: DType](self, data: List[Scalar[dt]]) raises -> DeviceBuffer[dt]:
        var buf = self.alloc[dt](len(data))
        if data:
            self.ctx[].enqueue_copy(buf, data.unsafe_ptr())
        # Host copies are asynchronous on the CPU stream too: `data` must
        # outlive the copy.
        self.ctx[].synchronize()
        _ = data
        return buf^

    def download[dt: DType](self, buf: DeviceBuffer[dt], n: Int) raises -> List[Scalar[dt]]:
        var res = List[Scalar[dt]](length=n, fill=Scalar[dt](0))
        if n:
            self.ctx[].enqueue_copy(res.unsafe_ptr(), buf)
        self.ctx[].synchronize()
        return res^

    def launch[F: Kernel & RegisterPassable & ImplicitlyCopyable, //](self, n: Int, f: F, cost: Int = 1) raises:
        """Run `f` over `[0, n)` on this device. The single CPU/GPU branch.

        `cost` estimates work per index. MAX's CPU `elementwise` sizes its
        thread split for cheap elements, so costly ones get an explicit split.
        """
        if n <= 0:
            return
        comptime W = simd_width_of[DType.float32]()
        if self.is_gpu:
            comptime if has_accelerator():
                elementwise[1, target="gpu"](f, Coord(n), self.ctx[])
        elif cost <= 1:
            elementwise[W, target="cpu"](f, Coord(n), self.ctx[])
        else:
            var tasks = max(1, min(4 * num_logical_cores(), n * cost // _GRAIN, n))
            var span = ceildiv(n, tasks)

            def task(t: Int) {var}:
                var i = t * span
                var stop = min(i + span, n)
                while i + W <= stop:
                    f[W](Coord(i))
                    i += W
                while i < stop:
                    f[1](Coord(i))
                    i += 1

            sync_parallelize(task, ceildiv(n, span))


@always_inline
def offset(i: Int, shape: Dims, strides: Dims) -> Int:
    """Storage offset of row-major element `i` of `shape` under `strides`."""
    var o = 0
    var r = i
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


def strides_for(shape: List[Int], res: List[Int]) -> Dims:
    """Contiguous strides of `shape` read as `res`; broadcast axes get 0."""
    var s = Dims(0)
    var stride = 1
    for i in reversed(range(len(shape))):
        var slot = MAX_RANK - len(shape) + i
        if shape[i] == res[len(res) - len(shape) + i]:
            s[slot] = stride
        stride *= shape[i]
    return s


@always_inline
def ptr[dt: DType](buf: DeviceBuffer[dt]) -> Ptr[dt]:
    """Raw element pointer. The allocation is refcounted and shared between
    tensor handles rather than owned by `buf`'s binding, so the origin is
    untracked: callers keep a handle alive across the launch."""
    return buf.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin]()


@always_inline
def ptr[dt: DType](buf: ArcPointer[DeviceBuffer[dt]]) -> Ptr[dt]:
    return ptr(buf[])
