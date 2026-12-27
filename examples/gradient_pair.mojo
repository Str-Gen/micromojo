"""Two-replica FP32 gradient averaging with an optional Flywheel transport."""

from std.collections import Set
from std.sys import size_of
from layout import Coord
from max.gpu.host import DeviceBuffer
from flywheel import DeviceLink, LinkMethod
from micromojo import Device, Tensor
from micromojo.device import Ptr, ptr

comptime _Tensor = Tensor[DType.float32]
comptime _Buffer = DeviceBuffer[DType.float32]
comptime _Link = DeviceLink[DType.float32]
comptime _Bytes = size_of[Float32]()


@fieldwise_init
struct _Piece(TrivialRegisterPassable):
    var parameter: Int
    var offset: Int
    var count: Int
    var start: Int


@fieldwise_init
struct _Bucket(TrivialRegisterPassable):
    var first: Int
    var stop: Int
    var elements: Int


def _blend(
    device: Device,
    dst: Ptr[.float32],
    a: Ptr[.float32],
    b: Ptr[.float32],
    n: Int,
    alpha: Float32,
    beta: Float32,
) raises:
    # SAFETY: dst is one of the inputs. Each thread loads its entire
    # disjoint range before writing, including a possible scalar tail.
    # Preserve the same operand order on the two devices.
    def body[w: Int, al: Int = 1](c: Coord) {var}:
        var i = Int(c[0])
        var x = a.unsafe_offset(i).unsafe_load[width=w, alignment=1]()
        var y = b.unsafe_offset(i).unsafe_load[width=w, alignment=1]()
        dst.unsafe_offset(i).unsafe_store[width=w, alignment=1](
            x * alpha + y * beta
        )

    device.launch[.float32, gpu_width=4](n, body)


def _device(parameters: List[_Tensor]) raises -> Device:
    if not parameters:
        raise Error("Expected at least one parameter per replica")
    var device = parameters[0].device()
    if not device.is_gpu:
        raise Error("Expected GPU parameters")
    device._check_host_access()
    var seen = Set[Int]()
    for p in parameters:
        if p.device() != device or not p.requires_grad() or not p.is_leaf():
            raise Error(
                "Expected tracked leaf parameters on one stream per replica"
            )
        if seen.insert(Int(Pointer(to=p.node[].buf[]))):
            raise Error("Duplicate parameter storage")
    return device^


struct GradientPair(Movable):
    """Average two matching lists of FP32 leaf gradients between backward and step.

    The caller keeps equal model parameters and optimizer states in the same
    order, computes a local mean loss on each shard, and exclusively owns both
    streams through average(). The reducer retains the parameter nodes but
    fetches fresh gradients each time. It never keeps graph intermediates.
    """

    var _left: List[_Tensor]
    var _right: List[_Tensor]
    var _link: _Link
    var _pieces: List[_Piece]
    var _buckets: List[_Bucket]
    var _to_a: _Buffer
    var _to_b: _Buffer
    var _from_a: Optional[_Buffer]
    var _from_b: Optional[_Buffer]
    var _elements: Int
    var _a: Device
    var _b: Device

    def __init__(
        out self,
        left: List[_Tensor],
        right: List[_Tensor],
        *,
        method: StringSpan = "auto",
        bucket_bytes: Int = 16 << 20,
        pack: Bool = True,
    ) raises:
        """Bound each reusable device buffer. Disable packing to send each tensor separately.
        """
        if len(left) != len(right):
            raise Error("Different parameter counts")
        if bucket_bytes < _Bytes:
            raise Error("A bucket must hold at least one FP32 element")
        var a = _device(left)
        var b = _device(right)
        var link = _Link(
            a.gpu_context(), b.gpu_context(), method=LinkMethod.parse(method)
        )
        var capacity = bucket_bytes // _Bytes
        var pieces = List[_Piece]()
        var buckets = List[_Bucket]()
        var first = 0
        var used = 0
        var elements = 0
        for i in range(len(left)):
            if left[i].node[].shape != right[i].node[].shape:
                raise Error("Different parameter shapes")
            var n = left[i].numel()
            if n > Int.max // (2 * _Bytes) - elements:
                raise Error("Gradient volume exceeds Int")
            elements += n
            var offset = 0
            while offset < n:
                var count = min(n - offset, capacity - used)
                pieces.append(_Piece(i, offset, count, used))
                used += count
                offset += count
                if used == capacity or not pack:
                    buckets.append(_Bucket(first, len(pieces), used))
                    first = len(pieces)
                    used = 0
        if used:
            buckets.append(_Bucket(first, len(pieces), used))
        var receive = 0
        var gather = 0
        for bucket in buckets:
            receive = max(receive, bucket.elements)
            if bucket.stop > bucket.first + 1:
                gather = max(gather, bucket.elements)
        self._to_a = a.alloc[.float32](receive)
        self._to_b = b.alloc[.float32](receive)
        self._from_a = None
        self._from_b = None
        if gather:
            self._from_a = a.alloc[.float32](gather)
            self._from_b = b.alloc[.float32](gather)
        self._link = link^
        self._left = left.copy()
        self._right = right.copy()
        self._buckets = buckets^
        self._pieces = pieces^
        self._elements = elements
        self._a = a^
        self._b = b^

    def exchanges(self) -> Int:
        return len(self._buckets)

    def transfer_bytes(self) -> Int:
        """Total useful payload per reduction in both directions together."""
        return 2 * self._elements * _Bytes

    def device_bytes(self) -> Int:
        """Total reserved device scratch on both replicas, excluding runtime pooling.
        """
        var n = len(self._to_a)
        if self._from_a:
            n += len(self._from_a.value())
        return n * 2 * _Bytes

    def staged_bytes(self) -> Int:
        return self._link.staged_bytes()

    def uses_peer(self) -> Bool:
        return self._link.uses_peer()

    def average(mut self, samples_a: Int = 1, samples_b: Int = 1) raises:
        """Apply the global mean in place, weighting local means by shard size.

        Validate the entire list before updating any gradient. A runtime
        transfer or kernel failure can leave partial gradients. Clear both
        optimizers and redo backward in that case.
        """
        if samples_a < 1 or samples_b < 1:
            raise Error("Each shard needs a positive sample count")
        self._a._check_host_access()
        self._b._check_host_access()
        var total = Float64(samples_a) + Float64(samples_b)
        var alpha = Float32(Float64(samples_a) / total)
        var beta = Float32(Float64(samples_b) / total)
        var x = [p.grad() for p in self._left]
        var y = [p.grad() for p in self._right]
        # A custom VJP can retain storage from a separate backward pass.
        # Reject aliases before mutating any of the borrowed gradients.
        var seen = Set[Int]()
        for i in range(len(x)):
            _ = seen.insert(Int(Pointer(to=self._left[i].node[].buf[])))
            _ = seen.insert(Int(Pointer(to=self._right[i].node[].buf[])))
        for i in range(len(x)):
            self._left[i]._check_match(x[i])
            self._right[i]._check_match(y[i])
            if seen.insert(Int(Pointer(to=x[i].node[].buf[]))) or seen.insert(
                Int(Pointer(to=y[i].node[].buf[]))
            ):
                raise Error(
                    "Gradients must be disjoint from each other and parameters"
                )
        var a = self._a.gpu_context()
        var b = self._b.gpu_context()
        try:
            for bucket in self._buckets:
                var n = bucket.elements
                var u = self._to_a.create_sub_buffer[.float32](0, n)
                var v = self._to_b.create_sub_buffer[.float32](0, n)
                if bucket.stop == bucket.first + 1:
                    var p = self._pieces[bucket.first]
                    self._link.exchange(
                        x[p.parameter]
                        .node[]
                        .buf[]
                        .create_sub_buffer[.float32](p.offset, n),
                        y[p.parameter]
                        .node[]
                        .buf[]
                        .create_sub_buffer[.float32](p.offset, n),
                        u,
                        v,
                    )
                else:
                    ref pack_a = self._from_a.value()
                    ref pack_b = self._from_b.value()
                    for i in range(bucket.first, bucket.stop):
                        var p = self._pieces[i]
                        a.enqueue_copy(
                            pack_a.create_sub_buffer[.float32](
                                p.start, p.count
                            ),
                            x[p.parameter]
                            .node[]
                            .buf[]
                            .create_sub_buffer[.float32](p.offset, p.count),
                        )
                        b.enqueue_copy(
                            pack_b.create_sub_buffer[.float32](
                                p.start, p.count
                            ),
                            y[p.parameter]
                            .node[]
                            .buf[]
                            .create_sub_buffer[.float32](p.offset, p.count),
                        )
                    self._link.exchange(
                        pack_a.create_sub_buffer[.float32](0, n),
                        pack_b.create_sub_buffer[.float32](0, n),
                        u,
                        v,
                    )
                # The completed exchange makes remote contributions immutable
                # until their consumers finish on these same two streams.
                for i in range(bucket.first, bucket.stop):
                    var p = self._pieces[i]
                    var left = (
                        x[p.parameter].unsafe_ptr().unsafe_offset(p.offset)
                    )
                    var right = (
                        y[p.parameter].unsafe_ptr().unsafe_offset(p.offset)
                    )
                    _blend(
                        self._a,
                        left,
                        left,
                        ptr(u).unsafe_offset(p.start),
                        p.count,
                        alpha,
                        beta,
                    )
                    _blend(
                        self._b,
                        right,
                        ptr(v).unsafe_offset(p.start),
                        right,
                        p.count,
                        alpha,
                        beta,
                    )
        finally:
            # Join before dropping any borrowed gradient or packing view,
            # including on errors after only one stream has launched.
            try:
                a.synchronize()
            finally:
                b.synchronize()
