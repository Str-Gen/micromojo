"""Dense tensors with reverse-mode autograd.

`Tensor[dtype]` is a handle to a shared graph node. Values are always
contiguous. Movement operations copy through strided or indexed offsets.
"""

from std.atomic import Atomic, Ordering
from std.collections import Set
from std.math import ceildiv, copysign, exp, expm1, log, log1p, sqrt, tanh
from std.memory import ArcPointer, unsafe_memcpy
from std.sys import simd_width_of, size_of
from std.sys.info import is_gpu, is_nvidia_gpu
from max.gpu.host.info import default_accelerator
from .device import _apply_spans, _Span, gpu_target_available
from max.gpu.host import DeviceBuffer
from max.gpu import WARP_SIZE
from max.gpu.primitives import block, warp
from layout import Coord
from .device import _load, _merge, _store, Device, Dims, MAX_RANK, Ptr, dims, offset, ptr, strides_for
from ._gemm import gemm, grouped_gemm
from ._mma import bf16_gemm


@fieldwise_init
struct _Slice(TrivialRegisterPassable):
    var ptr: Ptr[.float32]
    var start: Int
    var width: Int


# Pointwise opcodes. The reverse rules reuse the same pointwise kernels.
comptime ADD, SUB, MUL, DIV = 1, 2, 3, 4
comptime EQ, GT, MAXIMUM, MAX_SHARE = 5, 6, 7, 8
comptime AFFINE, AFFINE_RELU, ADD_RELU = 9, 10, 11
comptime EXP, LOG, ROUND_BF16 = 12, 13, 14
comptime SQRT, SQRT_BACK, RELU, RELU_BACK = 15, 16, 17, 18
comptime SOFTPLUS, SOFTPLUS_BACK = 19, 20
comptime TANH, TANH_BACK, SQUARE, SQUARE_BACK = 21, 22, 23, 24

comptime _Pair[dt: DType] = def[w: SIMDLength](SIMD[dt, w], SIMD[dt, w]) thin -> SIMD[dt, w]

# Graph-only opcodes.
comptime LEAF, SUM, MAX, NORM = 100, 101, 102, 106
comptime RESHAPE, PERMUTE, EXPAND = 103, 104, 105
comptime IM2COL, NARROW, CAT = 107, 108, 109
comptime GATHER, SCATTER, GROUPED, CUSTOM = 110, 111, 112, 114
comptime VJP[dt: DType] = def(
    Tensor[dt], Tensor[dt], List[Tensor[dt]]
) thin raises -> List[Optional[Tensor[dt]]]


@inline(.always)
def _tanh[dt: DType, w: Int](x: SIMD[dt, w]) -> SIMD[dt, w] where dt.is_floating_point():
    # Mojo 1.3 targets PTX 6.3 on Turing, but tanh.approx requires PTX 7.0.
    # The nonpositive argument avoids overflow and expm1 retains small inputs.
    comptime if is_nvidia_gpu() and not default_accelerator()._is_sm_8x_or_newer() and dt != .float64:
        var a = x.cast[.float32]()
        var e = expm1(-2 * abs(a))
        return copysign(-e / (e + 2), a).cast[dt]()
    else:
        return tanh(x)


@inline(.always)
def _apply_unary[op: Int, dt: DType, w: Int](
    a: SIMD[dt, w], s: Scalar[dt], t: Scalar[dt]
) -> SIMD[dt, w]:
    comptime if op == AFFINE:
        return a * s + t
    elif op == SQUARE:
        return a * a
    elif op == AFFINE_RELU or op == RELU:
        return max(a * s + t if op == AFFINE_RELU else a, SIMD[dt, w](0))
    else:
        comptime assert dt.is_floating_point(), "transcendental functions need a float dtype"
        comptime if op == EXP:
            return exp(a)
        elif op == ROUND_BF16:
            return a.cast[.bfloat16]().cast[dt]()
        elif op == LOG:
            return log(a)
        elif op == SOFTPLUS:
            return max(a, SIMD[dt, w](0)) + log1p(exp(-abs(a)))
        elif op == TANH:
            return _tanh(a)
        else:
            comptime assert op == SQRT
            return sqrt(a)


@inline(.always)
def _apply[op: Int, dt: DType](a: Scalar[dt], b: Scalar[dt]) -> Scalar[dt]:
    comptime if op == ADD:
        return a + b
    elif op == ADD_RELU:
        return max(a + b, Scalar[dt](0))
    elif op == SUB:
        return a - b
    elif op == MUL:
        return a * b
    elif op == DIV:
        return a / b
    elif op == EQ:
        return Scalar[dt](1) if a == b else Scalar[dt](0)
    elif op == GT:
        return Scalar[dt](1) if a > b else Scalar[dt](0)
    elif op == MAX_SHARE:
        return Float32(0.5).cast[dt]() if a == b else _apply[GT](a, b)
    elif op == SQUARE_BACK:
        return (a * b) * 2
    elif op == TANH_BACK:
        return b * (1 - a * a)
    elif op == SQRT_BACK:
        return b / (2 * a)
    elif op == SOFTPLUS_BACK:
        comptime assert dt.is_floating_point()
        # sigmoid(x) = 1 - exp(-softplus(x)), using the saved output.
        return -expm1(-a) * b
    elif op == RELU_BACK:
        return b if a > 0 else Scalar[dt](0)
    else:
        comptime assert op == MAXIMUM
        return max(a, b)


def _copy[dt: DType, src_dt: DType](device: Device, dst: Ptr[dt], src: Ptr[src_dt], n: Int) raises:
    def copy[w: Int, al: Int = 1](c: Coord) {var}:
        var i = Int(c[0])
        dst.unsafe_offset(i).unsafe_store(src.unsafe_offset(i).unsafe_load[width=w]().cast[dt]())

    device.launch[.float64 if dt == .float64 else src_dt, gpu_width=4](n, copy)


def _size(shape: List[Int]) -> Int:
    var n = 1
    for d in shape:
        n *= d
    return n


def _broadcast(a: List[Int], b: List[Int]) raises -> List[Int]:
    var rank = max(len(a), len(b))
    var res = List[Int](length=rank, fill=1)
    for i in range(rank):
        var x = a[i - rank + len(a)] if i >= rank - len(a) else 1
        var y = b[i - rank + len(b)] if i >= rank - len(b) else 1
        if x != y and x != 1 and y != 1:
            raise Error("shapes do not broadcast")
        res[i] = y if x == 1 else x
    return res^


@inline(.always)
def _bias[w: Int, dt: DType](p: Ptr[dt], i: Int, n: Int) -> SIMD[dt, w]:
    """Load a repeated vector. Only the lanes crossing a row need wrapping."""
    var j = i & (n - 1) if n & (n - 1) == 0 else i % n
    if w == 1 or j + w <= n:
        return p.unsafe_offset(j).unsafe_load[width=w]()
    var v = SIMD[dt, w](0)
    for k in range(w):
        v[k] = p[unsafe_offset=j]
        j = 0 if j + 1 == n else j + 1
    return v


def _axis(axis: Int, rank: Int) raises -> Int:
    var a = axis + rank if axis < 0 else axis
    if a < 0 or a >= rank:
        raise Error("axis out of range")
    return a


# ---------------------------------------------------------------- kernels


@inline(.always)
def _reduce_row[op: Int, lanes: Int, dt: DType, *, magnitude: Bool = False, combine: _Pair[dt] = SIMD[dt, ...].__mul__](
    x: Ptr[dt], start: Int, n: Int, lane: Int, other: Ptr[dt], shift: Scalar[dt] = 0,
) -> Scalar[dt]:
    """Reduce a row. MUL sums a pairwise expression, by default a dot product."""
    var init = x[unsafe_offset=start] if op == MAX and not magnitude else Scalar[dt](0)
    var result = init
    # Stride by a whole group of vectors. Lanes then share the scalar tail.
    comptime width = simd_width_of[dt]() if lanes == 1 else 4
    comptime for part in range(2):
        comptime w = 1 if part else width
        var i = start + lane * w + (n // width * width if part else 0)
        var acc = SIMD[dt, w](init)
        while i + w <= start + n:
            var a = x.unsafe_offset(i).unsafe_load[width=w]()
            comptime if op == MAX:
                acc = max(acc, abs(a) if magnitude else a)
            elif op == NORM:
                var scaled = a / shift
                acc += scaled * scaled
            elif op == EXP:
                comptime assert dt.is_floating_point()
                acc += exp(a - shift)
            elif op == SQUARE:
                acc += (a - shift) * (a - shift)
            elif op == MUL:
                acc += combine[w](a, other.unsafe_offset(i).unsafe_load[width=w]())
            else:
                acc += a
            i += w * lanes
        comptime if op == MAX:
            result = max(result, acc.reduce_max())
        else:
            result += acc.reduce_add()
    comptime if lanes > 1 and lanes > WARP_SIZE:
        return block.max[block_size=lanes](result) if op == MAX else block.sum[block_size=lanes](result)
    elif lanes > 1:
        return warp.max(result) if op == MAX else warp.sum(result)
    return result


def _row_fold[op: Int, dt: DType, *, combine: _Pair[dt] = SIMD[dt, ...].__mul__](
    device: Device, res: DeviceBuffer[dt], a: DeviceBuffer[dt], b: DeviceBuffer[dt],
    rows: Int, cols: Int, parts: Int, repeat: Int = 1, scale: Scalar[dt] = 1, offset: Int = 0,
    bias: Optional[ArcPointer[DeviceBuffer[dt]]] = None,
) raises:
    """Reduce contiguous rows. In a dot product each vector can span several rows."""
    var src, other, dst = ptr(a), ptr(b), ptr(res)
    var add = ptr(bias.value()) if bias else dst
    var period = len(bias.value()[]) if bias else 0
    var chunk = ceildiv(cols, parts)

    def body[lanes: Int](index: Int, lane: Int) {var}:
        var row, part = divmod(index, parts)
        var first = part * chunk
        var count = min(chunk, cols - first)
        var x, y = src.unsafe_offset(row * cols), other.unsafe_offset((row // repeat) * cols)
        var value: Scalar[dt]
        comptime if op == NORM:
            # One scale per chunk prevents overflow in the sum of squares.
            var peak = _reduce_row[MAX, lanes, magnitude=True](x, first, count, lane, x)
            value = peak * sqrt(_reduce_row[NORM, lanes](x, first, count, lane, x, peak)) if peak != 0 else Scalar[dt](0)
        else:
            value = _reduce_row[op, lanes, combine=combine](x, first, count, lane, y)
        if lane == 0:
            comptime if op == MUL:
                if period:
                    value += add[unsafe_offset=row % period]
            dst.unsafe_offset(offset + index)[] = value * scale if op == SUM else value

    device.rows[dt](rows * parts, chunk, body)


def _column_sum[dt: DType](
    device: Device, res: DeviceBuffer[dt], a: DeviceBuffer[dt], rows: Int, cols: Int, span: Int,
    scale: Scalar[dt],
) raises:
    """Each CPU worker or GPU block owns a strip of eight adjacent columns."""
    var src, dst = ptr(a), ptr(res)
    var tiles = ceildiv(cols, 8)

    def visit[lanes: Int](index: Int, lane: Int) {var}:
        comptime team = min(lanes, 8)
        comptime w = 8 // team
        var part, j = divmod(index, tiles)
        var col = j * 8 + lane % team
        var start = part * span
        var total = SIMD[dt, w](0)
        comptime if lanes > 1:
            comptime groups = lanes // team
            comptime for u in range(0, lanes * 2, groups):
                var r = start + lane // team + u
                if r < rows and col < cols:
                    total[0] += src[unsafe_offset=r * cols + col]
            total = _merge[groups, team](total)
        else:
            for r in range(start, min(start + span, rows)):
                total += _load[w, False](src, r, cols, col)
        if lane < team:
            _store(dst, part, cols, col, total * scale)

    device.rows[dt, block_threshold=2048, wide=True](ceildiv(rows, span) * tiles, span * 8, visit)


def _reduce[op: Int, dt: DType](
    device: Device, res: DeviceBuffer[dt], a: DeviceBuffer[dt],
    n_out: Int, out_shape: Dims, red_shape: Dims, strides: Dims, n_red: Int, parts: Int, scale: Scalar[dt],
) raises:
    """Fold strided chunks per output. The caller combines partials in order."""
    var po, pa = ptr(res), ptr(a)
    var chunk = ceildiv(n_red, parts)
    # A single varying reduction axis has constant stride. Split the
    # output index once instead of expanding coordinates at every read.
    var step = 0
    for d in range(MAX_RANK):
        if red_shape[d] == n_red and n_red > 1:
            step = strides[d]

    def body[w: Int, al: Int = 1](c: Coord) {var}:
        var i0 = Int(c[0])
        comptime for l in range(w):
            var out, part = divmod(i0 + l, parts)
            var lo = part * chunk
            var base = out + (out // step) * ((n_red - 1) * step) if step else offset(out, out_shape, strides)
            var acc = pa[unsafe_offset=base + (lo * step if step else offset(lo, red_shape, strides))]
            for j in range(lo + 1, min(lo + chunk, n_red)):
                var v = pa[unsafe_offset=base + (j * step if step else offset(j, red_shape, strides))]
                acc = acc + v if op == SUM else max(acc, v)
            po[unsafe_offset=i0 + l] = acc * scale if op == SUM else acc

    device.launch[dt](n_out * parts, body, chunk)


@inline(.always)
def _split_index(i: Int, width: Int) -> Tuple[Int, Int]:
    """Keep nonnegative coordinates in 32 bits when both fit."""
    var row = Int(UInt32(i) // UInt32(width)) if max(i, width) <= Int(UInt32.max) else i // width
    return row, i - row * width


def _im2col[dt: DType](device: Device, res: DeviceBuffer[dt], x: DeviceBuffer[dt], g: List[Int]) raises:
    """Map `[N,C,H,W]` to `[N*OH*OW,C*KH*KW]` patches with zero padding."""
    var po, px = ptr(res), ptr(x)
    var C, H, W, KH, KW = g[1], g[2], g[3], g[4], g[5]
    var S, P, D, OH, OW = g[6], g[7], g[8], g[9], g[10]

    # A worker owns all channels of one patch on CPU, a kernel row on GPU.
    var n = g[0] * OH * OW * (C * KH if device.is_gpu else 1)

    def patch[w: Int, al: Int = 1](p: Coord) {var}:
        var rows, channels = 1 if is_gpu() else KH, 1 if is_gpu() else C
        comptime for l in range(w):
            var index = Int(p[0]) + l
            var row, part = _split_index(index, C * KH) if is_gpu() else (index, 0)
            var batch, pos = _split_index(row, OH * OW)
            var oh, ow = _split_index(pos, OW)
            var ch, kh = _split_index(part, KH) if is_gpu() else (0, 0)
            var out = index * channels * rows * KW
            for c in range(channels):
                for i in range(rows):
                    var ih = oh * S - P + (kh + i) * D
                    var start = ((batch * C + ch + c) * H + ih) * W
                    for j in range(KW):
                        var iw = ow * S - P + j * D
                        var inside = 0 <= ih < H and 0 <= iw < W
                        po[unsafe_offset=out + j] = px[unsafe_offset=start + iw] if inside else Scalar[dt](0)
                    out += KW

    device.launch[dt](n, patch, C * KH * KW * 4)


def _col2im[dt: DType](device: Device, res: DeviceBuffer[dt], cols: DeviceBuffer[dt], g: List[Int]) raises:
    """Adjoint of `_im2col`: each input pixel gathers its patch entries in order."""
    var po, pc = ptr(res), ptr(cols)
    var C, H, W, KH, KW = g[1], g[2], g[3], g[4], g[5]
    var S, P, D, OH, OW = g[6], g[7], g[8], g[9], g[10]

    def body[w: Int, al: Int = 1](c: Coord) {var}:
        var i0 = Int(c[0])
        comptime for l in range(w):
            var i = i0 + l
            var plane, pos = _split_index(i, H * W)
            var b, ch = _split_index(plane, C)
            var ih, iw = _split_index(pos, W)
            var acc = Scalar[dt](0)
            for kh in range(KH):
                var y = ih + P - kh * D
                if y < 0 or y % S != 0 or y // S >= OH:
                    continue
                for kw in range(KW):
                    var x = iw + P - kw * D
                    if x < 0 or x % S != 0 or x // S >= OW:
                        continue
                    var row = (b * OH + y // S) * OW + x // S
                    acc += pc[unsafe_offset=row * (C * KH * KW) + (ch * KH + kh) * KW + kw]
            po[unsafe_offset=i] = acc

    device.launch[dt](g[0] * C * H * W, body, KH * KW)


# ---------------------------------------------------------------- graph


@fieldwise_init
struct _Node[dt: DType](Movable):
    var buf: ArcPointer[DeviceBuffer[Self.dt]]
    var device: Device
    var shape: List[Int]
    var tracked: Bool
    var grad: Optional[ArcPointer[Self]]
    var op: Int
    var vjp: Optional[VJP[Self.dt]]
    var parents: List[ArcPointer[Self]]
    var args: List[Int]
    var scale: Float64
    var indices: Optional[ArcPointer[_Node[.int32]]]  # Saved data, outside the parent traversal.
    var visited: Bool

    def __init__(out self, var buf: ArcPointer[DeviceBuffer[Self.dt]], device: Device, var shape: List[Int], tracked: Bool):
        self = Self(buf^, device.copy(), shape^, tracked, grad=None, op=LEAF, vjp=None,
                    parents=[], args=[], scale=0, indices=None, visited=False)


def _topo[dt: DType](node: ArcPointer[_Node[dt]], mut order: List[ArcPointer[_Node[dt]]], mut held: Set[Int]):
    held.add(Int(Pointer(to=node[].buf[])))
    if node[].visited or not node[].tracked:
        return
    node[].visited = True
    for parent in node[].parents:
        _topo(parent, order, held)
    order.append(node.copy())


@fieldwise_init
struct Tensor[dtype: DType = DType.float32](Copyable, Writable):
    """A dense tensor on a CPU or GPU `Device`. Copies share the node."""

    comptime S = Scalar[Self.dtype]
    var node: ArcPointer[_Node[Self.dtype]]

    def __init__(
        out self, values: List[Self.S], var shape: List[Int], device: Device, *, requires_grad: Bool = False
    ) raises:
        if len(values) != Self._checked_size(shape):
            raise Error("values do not match shape")
        self.node = ArcPointer(_Node(ArcPointer(device.upload(values)), device, shape^, requires_grad))

    @staticmethod
    def _checked_size(shape: List[Int]) raises -> Int:
        if len(shape) > MAX_RANK:
            raise Error("tensor rank exceeds MAX_RANK")
        var limit = Int.max // size_of[Self.S]()
        for d in shape:
            if d < 0 or d > limit:
                raise Error("invalid tensor extent")
            limit //= max(d, 1)
        return _size(shape)

    @staticmethod
    def unsafe_empty(device: Device, var shape: List[Int]) raises -> Self:
        """Allocate uninitialized storage. Write every element before any read."""
        var n = Self._checked_size(shape)
        return Self(ArcPointer(_Node(device._storage[Self.dtype](n), device, shape^, False)))

    @staticmethod
    def full(var shape: List[Int], value: Float64, device: Device, *, requires_grad: Bool = False) raises -> Self:
        var res = Self.unsafe_empty(device, shape^)
        var p, v = res.unsafe_ptr(), value.cast[Self.dtype]()

        def body[w: Int, al: Int = 1](c: Coord) {var}:
            p.unsafe_offset(Int(c[0])).unsafe_store(SIMD[Self.dtype, w](v))

        device.launch[Self.dtype, gpu_width=4](res.numel(), body)
        res.node[].tracked = requires_grad
        return res^

    # ------------------------------------------------------------ metadata

    def shape(self) -> List[Int]:
        return self.node[].shape.copy()

    def ndim(self) -> Int:
        return len(self.node[].shape)

    def numel(self) -> Int:
        return _size(self.node[].shape)

    def device(self) -> Device:
        return self.node[].device.copy()

    def requires_grad(self) -> Bool:
        return self.node[].tracked

    def is_leaf(self) -> Bool:
        """Whether this tensor has no backward operation, regardless of tracking."""
        return self.node[].op == LEAF

    def unsafe_ptr(self) -> Ptr[Self.dtype]:
        """Borrow device data. Keep the tensor alive through kernel submission."""
        return ptr(self.node[].buf)

    def values(self) raises -> List[Self.S]:
        return self.node[].device.download(self.node[].buf[], self.numel())

    def item(self) raises -> Self.S:
        if self.numel() != 1:
            raise Error("item requires one element")
        return self.values()[0]

    def is_same(self, other: Self) -> Bool:
        return Pointer(to=self.node[]) == Pointer(to=other.node[])

    def write_to(self, mut writer: Some[Writer]):
        writer.write("Tensor[", Self.dtype, "](shape=")
        writer.write(self.node[].shape, ", ", self.node[].device.name(), ")")

    def detach(self) -> Self:
        """Share storage without gradient tracking."""
        ref n = self.node[]
        return Self(ArcPointer(_Node(n.buf.copy(), n.device, n.shape.copy(), False)))

    def with_vjp(self, inputs: List[Self], backward: VJP[Self.dtype]) raises -> Self:
        """Attach a custom reverse rule to these values. The new node shares storage."""
        for x in inputs:
            if x.node[].device != self.node[].device:
                raise Error("custom op inputs must share the output device")
        return self._result(self.detach(), CUSTOM, inputs, vjp=backward)

    def to(self, device: Device) raises -> Self:
        if device == self.node[].device:
            return self.copy()
        return Self(self.values(), self.shape(), device, requires_grad=self.requires_grad())

    def cast[dt: DType](self) raises -> Tensor[dt]:
        var res = Tensor[dt].unsafe_empty(self.device(), self.shape())
        _copy(self.node[].device, res.unsafe_ptr(), self.unsafe_ptr(), self.numel())
        return res^

    def one_hot(self, classes: Int) raises -> Tensor[DType.float32]:
        """Integer class ids to a trailing one-hot axis."""
        var shape = self.shape()
        shape.append(classes)
        var res = Tensor[DType.float32].unsafe_empty(self.device(), shape^)
        var po, pl = res.unsafe_ptr(), self.unsafe_ptr()

        def body[w: Int, al: Int = 1](c: Coord) {var}:
            comptime for l in range(w):
                var i = Int(c[0]) + l
                po[unsafe_offset=i] = Float32(1) if Int(pl[unsafe_offset=i // classes]) == i % classes else Float32(0)

        self.node[].device.launch[Self.dtype, gpu_width=4](res.numel(), body)
        return res^

    def grad(self) raises -> Self:
        if case .some(g) = self.node[].grad:
            return Self(g.copy())
        raise Error("no gradient; call backward first")

    def zero_grad(self):
        self.node[].grad = None

    def _check_match(self, other: Self) raises:
        if self.node[].shape != other.node[].shape or self.node[].device != other.node[].device:
            raise Error("tensors must have the same shape and device")

    def assign(self, value: Self) raises:
        """Overwrite this tensor's storage in place; every handle sees it."""
        self._check_match(value)
        self._move[True](value, strides_for(self.node[].shape))

    # ------------------------------------------------------------ graph plumbing

    def _result(
        self, var res: Self, op: Int, parents: List[Self], var args: List[Int] = [], scale: Float64 = 0,
        *, vjp: Optional[VJP[Self.dtype]] = None, var indices: Optional[ArcPointer[_Node[.int32]]] = None,
    ) -> Self:
        ref n = res.node[]
        if n.device.grad_enabled():
            for p in parents:
                n.tracked = n.tracked or p.requires_grad()
        if n.tracked:
            n.op = op
            n.vjp = vjp
            n.indices = indices^
            n.args = args^
            n.scale = scale
            n.parents = [p.node.copy() for p in parents]
        return res^

    def _map[op: Int](self, other: Self) raises -> Self:
        return self.map[_apply[op, Self.dtype]](other)

    def _unary[op: Int](self, s: Self.S = 0, t: Self.S = 0) raises -> Self:
        # Unary operations preserve the dense layout, including scalar tails.
        var res = Self.unsafe_empty(self.node[].device, self.shape())
        self._unary_into[op](res, s, t)
        return res^

    def _unary_into[op: Int](self, res: Self, s: Self.S, t: Self.S) raises:
        var src, dst = self.unsafe_ptr(), res.unsafe_ptr()

        def body[w: Int, al: Int = 1](c: Coord) {var}:
            var i = Int(c[0])
            var x = src.unsafe_offset(i).unsafe_load[width=w]()
            dst.unsafe_offset(i).unsafe_store(_apply_unary[op](x, s, t))

        self.node[].device.launch[Self.dtype, gpu_width=4](res.numel(), body)

    # ------------------------------------------------------------ pointwise

    def __add__(self, other: Self) raises -> Self:
        return self._result(self._map[ADD](other), ADD, [self.copy(), other.copy()])

    def __sub__(self, other: Self) raises -> Self:
        return self._result(self._map[SUB](other), SUB, [self.copy(), other.copy()])

    def __mul__(self, other: Self) raises -> Self:
        return self._result(self._map[MUL](other), MUL, [self.copy(), other.copy()])

    def __truediv__(self, other: Self) raises -> Self:
        return self._result(self._map[DIV](other), DIV, [self.copy(), other.copy()])

    def affine(self, scale: Float64, shift: Float64 = 0) raises -> Self:
        """`self * scale + shift`."""
        var res = self._unary[AFFINE](scale.cast[Self.dtype](), shift.cast[Self.dtype]())
        return self._result(res^, AFFINE, [self.copy()], scale=scale)

    def affine_relu(self, scale: Float64, shift: Float64 = 0) raises -> Self:
        """Apply ReLU after an affine transformation in one pass."""
        var res = self._unary[AFFINE_RELU](scale.cast[Self.dtype](), shift.cast[Self.dtype]())
        return self._result(res^, AFFINE_RELU, [self.copy()], scale=scale)

    def affine_relu_into(self, dst: Self, scale: Float64, shift: Float64 = 0) raises:
        """Inference only. Overwrite an untracked output, reusing its storage."""
        if self.requires_grad() or dst.requires_grad():
            raise Error("affine_relu_into requires untracked tensors")
        self._check_match(dst)
        self._unary_into[AFFINE_RELU](dst, scale.cast[Self.dtype](), shift.cast[Self.dtype]())

    def add_relu(self, other: Self) raises -> Self:
        """Add broadcast-compatible tensors and apply ReLU in one pass."""
        return self._result(self._map[ADD_RELU](other), ADD_RELU, [self.copy(), other.copy()])

    def __mul__(self, scale: Float64) raises -> Self:
        return self.affine(scale)

    def __rmul__(self, scale: Float64) raises -> Self:
        return self.affine(scale)

    def __truediv__(self, scale: Float64) raises -> Self:
        return self.affine(1 / scale)

    def __add__(self, shift: Float64) raises -> Self:
        return self.affine(1, shift)

    def __radd__(self, shift: Float64) raises -> Self:
        return self.affine(1, shift)

    def __sub__(self, shift: Float64) raises -> Self:
        return self.affine(1, -shift)

    def __rsub__(self, value: Float64) raises -> Self:
        return self.affine(-1, value)

    def __neg__(self) raises -> Self:
        return self.affine(-1)

    def exp(self) raises -> Self:
        return self._result(self._unary[EXP](), EXP, [self.copy()])

    def log(self) raises -> Self:
        return self._result(self._unary[LOG](), LOG, [self.copy()])

    def sqrt(self) raises -> Self:
        return self._result(self._unary[SQRT](), SQRT, [self.copy()])

    def softplus(self) raises -> Self:
        return self._result(self._unary[SOFTPLUS](), SOFTPLUS, [self.copy()])

    def tanh(self) raises -> Self:
        return self._result(self._unary[TANH](), TANH, [self.copy()])

    def relu(self) raises -> Self:
        return self._result(self._unary[RELU](), RELU, [self.copy()])

    def square(self) raises -> Self:
        return self._result(self._unary[SQUARE](), SQUARE, [self.copy()])

    def eq(self, other: Self) raises -> Self:
        return self._map[EQ](other)

    def gt(self, other: Self) raises -> Self:
        return self._map[GT](other)

    def maximum(self, other: Self) raises -> Self:
        return self._result(self._map[MAXIMUM](other), MAXIMUM, [self.copy(), other.copy()])

    def map[f: def(Scalar[Self.dtype], Scalar[Self.dtype]) thin -> Scalar[Self.dtype]](self, other: Self) raises -> Self:
        """Untracked broadcast pointwise op from a user function; runs on any device."""
        ref a = self.node[]
        ref b = other.node[]
        if not (a.device == b.device):
            raise Error("tensors are on different devices")
        var res = Self.unsafe_empty(a.device, _broadcast(a.shape, b.shape))
        ref shape = res.node[].shape
        var po, pa, pb = res.unsafe_ptr(), ptr(a.buf), ptr(b.buf)
        var n, repeat = res.numel(), other.numel()
        var flat_a, flat_b = self.numel() == n, repeat == n
        if flat_a and (flat_b or repeat == 1 or shape[len(shape) - len(b.shape):] == b.shape[:]):
            # A matching suffix repeats contiguously, including a whole
            # position table broadcast over a batch.
            def dense[w: Int, al: Int = 1](c: Coord) {var}:
                var i = Int(c[0])
                var b = pb.unsafe_offset(i).unsafe_load[width=w]() if flat_b else _bias[w](pb, i, repeat)
                var out = pa.unsafe_offset(i).unsafe_load[width=w]()
                comptime for l in range(w):
                    out[l] = f(out[l], b[l])
                po.unsafe_offset(i).unsafe_store(out)

            a.device.launch[Self.dtype, gpu_width=4](n, dense)
            return res^

        var d = dims(shape)
        var sa, sb = strides_for(a.shape, shape), strides_for(b.shape, shape)
        def body[w: Int, al: Int = 1](c: Coord) {var}:
            comptime for l in range(w):
                var i = Int(c[0]) + l
                po[unsafe_offset=i] = f(
                    pa[unsafe_offset=i if flat_a else offset(i, d, sa)],
                    pb[unsafe_offset=i if flat_b else offset(i, d, sb)],
                )

        a.device.launch[Self.dtype](n, body)
        return res^

    # ------------------------------------------------------------ reductions

    def _fold[op: Int](self, axes: List[Int], scale: Float64 = 1) raises -> Self:
        """Untracked keepdim reduction. Apply a mean's scale only to the final sums."""
        ref shape = self.node[].shape
        var out_shape = shape.copy()
        var red_shape = List[Int](length=len(shape), fill=1)
        for a in axes:
            out_shape[a] = 1
            red_shape[a] = shape[a]
        var n_red, n_out = _size(red_shape), _size(out_shape)
        if n_red == 0:
            raise Error("reduction over an empty axis")

        def extent[reverse: Bool]() {imm} -> Int:
            var count = 1
            for i in range(len(shape)):
                var j = len(shape) - i - 1 if reverse else i
                if out_shape[j] != 1:
                    break
                count *= shape[j]
            return count

        if op == SUM and n_out > 1:
            if extent[False]() == n_red:
                var span = (1024 if 256 < n_red <= 1024 else 256) if self.node[].device.is_gpu else min(n_red, 128)
                var chunks = ceildiv(n_red, span)
                var sums = Self.unsafe_empty(self.device(), [chunks, n_out])
                var factor = scale.cast[Self.dtype]() if chunks == 1 else Self.S(1)
                _column_sum(self.node[].device, sums.node[].buf[], self.node[].buf[], n_red, n_out, span, factor)
                if chunks > 1:
                    sums = sums._fold[SUM]([0], scale)
                return sums.reshape(out_shape^)
            if len(shape) >= 3 and out_shape[1] == n_out and red_shape[0] > 1:
                # A channel sum is a row reduction over each spatial plane
                # followed by a column reduction over the batch.
                var planes = self.reshape([shape[0], n_out, -1])._fold[SUM]([2])
                return planes._fold[SUM]([0], scale).reshape(out_shape^)
        var parts = 1
        if n_red >= 4096:
            parts = max(1, min(n_red // 1024, (1 << 14) // max(n_out, 1)))
            parts = ceildiv(n_red, ceildiv(n_red, parts))
        var res = Self.unsafe_empty(self.device(), [n_out, parts])
        var factor = scale.cast[Self.dtype]() if parts == 1 else Self.S(1)
        if Self.dtype == .float32 and extent[True]() == n_red:
            ref a = self.node[].buf[]
            _row_fold[op](self.node[].device, res.node[].buf[], a, a, n_out, n_red, parts, scale=factor)
        else:
            _reduce[op](
                self.node[].device, res.node[].buf[], self.node[].buf[], n_out,
                dims(out_shape), dims(red_shape), strides_for(shape), n_red, parts, factor,
            )
        if parts > 1:
            res = res._fold[op]([1], scale)
        return res.reshape(out_shape^)

    def _axes(self, axis: Optional[Int]) raises -> List[Int]:
        return [_axis(axis.value(), self.ndim())] if axis else List[Int](range(self.ndim()))

    def _reduced[op: Int](self, axes: List[Int], keepdim: Bool, scale: Float64 = 1) raises -> Self:
        var res = self._result(self._fold[op](axes, scale), op, [self.copy()], scale=scale)
        if keepdim:
            return res^
        var shape = [self.node[].shape[i] for i in range(self.ndim()) if i not in axes]
        return res.reshape(shape^)

    def _sum(self, axes: List[Int], keepdim: Bool) raises -> Self:
        return self._reduced[SUM](axes, keepdim)

    def sum(self, axis: Optional[Int] = None, *, keepdim: Bool = False) raises -> Self:
        return self._sum(self._axes(axis), keepdim)

    def max(self, axis: Optional[Int] = None, *, keepdim: Bool = False) raises -> Self:
        return self._reduced[MAX](self._axes(axis), keepdim)

    def mean(self, axis: Optional[Int] = None, *, keepdim: Bool = False) raises -> Self:
        return self._mean(self._axes(axis), keepdim)

    def _mean(self, axes: List[Int], keepdim: Bool = True) raises -> Self:
        var count = _size([self.node[].shape[a] for a in axes])
        return self._reduced[SUM](axes, keepdim, 1 / Float64(count))

    # ------------------------------------------------------------ movement

    def reshape(self, var shape: List[Int]) raises -> Self:
        if -1 in shape:
            var infer = shape.index(-1)
            shape[infer] = 1
            shape[infer] = self.numel() // max(Self._checked_size(shape), 1)
        if Self._checked_size(shape) != self.numel():
            raise Error("reshape changes the element count")
        ref n = self.node[]
        var res = Self(ArcPointer(_Node(n.buf.copy(), n.device, shape^, False)))
        return self._result(res^, RESHAPE, [self.copy()])

    def flatten(self, start: Int = 1) raises -> Self:
        if start < 0 or start > self.ndim():
            raise Error("flatten start outside shape")
        return self.reshape(List(self.node[].shape[:start]) + [-1])

    def _move[write: Bool](self, block: Self, strides: Dims, base: Int = 0, scale: Self.S = 1) raises:
        """Gather with optional scaling, or scatter to disjoint positions in self."""
        var shape = dims(block.node[].shape)
        var scalar, n = self.numel() == 1, block.numel()
        if not n:
            return
        var data, flat = self.unsafe_ptr().unsafe_offset(base), block.unsafe_ptr()
        var src, dst = (flat, data) if write else (data, flat)
        if scale == 1 and strides == strides_for(block.node[].shape):
            return _copy(self.node[].device, dst, src, n)

        def transfer(i: Int, j: Int) {var}:
            comptime if write:
                data[unsafe_offset=j] = flat[unsafe_offset=i]
            else:
                flat[unsafe_offset=i] = data[unsafe_offset=j] * scale

        if not self.node[].device.is_gpu and not scalar:
            # Collapse the longest suffix whose addresses have constant
            # spacing. Decode the preceding axes only once per CPU run.
            var run, step = 1, 1
            for axis in reversed(range(MAX_RANK)):
                if shape[axis] == 1:
                    continue
                if run == 1:
                    step = strides[axis]
                if strides[axis] != step * run:
                    break
                run *= shape[axis]

            def rows(first: Int, last: Int) {var}:
                for row in range(first, last):
                    var i = row * run
                    var j = offset(i, shape, strides)
                    if step == 1 and scale == 1:
                        # SAFETY: nontrivial movements always have disjoint buffers.
                        unsafe_memcpy(dest=dst.unsafe_offset(j if write else i), src=src.unsafe_offset(i if write else j), count=run)
                    else:
                        for k in range(run):
                            transfer(i + k, j + k * step)

            return self.node[].device._chunks(n // run, run + 8, rows)

        if self.node[].device.is_gpu and shape[MAX_RANK - 1] % 4 == 0 and strides[MAX_RANK - 1] == 1:
            # One offset per four consecutive elements. Slices may start
            # at unaligned addresses, even if the inner run is a multiple of four.
            def vector[w: Int, al: Int = 1](c: Coord) {var}:
                var i = Int(c[0])
                var j = offset(i, shape, strides)
                var value = src.unsafe_offset(i if write else j).unsafe_load[width=w]()
                dst.unsafe_offset(j if write else i).unsafe_store(value if write else value * scale)

            return self.node[].device.launch[Self.dtype, gpu_width=4](n, vector)

        def body[w: Int, al: Int = 1](c: Coord) {var}:
            var start = Int(c[0])
            comptime if not write:
                if scalar:
                    flat.unsafe_offset(start).unsafe_store(SIMD[Self.dtype, w](data[] * scale))
                    return
            comptime for l in range(w):
                var i = start + l
                # SAFETY: the caller bounds the strided region within self.
                transfer(i, offset(i, shape, strides))

        self.node[].device.launch[Self.dtype](n, body)

    def _gather(self, var shape: List[Int], src: Dims, base: Int = 0) raises -> Self:
        var res = Self.unsafe_empty(self.device(), shape^)
        self._move[False](res, src, base)
        return res^

    def narrow(self, axis: Int, start: Int, length: Int) raises -> Self:
        """Take length consecutive entries from start along axis."""
        var a = _axis(axis, self.ndim())
        var shape = self.shape()
        if start < 0 or length < 0 or start > shape[a] - length:
            raise Error("slice out of range")
        var strides = strides_for(shape)
        var base = start * strides[MAX_RANK - self.ndim() + a]
        shape[a] = length
        return self._result(self._gather(shape^, strides, base), NARROW, [self.copy()], [base])

    def select(self, axis: Int, index: Int) raises -> Self:
        """Take one position and remove its axis."""
        var shape = self.shape()
        _ = shape.pop(_axis(axis, self.ndim()))
        return self.narrow(axis, index, 1).reshape(shape^)

    def split(self, size: Int, axis: Int = 0) raises -> List[Self]:
        """Split into blocks of at most size elements along axis."""
        if size <= 0:
            raise Error("split size must be positive")
        var n = self.node[].shape[_axis(axis, self.ndim())]
        return [self.narrow(axis, i, min(size, n - i)) for i in range(0, n, size)]

    @staticmethod
    def cat(parts: List[Self], axis: Int = 0) raises -> Self:
        """Concatenate along an existing axis."""
        if not parts:
            raise Error("cat needs at least one tensor")
        ref first = parts[0]
        var a = _axis(axis, first.ndim())
        var shape = first.shape()
        var total = 0
        for x in parts:
            if x.ndim() != first.ndim() or not (x.device() == first.device()):
                raise Error("cat needs matching ranks and devices")
            shape[a] = x.node[].shape[a]
            if shape != x.node[].shape:
                raise Error("cat shapes differ outside axis")
            if shape[a] > Int.max - total:
                raise Error("cat axis too large")
            total += shape[a]
        shape[a] = total
        var res = Self.unsafe_empty(first.device(), shape^)
        res._concatenate[True](parts, a)
        return first._result(res^, CAT, parts, [a])

    def _concatenate[write: Bool](self, parts: List[Self], axis: Int) raises:
        """Join disjoint slices or reverse the copy into their separate gradients."""
        if not self.numel():
            return
        var strides = strides_for(self.node[].shape)
        var inner = strides[MAX_RANK - self.ndim() + axis]
        var base = 0
        comptime if Self.dtype == .float32:
            if self.node[].device.is_gpu and inner % 4 == 0 and len(parts) > 1:
                # Flatten each input to rows. Four consecutive values
                # always belong to one row, even across unequal slices.
                var joined = rebind[Ptr[.float32]](self.unsafe_ptr())
                var width = self.node[].shape[axis] * inner

                def part(i: Int) raises {mut base, imm} -> _Span[_Slice]:
                    var n = parts[i].node[].shape[axis] * inner
                    var chunk = _Slice(rebind[Ptr[.float32]](parts[i].unsafe_ptr()), base, n)
                    base += n
                    return _Span[_Slice](chunk, parts[i].numel())

                def transfer[w: Int](chunk: _Slice, i: Int) {var}:
                    var row, col = divmod(i, chunk.width)
                    var a = chunk.ptr.unsafe_offset(i)
                    var b = joined.unsafe_offset(row * width + chunk.start + col)
                    comptime if write:
                        b.unsafe_store(a.unsafe_load[width=w]())
                    else:
                        a.unsafe_store(b.unsafe_load[width=w]())

                var i = 0
                while i < len(parts):
                    i = _apply_spans[4, _Slice](self.node[].device, i, len(parts), part, transfer)
                return
        for x in parts:
            self._move[write](x, strides, base)
            base += x.node[].shape[axis] * inner

    @staticmethod
    def stack(parts: List[Self], axis: Int = 0) raises -> Self:
        """Join equal shapes along a new axis."""
        var blocks = List[Self]()
        for x in parts:
            var shape = x.shape()
            shape.insert(_axis(axis, x.ndim() + 1), 1)
            blocks.append(x.reshape(shape^))
        return Self.cat(blocks, axis)

    def top_two(self) raises -> Tuple[Tensor[.int32], Self]:
        """Return last-axis IDs and scores in descending order, lower ID first on ties."""
        if self.ndim() == 0 or self.node[].shape[self.ndim() - 1] < 2:
            raise Error("top_two needs at least two scores per row")
        if self.numel() > Int(Int32.max) + 1:
            raise Error("top_two flat gather indices must fit in Int32")
        var shape = self.shape()
        var width = shape.pop()
        shape.append(2)
        var ids = Tensor[.int32].unsafe_empty(self.device(), shape.copy())
        var offsets = Tensor[.int32].unsafe_empty(self.device(), shape^)
        var src, local, flat = self.unsafe_ptr(), ids.unsafe_ptr(), offsets.unsafe_ptr()

        def body[w: Int, al: Int = 1](c: Coord) {var}:
            comptime for l in range(w):
                var row = Int(c[0]) + l
                var base = row * width
                # SAFETY: each row has at least two columns and owns two output slots.
                var first = Int(src[unsafe_offset=base + 1] > src[unsafe_offset=base])
                var second = 1 - first
                # Strict comparisons keep earlier IDs ahead of equal scores.
                for j in range(2, width):
                    var score = src[unsafe_offset=base + j]
                    if score > src[unsafe_offset=base + first]:
                        second = first
                        first = j
                    elif score > src[unsafe_offset=base + second]:
                        second = j
                local[unsafe_offset=2 * row] = Int32(first)
                local[unsafe_offset=2 * row + 1] = Int32(second)
                flat[unsafe_offset=2 * row] = Int32(base + first)
                flat[unsafe_offset=2 * row + 1] = Int32(base + second)

        self.node[].device.launch[Self.dtype](self.numel() // width, body, cost=width)
        # Gather saves the flat indices for scatter-add in backward.
        return ids^, self.reshape([-1]).gather(offsets)

    def gather(self, indices: Tensor[.int32], axis: Int = 0) raises -> Self:
        """Replace one axis by the entire index shape. Out-of-range IDs read as zero."""
        return self._indexed[False](indices, axis, 0)

    def scatter_add(self, indices: Tensor[.int32], size: Int, axis: Int = 0) raises -> Self:
        """Adjoint of gather. Sum into an axis of length size, ignoring out-of-range IDs.
        The axis is relative to the output rank.
        """
        return self._indexed[True](indices, axis, size)

    def _indexed[scatter: Bool](self, indices: Tensor[.int32], axis: Int, size: Int) raises -> Self:
        if not (indices.device() == self.device()) or size < 0:
            raise Error("indexing needs matching devices and a nonnegative axis size")
        var shape = self.shape()
        var span = indices.ndim() if scatter else 1
        var a = _axis(axis, self.ndim() - span + 1)
        var extent = size
        var inner = 1
        for i in range(a + span, self.ndim()):
            inner *= shape[i]
        var res: Self
        comptime if scatter:
            for d in indices.node[].shape:
                if shape.pop(a) != d:
                    raise Error("scatter source does not match index shape")
            shape.insert(a, size)
            res = Self.full(shape^, 0, self.device())
        else:
            extent = shape.pop(a)
            for d in reversed(indices.node[].shape):
                shape.insert(a, d)
            res = Self.unsafe_empty(self.device(), shape^)

        # Both directions traverse [outer, count, inner] and address [outer, extent, inner].
        var count = indices.numel()
        var ids = indices.unsafe_ptr()
        var src, dst = self.unsafe_ptr(), res.unsafe_ptr()

        def transfer[width: Int](i: Int) {var}:
            var row, column = divmod(i, inner)
            # SAFETY: empty blocks never launch. Check IDs before forming
            # offsets. Vectors are contained in a single contiguous row.
            var k = Int(ids[unsafe_offset=row % count])
            if k < 0 or k >= extent:
                comptime if not scatter:
                    dst.unsafe_offset(i).unsafe_store(SIMD[Self.dtype, width](0))
                return
            var j = (row // count * extent + k) * inner + column
            comptime if scatter:
                _ = Atomic[Self.S].fetch_add[ordering=Ordering.relaxed](dst.unsafe_offset(j), src[unsafe_offset=i])
            else:
                dst.unsafe_offset(i).unsafe_store(src.unsafe_offset(j).unsafe_load[width=width]())

        def body[w: Int, al: Int = 1](c: Coord) {var}:
            comptime for l in range(w):
                transfer[1](Int(c[0]) + l)

        var n = self.numel() if scatter else res.numel()
        comptime lanes = simd_width_of[Self.dtype]()
        if not self.node[].device.is_gpu and n and inner >= lanes and (not scatter or inner % lanes == 0):
            comptime if not scatter:
                # Decode one ID per row, even when the row has a scalar tail.
                def copy_rows(first: Int, stop: Int) {imm}:
                    for row in range(first, stop):
                        var k = Int(ids[unsafe_offset=row % count])
                        var out = dst.unsafe_offset(row * inner)
                        if 0 <= k < extent:
                            var start = (row // count * extent + k) * inner
                            unsafe_memcpy(dest=out, src=src.unsafe_offset(start), count=inner)
                        else:
                            for j in range(inner):
                                out[unsafe_offset=j] = 0

                self.node[].device._chunks(n // inner, inner + 8, copy_rows)
            else:
                # Own an independent stripe across all IDs, so duplicates
                # add in input order without atomics or a temporary table.
                def stripe[w: Int, al: Int = 1](c: Coord) {var}:
                    var outer, col = divmod(Int(c[0]), inner)
                    for row in range(count):
                        var k = Int(ids[unsafe_offset=row])
                        if 0 <= k < extent:
                            var out = dst.unsafe_offset((outer * extent + k) * inner + col)
                            var x = src.unsafe_offset((outer * count + row) * inner + col)
                            out.unsafe_store(out.unsafe_load[width=w]() + x.unsafe_load[width=w]())

                self.node[].device.launch[Self.dtype](n // count, stripe, cost=count)
        elif not scatter and self.node[].device.is_gpu and inner % 4 == 0:
            def vector[w: Int, al: Int = 1](c: Coord) {var}:
                transfer[w](Int(c[0]))
            self.node[].device.launch[Self.dtype, gpu_width=4](res.numel(), vector)
        else:
            self.node[].device.launch[Self.dtype](n, body)
        return self._result(res^, SCATTER if scatter else GATHER, [self.copy()], [a], indices=indices.node.copy())

    def permute(self, order: List[Int]) raises -> Self:
        if len(order) != self.ndim():
            raise Error("permute needs one entry per axis")
        var shape = List[Int]()
        var base, src = strides_for(self.node[].shape), Dims(0)
        var off, seen = MAX_RANK - self.ndim(), 0
        for i in range(len(order)):
            var a = _axis(order[i], self.ndim())
            if seen & (1 << a):
                raise Error("duplicate axis in permutation")
            seen |= 1 << a
            shape.append(self.node[].shape[a])
            src[off + i] = base[off + a]
        return self._result(self._gather(shape^, src), PERMUTE, [self.copy()], order.copy())

    def transpose(self, a: Int = -2, b: Int = -1) raises -> Self:
        var order = List[Int](range(self.ndim()))
        order.swap_elements(_axis(a, self.ndim()), _axis(b, self.ndim()))
        return self.permute(order)

    def expand(self, var shape: List[Int]) raises -> Self:
        if _broadcast(self.node[].shape, shape) != shape:
            raise Error("cannot expand to requested shape")
        var src = strides_for(self.node[].shape, shape)
        return self._result(self._gather(shape^, src), EXPAND, [self.copy()])

    def _sum_to(self, shape: List[Int]) raises -> Self:
        """Sum broadcast axes away so the result has `shape` (untracked)."""
        if self.node[].shape == shape:
            return self.copy()
        if self.numel() == 0:
            return Self.full(shape.copy(), 0, self.device())
        var axes = _folded_axes(self.node[].shape, shape)
        return self._fold[SUM](axes).reshape(shape.copy()) if axes else self.reshape(shape.copy())

    # ------------------------------------------------------------ linear algebra

    def matmul[compute: DType = .float32](
        self, other: Self, *, transpose_a: Bool = False, transpose_b: Bool = False, bias: Optional[Self] = None,
    ) raises -> Self where Self.dtype == DType.float32:
        """Multiply vectors or matrices, broadcasting any leading batch axes.
        Bias may be a vector of shape [N] or a residual matching
        the full matrix output. Both are added in FP32, even with BF16 inputs.
        """
        comptime assert compute in (DType.float32, DType.bfloat16)
        if not (self.device() == other.device()):
            raise Error("matmul needs matching devices")
        ref a = self.node[].shape
        ref b = other.node[].shape
        if not a or not b or (len(a) == 1 and transpose_a) or (len(b) == 1 and transpose_b):
            raise Error("matmul needs vectors or matrices. Only matrices can be transposed")
        if len(a) == 1 or len(b) == 1:
            if bias and bias.value().ndim() != 1:
                raise Error("vector products require a one-dimensional bias")
            var x = self.reshape([1, a[0]]) if len(a) == 1 else self.copy()
            var w = other.reshape([b[0], 1]) if len(b) == 1 else other.copy()
            var y = x.matmul[compute](w, transpose_a=transpose_a, transpose_b=transpose_b, bias=bias)
            var shape = y.shape()
            if len(a) == 1:
                _ = shape.pop(len(shape) - 2)
            if len(b) == 1:
                _ = shape.pop()
            return y.reshape(shape^)
        # A shared weight sees one contiguous matrix of rows. Keep the
        # original parent so sibling projections accumulate into the same node.
        var shared = len(b) == 2 and len(a) > 2 and not transpose_a
        var r, s = len(a) - 2, len(b) - 2
        var m, k = (a[r + 1], a[r]) if transpose_a else (a[r], a[r + 1])
        var n = b[s] if transpose_b else b[s + 1]
        if (b[s + 1] if transpose_b else b[s]) != k:
            raise Error("matmul shapes do not match")
        if not shared and a[:r] != b[:s]:
            var batch = _broadcast(List(a[:r]), List(b[:s]))
            var x = self.expand(batch + List(a[r:])) if a[:r] != batch[:] else self.copy()
            var w = other.expand(batch + List(b[s:])) if b[:s] != batch[:] else other.copy()
            return x.matmul[compute](w, transpose_a=transpose_a, transpose_b=transpose_b, bias=bias)
        var inputs: List[Self] = [self.copy(), other.copy()]
        var shape = self.shape()
        shape[r], shape[r + 1] = m, n
        if shared:
            m = _size(List(a[:r + 1]))
        if case .some(extra) = bias:
            var column = extra.ndim() == 1 and extra.numel() == n
            if (not column and extra.node[].shape != shape) or extra.device() != self.device():
                raise Error("matmul needs a column bias or a matching residual on the same device")
            inputs.append(extra.copy())
        var res = Self.unsafe_empty(self.device(), shape^) if k else Self.full(shape^, 0, self.device())
        comptime F32 = Tensor[DType.float32]
        var combined = k and res.numel() and _matmul[compute](
            rebind[List[F32]](inputs), rebind[F32](res), transpose_a, transpose_b, m, n, k,
        )
        if bias and not combined:
            res = res._map[ADD](inputs[2])
        return self._result(res^, CUSTOM, inputs,
                            [Int(transpose_a), Int(transpose_b), m], vjp=_matmul_adjoint[compute, Self.dtype])

    def _grouped_matmul(
        self, weights: Self, offsets: Tensor[.int32]
    ) raises -> Self where Self.dtype == DType.float32:
        """Packed rows times one matrix per range produced by ExpertRoutes."""
        ref shape = weights.node[].shape
        if self.ndim() != 2 or len(shape) != 3 or shape[1] != self.node[].shape[1] or min(shape[1], shape[2]) < 1:
            raise Error("grouped matmul needs [rows, k] and [experts, k, n]")
        if offsets.ndim() != 1 or offsets.numel() != shape[0] + 1 or not shape[0]:
            raise Error("grouped matmul needs one range per expert")
        if not (self.device() == weights.device() and self.device() == offsets.device()):
            raise Error("grouped matmul needs matching devices")
        var res = _grouped_product[False, False](self, weights, offsets)
        return self._result(res^, GROUPED, [self.copy(), weights.copy()], indices=offsets.node.copy())

    def __matmul__(self, other: Self) raises -> Self where Self.dtype == DType.float32:
        return self.matmul(other)

    def im2col(self, kernel: Tuple[Int, Int], stride: Int = 1, padding: Int = 0, dilation: Int = 1) raises -> Self:
        """`[N, C, H, W]` to patch rows `[N*OH*OW, C*KH*KW]`."""
        ref s = self.node[].shape
        if len(s) != 4:
            raise Error("im2col needs NCHW input")
        var kh, kw = kernel
        if min(kh, kw, stride, dilation) < 1 or padding < 0:
            raise Error("invalid patch size, stride, dilation or padding")
        var oh = (s[2] + 2 * padding - dilation * (kh - 1) - 1) // stride + 1
        var ow = (s[3] + 2 * padding - dilation * (kw - 1) - 1) // stride + 1
        if oh < 1 or ow < 1:
            raise Error("patch does not fit the padded input")
        var g: List[Int] = [s[0], s[1], s[2], s[3], kh, kw, stride, padding, dilation, oh, ow]
        var res = Self.unsafe_empty(self.device(), [s[0] * oh * ow, s[1] * kh * kw])
        _im2col(self.node[].device, res.node[].buf[], self.node[].buf[], g)
        return self._result(res^, IM2COL, [self.copy()], g^)

    # ------------------------------------------------------------ autograd

    def backward(self) raises:
        """Differentiate a scalar with unit incoming gradient."""
        if self.numel() != 1:
            raise Error("backward on a nonscalar needs an incoming gradient")
        self.backward(Self.full(self.shape(), 1, self.device()))

    def backward(self, gradient: Self) raises:
        """Accumulate a vector–Jacobian product into the tracked leaves."""
        self._check_match(gradient)
        if not self.node[].tracked:
            raise Error("backward on an untracked tensor")
        if self.node[].op == LEAF:
            if case .some(prior) = self.node[].grad:
                self.node[].grad = Self(prior.copy())._map[ADD](gradient).node.copy()
            else:
                self.node[].grad = gradient._unary[AFFINE](1).node.copy()
            return
        var order = List[ArcPointer[_Node[Self.dtype]]]()
        var held = Set[Int](Int(Pointer(to=gradient.node[].buf[])))
        _topo(self.node, order, held)
        for n in order:
            n[].visited = False
            if n[].op != LEAF:
                n[].grad = None
        self.node[].grad = gradient.detach().node.copy()
        for i in reversed(range(len(order))):
            ref node = order[i]
            if node[].op == LEAF or not node[].grad:
                continue
            var g = Self(node[].grad.value().copy())
            var parents = [Self(p.copy()).detach() if p[].tracked else Self(p.copy()) for p in node[].parents]
            var backward_fn = node[].vjp.or_else(_adjoint[Self.dtype])
            var grads = backward_fn(Self(node.copy()), g, parents)
            if len(grads) != len(parents):
                raise Error("a VJP needs one gradient entry per input")
            for j in range(len(parents)):
                ref p = node[].parents[j][]
                if not p.tracked or not grads[j]:
                    continue
                var update = grads[j].value().copy()
                if update.requires_grad() or update.node[].shape != p.shape or update.node[].device != p.device:
                    raise Error("a VJP must return untracked gradients matching each input")
                if case .some(prior) = p.grad:
                    update = Self(prior.copy())._map[ADD](update)
                elif p.op == LEAF and held.insert(Int(Pointer(to=update.node[].buf[]))):
                    # Mutable leaf gradients must be separate from inputs, seeds and each other.
                    update = update._unary[AFFINE](1)
                p.grad = update.node.copy()
            node[].grad = None


@inline(.always)
def _product_terms[compute: DType, w: SIMDLength](
    a: SIMD[.float32, w], b: SIMD[.float32, w],
) -> SIMD[.float32, w]:
    comptime if compute == .bfloat16:
        return a.cast[.bfloat16]().cast[.float32]() * b.cast[.bfloat16]().cast[.float32]()
    return a * b


def _matmul[compute: DType](
    inputs: List[Tensor[.float32]], res: Tensor[.float32], ta: Bool, tb: Bool, m: Int, n: Int, k: Int,
) raises -> Bool:
    ref a = inputs[0]
    var batches = res.numel() // (m * n)
    ref d = a.node[].device
    ref x = a.node[].buf[]
    ref y = inputs[1].node[].buf[]
    ref z = res.node[].buf[]
    var bias = inputs[2].node[].buf.copy() if len(inputs) == 3 else Optional[ArcPointer[DeviceBuffer[.float32]]]()
    if m == 1 and tb and (d.is_gpu or simd_width_of[DType.float32]() >= 8 or n * k < 16384):
        _row_fold[MUL, combine=_product_terms[compute, ...]](d, z, y, x, n * batches, k, 1, n, bias=bias)
        return Bool(bias)
    comptime for i in range(4):
        comptime left, right = (i & 2) != 0, (i & 1) != 0
        if ta == left and tb == right:
            comptime if compute == .bfloat16:
                comptime if gpu_target_available() and default_accelerator()._is_sm_8x_or_newer():
                    if d.is_gpu and bf16_gemm[left, right](d, x, y, z, m, n, k, batches, bias):
                        return Bool(bias)
                # Preserve input rounding when native execution is unavailable.
                var rounded: List[Tensor[.float32]] = [a._unary[ROUND_BF16](), inputs[1]._unary[ROUND_BF16]()]
                return _matmul[.float32](rounded, res, ta, tb, m, n, k)
            return gemm[left, right](d, x, y, z, m, n, k, batches, bias)
    return False


def _grouped_product[ta: Bool, tb: Bool, dt: DType](
    a: Tensor[dt], b: Tensor[dt], offsets: Tensor[.int32]
) raises -> Tensor[dt] where dt == DType.float32:
    var groups = offsets.numel() - 1
    var rows, width = a.node[].shape[0], a.node[].shape[1]
    var n = b.node[].shape[1 if ta or tb else 2]
    # Empty experts still receive an explicit zero weight gradient.
    var res = Tensor[dt].full([groups, width, n], 0, a.device()) if ta else (
        Tensor[dt].unsafe_empty(a.device(), [rows, n])
    )
    comptime Buf = DeviceBuffer[.float32]
    grouped_gemm[ta, tb](
        a.node[].device, rebind[Buf](a.node[].buf[]), rebind[Buf](b.node[].buf[]), rebind[Buf](res.node[].buf[]),
        offsets.node[].buf[], groups, rows, width, n,
    )
    return res^


def _adjoint[dt: DType](
    res: Tensor[dt], g: Tensor[dt], p: List[Tensor[dt]]
) raises -> List[Optional[Tensor[dt]]]:
    """Gradients of one node's parents given the node's output gradient `g`."""
    var op = res.node[].op
    ref args = res.node[].args
    ref a = p[0]
    ref parents = res.node[].parents
    if op in (ADD, ADD_RELU, SUB, MUL, DIV, MAXIMUM):
        var seed = res._map[RELU_BACK](g) if op == ADD_RELU else g.copy()
        var grads = List[Optional[Tensor[dt]]](length=2, fill=None)
        comptime for j in range(2):
            if parents[j][].tracked:
                var dx = seed.copy()
                if op == MUL:
                    dx = dx._map[MUL](p[1 - j])
                elif op == MAXIMUM:
                    dx = dx._map[MUL](p[j]._map[MAX_SHARE](p[1 - j]))
                elif op == DIV:
                    comptime if j:
                        dx = dx._map[MUL](res)
                    dx = dx._map[DIV](p[1])
                dx = dx._sum_to(p[j].node[].shape)
                grads[j] = -dx if j and (op == SUB or op == DIV) else dx^
        return grads^
    if op == AFFINE or op == AFFINE_RELU:
        var seed = res._map[RELU_BACK](g) if op == AFFINE_RELU else g.copy()
        return [seed._unary[AFFINE](res.node[].scale.cast[dt]())]
    if op == SQUARE:
        return [g._map[SQUARE_BACK](a)]
    if op == LOG:
        return [g._map[DIV](a)]
    # These derivatives depend only on the saved output and the upstream gradient.
    comptime rules = ((EXP, MUL), (SQRT, SQRT_BACK), (SOFTPLUS, SOFTPLUS_BACK), (TANH, TANH_BACK), (RELU, RELU_BACK))
    comptime for i in range(len(rules)):
        if op == rules[i][0]:
            return [res._map[rules[i][1]](g)]
    if op == SUM:
        var dx = Tensor[dt].unsafe_empty(a.device(), a.shape())
        var strides = strides_for(res.node[].shape, a.node[].shape)
        g._move[False](dx, strides, scale=res.node[].scale.cast[dt]())
        return [dx^]
    if op == MAX:
        var hit = a._map[EQ](res)
        var count = hit._fold[SUM](_folded_axes(a.node[].shape, res.node[].shape))
        return [hit._map[MUL](g._map[DIV](count))]
    if op == RESHAPE:
        return [g.reshape(a.shape())]
    if case .some(saved) = res.node[].indices:
        var ids = Tensor[.int32](saved.copy())
        comptime if dt == .float32:
            if op == GROUPED:
                return [
                    _grouped_product[False, True](g, p[1], ids) if parents[0][].tracked else Optional[Tensor[dt]](),
                    _grouped_product[True, False](a, g, ids) if parents[1][].tracked else Optional[Tensor[dt]](),
                ]
        if op == GATHER:
            return [g.scatter_add(ids, a.node[].shape[args[0]], args[0])]
        return [g.gather(ids, args[0])]
    if op == NARROW:
        var gx = Tensor[dt].full(a.shape(), 0, a.device())
        gx._move[True](g, strides_for(a.node[].shape), args[0])
        return [gx^]
    if op == CAT:
        var blocks = [Tensor[dt].unsafe_empty(g.device(), x.shape()) for x in p]
        g._concatenate[False](blocks, args[0])
        return [Optional[Tensor[dt]](x.copy()) for x in blocks]
    if op == PERMUTE:
        var inverse = List[Int](length=len(args), fill=0)
        for i in range(len(args)):
            inverse[args[i] + len(args) if args[i] < 0 else args[i]] = i
        return [g.permute(inverse)]
    if op == EXPAND:
        return [g._sum_to(a.node[].shape)]
    if op == IM2COL:
        var gx = Tensor[dt].unsafe_empty(a.device(), a.shape())
        _col2im(a.node[].device, gx.node[].buf[], g.node[].buf[], args)
        return [gx^]
    raise Error("no adjoint for op")


def _folded_axes(full: List[Int], kept: List[Int]) -> List[Int]:
    var lead = len(full) - len(kept)
    return [i for i in range(len(full)) if full[i] != 1 and (i < lead or kept[i - lead] == 1)]


def _matmul_adjoint[compute: DType, dt: DType](
    res: Tensor[dt], g: Tensor[dt], inputs: List[Tensor[dt]]
) raises -> List[Optional[Tensor[dt]]] where dt == DType.float32:
    ref a = inputs[0]
    ref b = inputs[1]
    ref node = res.node[]
    var ta, tb = Bool(node.args[0]), Bool(node.args[1])
    var grads = List[Optional[Tensor[dt]]](length=len(inputs), fill=None)

    def product(i: Int, x: Tensor[dt], w: Tensor[dt], left: Bool, right: Bool) raises {imm} -> Tensor[dt]:
        # Read any earlier contribution as the FP32 residual. The product
        # owns fresh storage, so references to the old gradient stay valid.
        ref p = node.parents[i][]
        var prior = Optional[Tensor[dt]]()
        if case .some(old) = p.grad:
            prior = Tensor[dt](old.copy())
        var result = x.matmul[compute](w, transpose_a=left, transpose_b=right, bias=prior)
        # Consume it once, even when both operands are the same node.
        # The normal backward loop installs the new gradient.
        p.grad = None
        return result^

    if node.parents[0][].tracked:
        grads[0] = product(0, b, g, tb, True) if ta else product(0, g, b, False, not tb)
    if node.parents[1][].tracked:
        var x, dy = a.copy(), g.copy()
        if a.ndim() > b.ndim():
            # Only the shared weight gradient contracts all leading axes.
            var rows = node.args[2]
            x = a.reshape([rows, a.node[].shape[a.ndim() - 1]])
            dy = g.reshape([rows, g.node[].shape[g.ndim() - 1]])
        grads[1] = product(1, dy, x, True, ta) if tb else product(1, x, dy, not ta, False)
    if len(inputs) == 3 and node.parents[2][].tracked:
        grads[2] = g._sum_to(inputs[2].node[].shape)
    return grads^
