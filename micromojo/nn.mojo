"""Layers and losses composed from tensor ops (tinygrad semantics)."""

from std.atomic import Atomic, Ordering
from std.math import ceil, sqrt
from layout import Coord
from ._attention import _WIDE_CPU, online
from ._rows import L2, LAYER, LOG_PROBS, PROBS, RMS, nll, normalize
from .device import Device, strides_for
from .random import RNG
from .fusion import Binary, Dual, fused
from .tensor import CUSTOM, Tensor, _broadcast, _split_index

comptime F32 = Tensor[DType.float32]
comptime _Bias = def(F32, F32) thin raises -> F32


struct Linear(Copyable):
    """`x @ weight.T + bias` with `weight: [out, in]`, uniform(±1/√in) init."""

    var weight: F32
    var bias: F32

    def __init__(out self, in_features: Int, out_features: Int, device: Device, mut rng: RNG) raises:
        var bound = 1 / sqrt(Float64(in_features))
        self.weight = rng.uniform([out_features, in_features], -bound, bound, device)
        self.bias = rng.uniform([out_features], -bound, bound, device)

    def __call__[compute: DType = .float32](self, x: F32) raises -> F32:
        return x.matmul[compute](self.weight, transpose_b=True, bias=self.bias.copy())

    def __call__[compute: DType = .float32, *, combine: _Bias](self, x: F32) raises -> F32:
        return combine(x.matmul[compute](self.weight, transpose_b=True), self.bias)

    def parameters(self) -> List[F32]:
        return [self.weight.copy(), self.bias.copy()]


struct Embedding(Copyable):
    """Look up one trainable row per Int32 ID, appending a feature axis."""

    var weight: F32

    def __init__(out self, vocab_size: Int, width: Int, device: Device, mut rng: RNG) raises:
        var bound = 1 / sqrt(Float64(width))
        self.weight = rng.uniform([vocab_size, width], -bound, bound, device)

    def __call__(self, ids: Tensor[.int32]) raises -> F32:
        return self.weight.gather(ids)

    def parameters(self) -> List[F32]:
        return [self.weight.copy()]


struct ExpertRoutes(Movable):
    """Top-two assignments grouped by expert for logits[tokens, experts].

    Expert e owns [offsets[e], offsets[e + 1]). Order within a range is
    unspecified. Each token occurs twice with normalized, tracked weights.
    """

    var token_ids: Tensor[.int32]
    var weights: F32
    var offsets: Tensor[.int32]

    def __init__(out self, logits: F32) raises:
        comptime I32 = Tensor[.int32]
        if logits.ndim() != 2:
            raise Error("expert routing needs a matrix of token logits")
        var experts = logits.shape()[1]
        var pair = logits.top_two()
        ref ids = pair[0]
        var count = ids.numel()
        if count > Int(Int32.max):
            raise Error("expert offsets must fit in Int32")
        var device = logits.device()
        var counts = I32.full(ids.shape(), 1, device).scatter_add(ids, experts)
        var offsets = I32.unsafe_empty(device, [experts + 1])
        var cursor, starts = counts.unsafe_ptr(), offsets.unsafe_ptr()

        # Scan the small expert axis once. Reuse counts as write cursors.
        def prefix[w: Int, al: Int = 1](c: Coord) {var}:
            var total: Int32 = 0
            # SAFETY: offsets has one extra entry for the exclusive end.
            for e in range(experts):
                var n = cursor[unsafe_offset=e]
                starts[unsafe_offset=e] = total
                cursor[unsafe_offset=e] = total
                total += n
            starts[unsafe_offset=experts] = total

        device.launch(1, prefix)
        var tokens = I32.unsafe_empty(device, [count])
        var order = I32.unsafe_empty(device, [count])
        var expert, token, index = ids.unsafe_ptr(), tokens.unsafe_ptr(), order.unsafe_ptr()

        def pack[w: Int, al: Int = 1](c: Coord) {var}:
            comptime for l in range(w):
                var i = Int(c[0]) + l
                # SAFETY: top_two emits valid IDs. Each increment reserves
                # one unique slot in the range counted for this expert.
                var e = Int(expert[unsafe_offset=i])
                var slot = Int(Atomic[Int32].fetch_add[ordering=Ordering.relaxed](cursor.unsafe_offset(e), 1))
                token[unsafe_offset=slot] = Int32(i // 2)
                index[unsafe_offset=slot] = Int32(i)

        device.launch(count, pack)
        _ = counts^  # Keep the cursor buffer alive through the launch.
        self.token_ids = tokens^
        self.offsets = offsets^
        self.weights = softmax(pair[1]).reshape([-1]).gather(order)

    def matmul(self, rows: F32, weights: List[F32]) raises -> F32:
        """Apply each expert matrix only to its packed rows."""
        if rows.ndim() != 2 or rows.shape()[0] != self.token_ids.numel():
            raise Error("expected one row per expert assignment")
        return rows._grouped_matmul(F32.stack(weights), self.offsets)


@fieldwise_init
struct Conv2d(Copyable):
    """NCHW convolution using one GEMM, with im2col for patch extraction when needed."""

    var weight: F32
    var bias: F32
    var stride: Int
    var padding: Int
    var dilation: Int

    def __init__(
        out self, in_channels: Int, out_channels: Int, kernel_size: Int,
        device: Device, mut rng: RNG, *, stride: Int = 1, padding: Int = 0, dilation: Int = 1,
    ) raises:
        var bound = 1 / sqrt(Float64(in_channels * kernel_size * kernel_size))
        self.weight = rng.uniform([out_channels, in_channels, kernel_size, kernel_size], -bound, bound, device)
        self.bias = rng.uniform([out_channels], -bound, bound, device)
        self.stride, self.padding, self.dilation = stride, padding, dilation

    def __call__[compute: DType = .float32, *, combine: _Bias = F32.__add__, nhwc_output: Bool = False](self, x: F32) raises -> F32:
        ref s = x.node[].shape
        ref w = self.weight.node[].shape
        if len(s) != 4 or len(w) != 4 or s[1] != w[1] or self.stride < 1 or self.dilation < 1 or self.padding < 0:
            raise Error("Conv2d needs compatible NCHW inputs, positive stride and dilation and nonnegative padding")
        # For a single image, pointwise convolution is already a matrix
        # product in NCHW order. No patch extraction or output transpose.
        if not nhwc_output and s[0] == w[2] == w[3] == 1 and self.stride == 1 and self.padding == 0:
            var y = self.weight.reshape([w[0], w[1]]).matmul[compute](x.reshape([s[1], s[2] * s[3]]))
            return combine(y.reshape([1, w[0], s[2], s[3]]), self.bias.reshape([1, w[0], 1, 1]))
        var oh = (s[2] + 2 * self.padding - self.dilation * (w[2] - 1) - 1) // self.stride + 1
        var ow = (s[3] + 2 * self.padding - self.dilation * (w[3] - 1) - 1) // self.stride + 1
        var cols = x.im2col((w[2], w[3]), self.stride, self.padding, self.dilation)
        var y = cols.matmul[compute](self.weight.reshape([w[0], -1]), transpose_b=True)
        var result = combine(y, self.bias).reshape([s[0], oh, ow, w[0]])
        return result^ if nhwc_output else result.permute([0, 3, 1, 2])

    def parameters(self) -> List[F32]:
        return [self.weight.copy(), self.bias.copy()]


def _pool[reverse: Bool, nhwc: Bool](x: F32, y: F32, dy: F32, dx: F32) raises:
    """A disjoint 2x2 window owns its four gradient destinations. Split ties as in max."""
    var width, depth = y.node[].shape[3] * 2, y.node[].shape[1] if nhwc else 1
    var plane = y.node[].shape[2] * y.node[].shape[3]
    var src, outp = x.unsafe_ptr(), y.unsafe_ptr()
    var seed, grad = dy.unsafe_ptr(), dx.unsafe_ptr()

    def body[w: Int, al: Int = 1](c: Coord) {var}:
        comptime for lane in range(w):
            var pos, ch = _split_index(Int(c[0]) + lane, depth)
            var flat = (2 * pos + (2 * pos // width) * width) * depth + ch
            var i = pos
            comptime if nhwc:
                var image, pixel = _split_index(pos, plane)
                i = (image * depth + ch) * plane + pixel
            var values = SIMD[.float32, 4](0)
            comptime for j in range(4):
                values[j] = src[unsafe_offset=flat + (j // 2 * width + j % 2) * depth]
            comptime if reverse:
                var mask = values.eq(SIMD[.float32, 4](outp[unsafe_offset=i])).cast[.float32]()
                var g = seed[unsafe_offset=i] / mask.reduce_add()
                comptime for j in range(4):
                    grad[unsafe_offset=flat + (j // 2 * width + j % 2) * depth] = mask[j] * g
            else:
                outp[unsafe_offset=i] = values.reduce_max()

    x.node[].device.launch(y.numel(), body, 4)


def _pool_back[nhwc: Bool](y: F32, dy: F32, parents: List[F32]) raises -> List[Optional[F32]]:
    var dx = F32.unsafe_empty(y.device(), parents[0].shape())
    _pool[True, nhwc](parents[0], y, dy, dx)
    return [dx^]


def max_pool2d[dt: DType, *, nhwc_input: Bool = False](x: Tensor[dt], kernel: Int = 2, stride: Int = 0) raises -> Tensor[dt]:
    var s = x.shape()
    if nhwc_input and len(s) == 4:
        s = [s[0], s[3], s[1], s[2]]
    if len(s) != 4 or kernel < 1 or stride < 0 or min(s[2], s[3]) < kernel:
        raise Error("max_pool2d needs a rank-four input and a valid kernel and stride")
    var step = stride if stride else kernel
    var oh, ow = (s[2] - kernel) // step + 1, (s[3] - kernel) // step + 1
    comptime if dt == .float32:
        if kernel == 2 and step == 2 and s[2] % 2 == 0 and s[3] % 2 == 0:
            var y = F32.unsafe_empty(x.device(), [s[0], s[1], oh, ow])
            ref a = rebind[F32](x)
            _pool[False, nhwc_input](a, y, y, a)
            return rebind[Tensor[dt]](a._result(y^, CUSTOM, [a.copy()], vjp=_pool_back[nhwc_input])).copy()
    var images = x.permute([0, 3, 1, 2]) if nhwc_input else x.copy()
    var windows = images.reshape([s[0] * s[1], 1, s[2], s[3]]).im2col((kernel, kernel), step)
    return windows.max(1).reshape([s[0], s[1], oh, ow])


def _probabilities[kind: Int, dt: DType](x: Tensor[dt], axis: Int = -1) raises -> Tensor[dt]:
    comptime if dt == .float32:
        if x.ndim() and (axis == -1 or axis == x.ndim() - 1):
            return rebind[Tensor[dt]](normalize[kind](rebind[F32](x))).copy()
    var shifted = x - x.detach().max(axis, keepdim=True)
    var weights = shifted.exp()
    var total = weights.sum(axis, keepdim=True)
    return shifted - total.log() if kind == LOG_PROBS else weights / total


comptime log_softmax = _probabilities[LOG_PROBS, ...]
comptime softmax = _probabilities[PROBS, ...]


struct KVCache(Movable, Sized):
    """Fixed-capacity inference storage. Appends touch only the new keys and values."""

    var _k: F32
    var _v: F32
    var _length: Int

    def __init__(out self, batch: Int, capacity: Int, width: Int, device: Device) raises:
        if min(batch, capacity, width) <= 0:
            raise Error("KV cache dimensions must be positive")
        self._k = F32.unsafe_empty(device, [batch, capacity, width])
        self._v = F32.unsafe_empty(device, [batch, capacity, width])
        self._length = 0

    def __len__(self) -> Int:
        return self._length

    def reset(mut self):
        self._length = 0

    def append(mut self, k: F32, v: F32) raises:
        """Append matching [batch, tokens, width] chunks on the cache's stream."""
        k._check_match(v)
        ref shape = k.node[].shape
        ref storage = self._k.node[].shape
        if (len(shape) != 3 or shape[0] != storage[0] or shape[2] != storage[2] or
            not 0 < shape[1] <= storage[1] - self._length or k.device() != self._k.device()):
            raise Error("KV cache needs compatible chunks within capacity")
        if k.device().grad_enabled() and (k.requires_grad() or v.requires_grad()):
            raise Error("KV cache is for inference")
        var chunk = shape[1] * storage[2]
        var base, stride = self._length * storage[2], storage[1] * storage[2]
        if k.device().is_gpu and chunk % 4 == 0:
            var x, y = k.unsafe_ptr(), v.unsafe_ptr()
            var a, b = self._k.unsafe_ptr(), self._v.unsafe_ptr()

            def write[w: Int, al: Int = 1](c: Coord) {var}:
                var i = Int(c[0])
                var j = base + i + (i // chunk) * (stride - chunk)
                a.unsafe_offset(j).unsafe_store(x.unsafe_offset(i).unsafe_load[width=w]())
                b.unsafe_offset(j).unsafe_store(y.unsafe_offset(i).unsafe_load[width=w]())

            k.device().launch[.float32, gpu_width=4](k.numel(), write)
        else:
            var strides = strides_for(storage)
            self._k._move[True](k, strides, base)
            self._v._move[True](v, strides, base)
        self._length += shape[1]

    def attend(
        self, q: F32, *, heads: Int = 1, causal: Bool = False, window: Int = 0, causal_block_size: Int = 1,
    ) raises -> F32:
        """Use the current prefix. During capture its length is fixed for this call."""
        if not self._length or (q.requires_grad() and q.device().grad_enabled()):
            raise Error("KV cache attention needs a nonempty prefix and inference queries")
        return _attend(q, self._k, self._v, None, causal, window, heads, causal_block_size, self._length)


def scaled_dot_product_attention(
    q: F32, k: F32, v: F32, *, mask: Optional[F32] = None,
    causal: Bool = False, window: Int = 0, heads: Int = 1, causal_block_size: Int = 1,
) raises -> F32:
    """Attend from Q[B,T,D] to K[B,S,D] and V[B,S,Vd], returning [B,T,Vd].

    Set heads=H for Q[B,T,H*D] and K,V[B,S,G*D] with G dividing H.
    Adjacent query heads share each KV head. For a single head, dense
    attention also supports a different value width.
    Causal queries align to the final T keys. A positive
    window limits each query to that many keys including its current key.
    Alternatively, set causal_block_size to the number of tokens per
    time step. A query sees its entire step and all earlier steps.
    An explicit additive mask must broadcast to [B,T,S] and uses dense ops.
    """
    return _attend(q, k, v, mask, causal, window, heads, causal_block_size, 0)


def _attend(
    q: F32, k: F32, v: F32, mask: Optional[F32], causal: Bool, window: Int, heads: Int,
    causal_block_size: Int, prefix: Int,
) raises -> F32:
    ref shape = q.node[].shape
    if len(shape) != 3 or shape[2] <= 0 or heads < 1 or shape[2] % heads:
        raise Error("attention needs rank-3 queries with a positive width per head")
    if not (q.device() == k.device() and q.device() == v.device()):
        raise Error("attention inputs must share a device")
    var d = shape[2] // heads
    ref ks = k.node[].shape
    ref vs = v.node[].shape
    if len(ks) != 3 or len(vs) != 3 or ks[0] != shape[0] or vs[0] != shape[0] or (
        ks[1] == 0 or ks[1] != vs[1] or not ks[2] or ks[2] % d or shape[2] % ks[2]
    ):
        raise Error("attention needs compatible Q[B,T,D], K[B,S,D] and V[B,S,Vd]")
    var t, s = shape[1], prefix if prefix else ks[1]
    if window < 0 or (window and not causal) or (causal and (mask or t > s)):
        raise Error("causal attention needs T <= S and no explicit mask. Windows require causal attention")
    if causal_block_size < 1 or (causal_block_size > 1 and (not causal or window)):
        raise Error("causal blocks need a positive size and causal attention without a window")
    if not mask and vs[2] == ks[2] and d <= 128:
        # Full tiles at D=64 share 8 keys per 8-lane group across 4 queries.
        comptime if _WIDE_CPU:
            # Reuse each 16-key slice across eight host queries and
            # transpose that schedule for the key and value gradients.
            if not q.node[].device.is_gpu and not causal and s == ks[1] and min(t, s) >= 128 and t % 16 == s % 16 == 0:
                if d == 32:
                    return online[32, 8, 8, host_panels=True](q, k, v, causal, window, heads, causal_block_size)
                if d == 64:
                    return online[64, 8, 8, host_panels=True](q, k, v, causal, window, heads, causal_block_size)
        if d == 64 and not causal and t % 64 == s % 128 == 0 and min(t, s) >= (512 if q.node[].device.is_gpu else 1024):
            return online[64, 4](q, k, v, causal, window, heads, causal_block_size, s)
        comptime for i in range(3):
            comptime width = 32 << i
            if d == width:
                return online[width](q, k, v, causal, window, heads, causal_block_size, s)
        return online[0](q, k, v, causal, window, heads, causal_block_size, s)
    if causal or heads > 1 or prefix:
        raise Error("cached, causal or grouped attention needs equal head widths up to 128 and no explicit mask")
    var scale = 1 / sqrt(Float64(shape[2]))
    var scores = q.matmul(k, transpose_b=True) * scale
    if case .some(bias) = mask:
        var masked = scores + bias
        if masked.shape() != scores.shape():
            raise Error("attention mask cannot expand the scores")
        scores = masked^
    return softmax(scores) @ v


def cross_entropy[dt: DType](logits: F32, labels: Tensor[dt]) raises -> F32:
    """Mean negative log-likelihood of integer `labels` along the last axis."""
    if logits.ndim() == 0:
        raise Error("cross entropy needs a class axis")
    var leading = logits.shape()
    var classes = leading.pop()
    comptime if dt == .int32:
        if labels.node[].shape == leading:
            return nll(logits, rebind[Tensor[.int32]](labels))
    return -(log_softmax(logits) * labels.one_hot(classes)).sum(-1).mean()


def softplus(x: Tensor[_]) raises -> type_of(x):
    return x.softplus()


def tanh(x: Tensor[_]) raises -> type_of(x):
    return x.tanh()


def _silu[dt: DType, w: Int](x: Dual[dt, w]) -> Dual[dt, w]:
    return x * x.sigmoid()


def _swiglu[dt: DType, w: Int](x: Dual[dt, w], gate: Dual[dt, w]) -> Dual[dt, w]:
    return x * _silu(gate)


def _gelu[dt: DType, w: Int](x: Dual[dt, w]) -> Dual[dt, w]:
    # (1 + tanh(t)) / 2 = sigmoid(2t). This keeps the negative tail
    # and avoids amplifying the GPU tanh approximation in the derivative.
    return x * ((x + x * x * x * 0.044715) * 1.5957691216057308).sigmoid()


def _mish[dt: DType, w: Int](x: Dual[dt, w]) -> Dual[dt, w]:
    return x * x.softplus().tanh()


# Partially apply the scalar programs. The caller supplies the tensor dtype.
comptime sigmoid = fused[Dual[...].sigmoid, ...]
comptime silu = fused[_silu, ...]
comptime swiglu = fused[_swiglu, ...]
comptime gelu = fused[_gelu, ...]  # cubic tanh approximation
comptime mish = fused[_mish, ...]


def leaky_relu(x: Tensor[_], slope: Float64 = 0.01) raises -> type_of(x):
    return x.relu() - (-x).relu() * slope


def prelu[dt: DType](x: Tensor[dt], slope: Tensor[dt]) raises -> Tensor[dt]:
    return x.relu() - (-x).relu() * slope


def elu(x: Tensor[_], alpha: Float64 = 1) raises -> type_of(x):
    var positive = x.relu()
    return positive + ((x - positive).exp() - 1) * alpha


def selu(x: Tensor[_]) raises -> type_of(x):
    return elu(x, 1.6732632423543772) * 1.0507009873554805


def softsign(x: Tensor[_]) raises -> type_of(x):
    return x / (1 + x.relu() + (-x).relu())


def _norm[kind: Int, dt: DType](
    x: Tensor[dt], axis: Int = -1, eps: Float64 = 1e-6 if kind == L2 else 1e-5,
) raises -> Tensor[dt]:
    comptime if dt == .float32:
        if x.ndim() and (axis == -1 or axis == x.ndim() - 1):
            return rebind[Tensor[dt]](normalize[kind](rebind[F32](x), eps)).copy()
    var centered = x - x.mean(axis, keepdim=True) if kind == LAYER else x.copy()
    var squares = centered.square()
    var scale = squares.sum(axis, keepdim=True) if kind == L2 else squares.mean(axis, keepdim=True)
    return centered / (scale + eps).sqrt()


comptime rms_norm = _norm[RMS, ...]
comptime layer_norm = _norm[LAYER, ...]
comptime l2_norm = _norm[L2, ...]


struct LayerNorm(Copyable):
    var scale: F32
    var bias: F32

    def __init__(out self, width: Int, device: Device) raises:
        self.scale = F32.full([width], 1, device, requires_grad=True)
        self.bias = F32.full([width], 0, device, requires_grad=True)

    def __call__(self, x: F32) raises -> F32:
        return layer_norm(x) * self.scale + self.bias

    def parameters(self) -> List[F32]:
        return [self.scale.copy(), self.bias.copy()]


struct RMSNorm(Copyable):
    var scale: F32

    def __init__(out self, width: Int, device: Device) raises:
        self.scale = F32.full([width], 1, device, requires_grad=True)

    def __call__(self, x: F32) raises -> F32:
        return rms_norm(x) * self.scale

    def parameters(self) -> List[F32]:
        return [self.scale.copy()]


def _batch_norm[dt: DType](x: Tensor[dt], eps: Float64) raises -> Tuple[Tensor[dt], Tensor[dt], Tensor[dt]]:
    if x.ndim() < 2:
        raise Error("batch normalization needs [N, C, ...]")
    var axes = [i for i in range(x.ndim()) if i != 1]
    var mean = x._mean(axes)
    var centered = x - mean
    var variance = centered.square()._mean(axes)
    var y = centered / (variance + eps).sqrt()
    return (y^, mean^, variance^)


def batch_norm(x: Tensor[_], eps: Float64 = 1e-5) raises -> type_of(x):
    """Normalize each channel over batch and spatial axes using population variance."""
    return _batch_norm(x, eps)[0].copy()


struct BatchNorm(Copyable):
    """Channel affine transform with moving averages of batch means and population variances."""

    var scale: F32
    var bias: F32
    var running_mean: F32
    var running_var: F32

    def __init__(out self, channels: Int, device: Device) raises:
        self.scale = F32.full([channels], 1, device, requires_grad=True)
        self.bias = F32.full([channels], 0, device, requires_grad=True)
        self.running_mean = F32.full([channels], 0, device)
        self.running_var = F32.full([channels], 1, device)

    def __call__(
        self, x: F32, *, training: Bool = True, update_stats: Bool = True,
        momentum: Float64 = 0.1, eps: Float64 = 1e-5,
    ) raises -> F32:
        """Replay with batch statistics and update_stats=False to leave running state untouched."""
        if x.ndim() < 2 or x.shape()[1] != self.scale.numel():
            raise Error("expected [N, channels, ...]")
        var shape = List[Int](length=x.ndim(), fill=1)
        shape[1] = self.scale.numel()
        var y: F32
        if training:
            var batch = _batch_norm(x, eps)
            y = batch[0].copy()
            if update_stats:
                var mean = batch[1].detach().reshape([-1])
                var variance = batch[2].detach().reshape([-1])
                self.running_mean.assign(self.running_mean * (1 - momentum) + mean * momentum)
                self.running_var.assign(self.running_var * (1 - momentum) + variance * momentum)
        else:
            y = (x - self.running_mean.reshape(shape.copy())) / (self.running_var + eps).sqrt().reshape(shape.copy())
        return y * self.scale.reshape(shape.copy()) + self.bias.reshape(shape^)

    def parameters(self) -> List[F32]:
        return [self.scale.copy(), self.bias.copy()]


def dropout(x: F32, p: Float64, *, training: Bool, seed: UInt64) raises -> F32:
    """Inverted dropout. Draw a seed once per training call and reuse it for replay."""
    if not (p >= 0 and p < 1):
        raise Error("dropout probability must be in [0, 1)")
    if not training or p == 0:
        return x.copy()
    var outp = F32.unsafe_empty(x.device(), x.shape())
    var src, dst = x.unsafe_ptr(), outp.unsafe_ptr()
    var threshold, scale = UInt64(ceil(p * Float64(1 << 53))), Float32(1 / (1 - p))
    var save = not x.node[].device.is_gpu and x.requires_grad() and x.node[].device.grad_enabled() and x.numel() <= 1 << 18

    def body[w: Int, al: Int = 1](c: Coord) {var}:
        var i = Int(c[0])
        var keep = (RNG.at[w](seed, i) >> 11).ge(SIMD[DType.uint64, w](threshold))
        var mask = keep.select(SIMD[DType.float32, w](scale), SIMD[DType.float32, w](0))
        dst.unsafe_offset(i).unsafe_store(mask if save else src.unsafe_offset(i).unsafe_load[width=w]() * mask)

    x.node[].device.launch[gpu_width=2, cpu_vectors=4](x.numel(), body, 1 if save else 4)
    if save:
        return x * outp
    return x._result(outp^, CUSTOM, [x.copy()], [Int(seed)], scale=p, vjp=_dropout_back)


def _dropout_back(y: F32, dy: F32, inputs: List[F32]) raises -> List[Optional[F32]]:
    # Regenerate the same decisions on the untracked seed gradient.
    return [dropout(dy, y.node[].scale, training=True, seed=UInt64(y.node[].args[0]))]


def _squared_error[dt: DType, w: Int](a: Dual[dt, w], b: Dual[dt, w]) -> Dual[dt, w]:
    var diff = a - b
    return diff * diff


def _absolute_error[dt: DType, w: Int](a: Dual[dt, w], b: Dual[dt, w]) -> Dual[dt, w]:
    return (a - b).relu() + (b - a).relu()


def _smooth_l1[dt: DType, w: Int](a: Dual[dt, w], b: Dual[dt, w]) -> Dual[dt, w]:
    """Unit transition. Keep the linear tail accurate even for large residuals."""
    var diff = a - b
    var x = diff.value
    var value = abs(x).lt(1).select(0.5 * x * x, abs(x) - 0.5)
    return Dual[dt, w](value, x.clamp(-1, 1) * diff.slope)


def _bce[dt: DType, w: Int](x: Dual[dt, w], y: Dual[dt, w]) -> Dual[dt, w]:
    # Keep both tails, even when softplus(x) would round to x.
    return (1 - y) * x.softplus() + y * (-x).softplus()


def _poisson[dt: DType, w: Int](x: Dual[dt, w], y: Dual[dt, w]) -> Dual[dt, w]:
    """Poisson NLL up to the target-only log-factorial term."""
    return x.exp() - y * x


def _loss[f: Binary, dt: DType](prediction: Tensor[dt], target: Tensor[dt]) raises -> Tensor[dt]:
    if prediction.node[].shape == target.node[].shape:
        return fused[f, mean=True](prediction, target)
    var shape = _broadcast(prediction.node[].shape, target.node[].shape)
    var x = prediction.copy() if prediction.node[].shape == shape else prediction.expand(shape.copy())
    var y = target.copy() if target.node[].shape == shape else target.expand(shape^)
    return fused[f, mean=True](x, y)


comptime mse_loss = _loss[_squared_error, ...]
comptime l1_loss = _loss[_absolute_error, ...]
comptime smooth_l1_loss = _loss[_smooth_l1, ...]


def bce_with_logits[dt: DType](logits: Tensor[dt], target: Tensor[dt]) raises -> Tensor[dt]:
    return _loss[_bce](logits, target)


def poisson_nll[dt: DType](log_rate: Tensor[dt], target: Tensor[dt]) raises -> Tensor[dt]:
    return _loss[_poisson](log_rate, target)
