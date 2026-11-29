"""FP32 layers composed from the eager autograd tensor operations."""

from std.math import inf, sqrt
from .indexing import _Selection
from .layout import _size
from .random import RNG
from .spatial import _kernel_extent, _spatial_args
from .state import StateDict, Stateful, _state_key
from .storage import GPU
from .tensor import Tensor
from .typed_tensor import TypedTensor


def _constant(
    var shape: List[Int],
    value: Float32,
    device: Optional[GPU],
    *,
    tracked: Bool = False,
) raises -> Tensor:
    return Tensor.from_typed(
        TypedTensor[.float32].full(shape^, value, device=device),
        requires_grad=tracked,
    )


def _uniform(
    mut rng: RNG, var shape: List[Int], bound: Float64, device: Optional[GPU]
) raises -> Tensor:
    return Tensor.from_typed(
        rng.uniform(shape^, -bound, bound, device=device), requires_grad=True
    )


def linear(
    x: Tensor, weight: Tensor, bias: Optional[Tensor] = None
) raises -> Tensor:
    """Apply a weight stored as [out_features, in_features]."""
    ref w = weight._node[]
    var output: Tensor
    if (
        len(w.layout.shape) == 2
        and w.layout.contiguous()
        and w.layout.offset == 0
        and w.layout.size == w.data.size()
        and w.layout.size > 0
        and len(x.shape()) >= 1
        and x._node[].layout.size > 0
    ):
        output = x._linear_t(weight)
    else:
        output = x @ weight.permute([1, 0])
    if case .Some(offset) = bias:
        return output + offset
    return output^


struct Linear(Stateful):
    var weight: Tensor
    var bias: Optional[Tensor]

    def __init__(
        out self,
        mut rng: RNG,
        in_features: Int,
        out_features: Int,
        *,
        bias: Bool = True,
        device: Optional[GPU] = None,
    ) raises:
        if in_features <= 0 or out_features <= 0:
            raise Error("linear feature counts must be positive")
        var bound = 1 / sqrt(Float64(in_features))
        self.weight = _uniform(rng, [out_features, in_features], bound, device)
        self.bias = None
        if bias:
            self.bias = _uniform(rng, [out_features], bound, device)

    def add_state(self, mut state: StateDict, prefix: String) raises:
        state.add(_state_key(prefix, "weight"), self.weight)
        state.add(_state_key(prefix, "bias"), self.bias)

    def __call__(self, x: Tensor) raises -> Tensor:
        return linear(x, self.weight, self.bias)


struct _Convolution[transposed: Bool](Stateful):
    var weight: Tensor
    var bias: Optional[Tensor]
    var _groups: Int
    var _stride: List[Int]
    var _dilation: List[Int]
    var _padding: List[Int]
    var _output_padding: List[Int]

    def __init__(
        out self,
        mut rng: RNG,
        in_channels: Int,
        out_channels: Int,
        kernel_size: List[Int],
        *,
        stride: List[Int] = [],
        padding: List[Int] = [],
        dilation: List[Int] = [],
        groups: Int = 1,
        bias: Bool = True,
        same_padding: Bool = False,
        output_padding: List[Int] = [],
        device: Optional[GPU] = None,
    ) raises:
        var taps = _size(kernel_size)
        var rank = len(kernel_size)
        if (
            groups <= 0
            or in_channels <= 0
            or out_channels <= 0
            or in_channels % groups
            or out_channels % groups
            or rank == 0
            or taps == 0
        ):
            raise Error("invalid convolution channels, groups or kernel")
        comptime if not Self.transposed:
            if output_padding:
                raise Error("output padding requires a transposed convolution")
        var steps = _spatial_args(stride, rank, 1)
        var spacing = _spatial_args(dilation, rank, 1)
        var pads = padding.copy()
        if same_padding:
            if Self.transposed or padding:
                raise Error(
                    "same padding requires a forward convolution and no"
                    " explicit padding"
                )
            for axis in reversed(range(rank)):
                if steps[axis] != 1:
                    raise Error("same padding requires unit stride")
                # Pinned same-padding pairs the reversed kernel with the
                # dilation values in their original order.
                var total = (
                    _kernel_extent(kernel_size[axis], spacing[rank - 1 - axis])
                    - 1
                )
                pads.append(total // 2)
                pads.append(total - total // 2)

        var shape: List[Int] = [out_channels, in_channels // groups]
        for dim in kernel_size:
            shape.append(dim)
        var bound = 1 / sqrt(Float64(in_channels) * Float64(taps))
        self.bias = None
        comptime if Self.transposed:
            # Upstream initializes the forward shape before drawing bias and
            # replacing that weight with its transposed counterpart.
            _ = rng._uniform_values[.float32](_size(shape), Bool(device))
            if bias:
                self.bias = _uniform(rng, [out_channels], bound, device)
            shape[0] = in_channels
            shape[1] = out_channels // groups
            self.weight = _uniform(rng, shape^, bound, device)
        else:
            self.weight = _uniform(rng, shape^, bound, device)
            if bias:
                self.bias = _uniform(rng, [out_channels], bound, device)
        self._groups = groups
        self._stride = steps^
        self._dilation = spacing^
        self._padding = pads^
        self._output_padding = output_padding.copy()

    def add_state(self, mut state: StateDict, prefix: String) raises:
        state.add(_state_key(prefix, "weight"), self.weight)
        state.add(_state_key(prefix, "bias"), self.bias)

    def __call__(self, x: Tensor) raises -> Tensor:
        comptime if Self.transposed:
            return x.conv_transpose2d(
                self.weight,
                self.bias,
                groups=self._groups,
                stride=self._stride,
                dilation=self._dilation,
                padding=self._padding,
                output_padding=self._output_padding,
            )
        else:
            return x.conv2d(
                self.weight,
                self.bias,
                groups=self._groups,
                stride=self._stride,
                dilation=self._dilation,
                padding=self._padding,
            )


comptime Conv2d = _Convolution[False]
comptime ConvTranspose2d = _Convolution[True]


def _affine(
    x: Tensor,
    shape: List[Int],
    weight: Optional[Tensor],
    bias: Optional[Tensor],
) raises -> Tensor:
    var output = x.copy()
    if case .Some(scale) = weight:
        output = output * scale.reshape(shape.copy())
    if case .Some(offset) = bias:
        output = output + offset.reshape(shape.copy())
    return output^


def _channel_shape(shape: List[Int], channels: Int) raises -> List[Int]:
    if len(shape) < 2 or shape[1] != channels:
        raise Error("normalization requires matching channels on axis 1")
    var broadcast = List[Int](length=len(shape), fill=1)
    broadcast[1] = channels
    return broadcast^


struct BatchNorm(Stateful):
    """Normalize channel axis 1, with optional affine parameters and running state.
    """

    var weight: Optional[Tensor]
    var bias: Optional[Tensor]
    var _running: Optional[Tuple[Tensor, Tensor]]
    var _batch_count: TypedTensor[.int64]
    var _channels: Int
    var _eps: Float32
    var _momentum: Float32

    def __init__(
        out self,
        channels: Int,
        *,
        eps: Float32 = 1e-5,
        affine: Bool = True,
        track_running_stats: Bool = True,
        momentum: Float32 = 0.1,
        device: Optional[GPU] = None,
    ) raises:
        if channels <= 0:
            raise Error("batch normalization requires positive channels")
        self._channels = channels
        self._eps = eps
        self._momentum = momentum
        self.weight = None
        self.bias = None
        if affine:
            self.weight = _constant([channels], 1, device, tracked=True)
            self.bias = _constant([channels], 0, device, tracked=True)
        self._running = None
        if track_running_stats:
            self._running = (
                _constant([channels], 0, device),
                _constant([channels], 1, device),
            )
        self._batch_count = TypedTensor[.int64].scalar(0)

    def num_batches_tracked(self) -> Int:
        return Int(self._batch_count._buffer._allocation[].host[0])

    def running_mean(self) -> Optional[Tensor]:
        if case .Some(state) = self._running:
            return state[0].copy()
        return None

    def running_var(self) -> Optional[Tensor]:
        if case .Some(state) = self._running:
            return state[1].copy()
        return None

    def add_state(self, mut state: StateDict, prefix: String) raises:
        state.add(_state_key(prefix, "weight"), self.weight)
        state.add(_state_key(prefix, "bias"), self.bias)
        state.add(_state_key(prefix, "num_batches_tracked"), self._batch_count)
        state.add(_state_key(prefix, "running_mean"), self.running_mean())
        state.add(_state_key(prefix, "running_var"), self.running_var())

    def __call__(
        mut self, x: Tensor, *, training: Bool = False
    ) raises -> Tensor:
        var shape = x.shape()
        var broadcast = _channel_shape(shape, self._channels)
        var eps = _constant([], self._eps, x._node[].data.buffer.device)
        var axes: List[Int] = [0]
        for axis in range(2, len(shape)):
            axes.append(axis)

        if case .Some(state) = self._running:
            ref running_mean = state[0]
            ref running_var = state[1]
            if not training:
                return self._normalize(
                    x, running_mean, running_var, eps, broadcast
                )
            var stats = self._batch_stats(x, axes, broadcast)
            var output = self._normalize(x, stats[0], stats[1], eps, broadcast)
            var count = _size(shape) // self._channels
            var momentum = self._momentum
            var unbiased_update = momentum * Float32(count) / Float32(count - 1)
            var mean_update = stats[0].detach()._scaled(momentum)
            var variance_update = stats[1].detach()._scaled(unbiased_update)
            var next_mean = running_mean._scaled(1 - momentum) + mean_update
            var next_var = running_var._scaled(1 - momentum) + variance_update
            running_mean.assign(next_mean)
            running_var.assign(next_var)
            self._batch_count._buffer._allocation[].host[0] += 1
            return output^
        var stats = self._batch_stats(x, axes, broadcast)
        return self._normalize(x, stats[0], stats[1], eps, broadcast)

    def _batch_stats(
        self, x: Tensor, axes: List[Int], broadcast: List[Int]
    ) raises -> Tuple[Tensor, Tensor]:
        var mean = x.mean(axes)
        var variance = (
            (x - mean.detach().reshape(broadcast.copy())).square().mean(axes)
        )
        return (mean^, variance^)

    def _normalize(
        self,
        x: Tensor,
        mean: Tensor,
        variance: Tensor,
        eps: Tensor,
        broadcast: List[Int],
    ) raises -> Tensor:
        var centered = x - mean.reshape(broadcast.copy())
        if case .Some(weight) = self.weight:
            centered = centered * weight.reshape(broadcast.copy())
        var normalized = centered * (variance + eps).rsqrt().reshape(
            broadcast.copy()
        )
        if case .Some(bias) = self.bias:
            return normalized + bias.reshape(broadcast.copy())
        return normalized^


comptime BatchNorm2d = BatchNorm
comptime BatchNorm3d = BatchNorm


def layer_norm(
    x: Tensor, axes: List[Int], eps: Float32 = 1e-5
) raises -> Tensor:
    var centered = x - x.mean(axes, keepdim=True)
    var stabilizer = _constant([], eps, x._node[].data.buffer.device)
    return (
        centered
        * (centered.square().mean(axes, keepdim=True) + stabilizer).rsqrt()
    )


struct _LayerNorm[channels_first: Bool](Stateful):
    var weight: Optional[Tensor]
    var bias: Optional[Tensor]
    var _shape: List[Int]
    var _eps: Float32

    def __init__(
        out self,
        shape: List[Int],
        *,
        eps: Float32 = 1e-5,
        elementwise_affine: Bool = True,
        device: Optional[GPU] = None,
    ) raises:
        if len(shape) == 0 or _size(shape) == 0:
            raise Error(
                "layer normalization requires a nonempty normalized shape"
            )
        self._shape = shape.copy()
        self._eps = eps
        self.weight = None
        self.bias = None
        if elementwise_affine:
            self.weight = _constant(shape.copy(), 1, device, tracked=True)
            self.bias = _constant(shape.copy(), 0, device, tracked=True)

    def add_state(self, mut state: StateDict, prefix: String) raises:
        state.add(_state_key(prefix, "weight"), self.weight)
        state.add(_state_key(prefix, "bias"), self.bias)

    def __call__(self, x: Tensor) raises -> Tensor:
        comptime if Self.channels_first:
            if len(x.shape()) != 4 or len(self._shape) != 1:
                raise Error(
                    "LayerNorm2d expects four input axes and normalizes"
                    " channels"
                )
            return self._forward(x.permute([0, 2, 3, 1])).permute([0, 3, 1, 2])
        else:
            return self._forward(x)

    def _forward(self, x: Tensor) raises -> Tensor:
        var shape = x.shape()
        var start = len(shape) - len(self._shape)
        if start < 0:
            raise Error("layer normalization shape does not match input")
        var axes = List[Int](capacity=len(self._shape))
        for i in range(len(self._shape)):
            if shape[start + i] != self._shape[i]:
                raise Error("layer normalization shape does not match input")
            axes.append(start + i)
        return _affine(
            layer_norm(x, axes, self._eps), self._shape, self.weight, self.bias
        )


comptime LayerNorm = _LayerNorm[False]
comptime LayerNorm2d = _LayerNorm[True]


struct GroupNorm(Stateful):
    var weight: Optional[Tensor]
    var bias: Optional[Tensor]
    var _groups: Int
    var _channels: Int
    var _eps: Float32

    def __init__(
        out self,
        groups: Int,
        channels: Int,
        *,
        eps: Float32 = 1e-5,
        affine: Bool = True,
        device: Optional[GPU] = None,
    ) raises:
        if groups <= 0 or channels <= 0 or channels % groups:
            raise Error(
                "group normalization requires groups that divide channels"
            )
        self._groups = groups
        self._channels = channels
        self._eps = eps
        self.weight = None
        self.bias = None
        if affine:
            self.weight = _constant([channels], 1, device, tracked=True)
            self.bias = _constant([channels], 0, device, tracked=True)

    def add_state(self, mut state: StateDict, prefix: String) raises:
        state.add(_state_key(prefix, "weight"), self.weight)
        state.add(_state_key(prefix, "bias"), self.bias)

    def __call__(self, x: Tensor) raises -> Tensor:
        var shape = x.shape()
        var broadcast = _channel_shape(shape, self._channels)
        var spatial: List[Int] = [self._channels // self._groups]
        for axis in range(2, len(shape)):
            spatial.append(shape[axis])
        var grouped = x.reshape([shape[0], self._groups, _size(spatial)])
        var normalized = layer_norm(grouped, [2], self._eps).reshape(shape^)
        return _affine(normalized, broadcast, self.weight, self.bias)


def InstanceNorm(
    channels: Int,
    *,
    eps: Float32 = 1e-5,
    affine: Bool = True,
    device: Optional[GPU] = None,
) raises -> GroupNorm:
    return GroupNorm(channels, channels, eps=eps, affine=affine, device=device)


struct RMSNorm(Stateful):
    var weight: Optional[Tensor]
    var _features: Int
    var _eps: Float32

    def __init__(
        out self,
        features: Int,
        *,
        eps: Float32 = 1e-6,
        elementwise_affine: Bool = True,
        device: Optional[GPU] = None,
    ) raises:
        if features <= 0:
            raise Error("RMS normalization requires positive features")
        self._features = features
        self._eps = eps
        self.weight = None
        if elementwise_affine:
            self.weight = _constant([features], 1, device, tracked=True)

    def add_state(self, mut state: StateDict, prefix: String) raises:
        state.add(_state_key(prefix, "weight"), self.weight)

    def __call__(self, x: Tensor) raises -> Tensor:
        var shape = x.shape()
        if len(shape) == 0 or shape[len(shape) - 1] != self._features:
            raise Error("RMS normalization features do not match input")
        var eps = _constant([], self._eps, x._node[].data.buffer.device)
        return _affine(
            x * (x.square().mean(-1, keepdim=True) + eps).rsqrt(),
            [self._features],
            self.weight,
            None,
        )


struct Embedding(Stateful):
    var weight: Tensor

    def __init__(
        out self,
        mut rng: RNG,
        vocab_size: Int,
        embed_size: Int,
        *,
        device: Optional[GPU] = None,
    ) raises:
        if vocab_size <= 0 or embed_size <= 0:
            raise Error("embedding dimensions must be positive")
        self.weight = Tensor.from_typed(
            rng.glorot_uniform([vocab_size, embed_size], device=device),
            requires_grad=True,
        )

    def add_state(self, mut state: StateDict, prefix: String) raises:
        state.add(_state_key(prefix, "weight"), self.weight)

    def __call__[idx: DType](self, indices: TypedTensor[idx]) raises -> Tensor:
        comptime assert (
            idx.is_integral() and idx != .bool
        ), "embedding requires integer indices"
        self.weight._node[].data.buffer.check_device(indices._buffer)
        var table = self.weight.shape()
        var features = table[1]
        var shape = indices.shape()
        shape.append(features)
        var positions = List[Int](capacity=_size(shape))
        for row in indices._index_values():
            for feature in range(features):
                positions.append(
                    row * features + feature if 0 <= row < table[0] else -1
                )
        return self.weight._take(_Selection(shape^, positions^))


struct LSTMCell(Stateful):
    var weight_ih: Tensor
    var weight_hh: Tensor
    var bias_ih: Optional[Tensor]
    var bias_hh: Optional[Tensor]
    var _input_size: Int
    var _hidden_size: Int

    def __init__(
        out self,
        mut rng: RNG,
        input_size: Int,
        hidden_size: Int,
        *,
        bias: Bool = True,
        device: Optional[GPU] = None,
    ) raises:
        if input_size <= 0 or hidden_size <= 0 or hidden_size > Int.MAX // 4:
            raise Error("invalid LSTM input or hidden size")
        self._input_size = input_size
        self._hidden_size = hidden_size
        var gates = 4 * hidden_size
        var bound = 1 / sqrt(Float64(hidden_size))
        self.weight_ih = _uniform(rng, [gates, input_size], bound, device)
        self.weight_hh = _uniform(rng, [gates, hidden_size], bound, device)
        self.bias_ih = None
        self.bias_hh = None
        if bias:
            self.bias_ih = _constant([gates], 0, device, tracked=True)
            self.bias_hh = _constant([gates], 0, device, tracked=True)

    def add_state(self, mut state: StateDict, prefix: String) raises:
        state.add(_state_key(prefix, "weight_ih"), self.weight_ih)
        state.add(_state_key(prefix, "weight_hh"), self.weight_hh)
        state.add(_state_key(prefix, "bias_ih"), self.bias_ih)
        state.add(_state_key(prefix, "bias_hh"), self.bias_hh)

    def __call__(
        self, x: Tensor, state: Optional[Tuple[Tensor, Tensor]] = None
    ) raises -> Tuple[Tensor, Tensor]:
        var shape = x.shape()
        if len(shape) != 2 or shape[1] != self._input_size:
            raise Error("LSTM cell expects [batch, input_size]")
        var state_shape: List[Int] = [shape[0], self._hidden_size]
        var h: Tensor
        var c: Tensor
        if case .Some(previous) = state:
            h = previous[0].copy()
            c = previous[1].copy()
            if h.shape() != state_shape or c.shape() != state_shape:
                raise Error("LSTM state expects [batch, hidden_size]")
            x._node[].data.check_device(c._node[].data)
        else:
            h = _constant(state_shape^, 0, x._node[].data.buffer.device)
            c = h.copy()
        var gates = linear(x, self.weight_ih, self.bias_ih) + linear(
            h, self.weight_hh, self.bias_hh
        )
        var parts = gates.split(self._hidden_size, 1)
        var cell = parts[1].sigmoid() * c + parts[0].sigmoid() * parts[2].tanh()
        return (parts[3].sigmoid() * cell.tanh(), cell^)


def _repeat_heads(x: Tensor, heads: Int) raises -> Tensor:
    var shape = x.shape()
    var axis = len(shape) - 3
    var current = shape[axis]
    if current <= 0 or heads <= 0 or heads % current:
        raise Error(
            "query head count must be a multiple of key and value heads"
        )
    if heads == current:
        return x.copy()
    var expanded = List[Int](capacity=len(shape) + 1)
    for i in range(len(shape)):
        expanded.append(shape[i])
        if i == axis:
            expanded.append(heads // current)
    shape[axis] = heads
    return x.unsqueeze(axis + 1).expand(expanded^).reshape(shape^)


def scaled_dot_product_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    mut rng: RNG,
    *,
    attn_mask: Optional[Tensor] = None,
    dropout_p: Float64 = 0,
    is_causal: Bool = False,
    enable_gqa: Bool = False,
    training: Bool = False,
) raises -> Tensor:
    """Apply FP32 attention with an additive mask or causal masking."""
    var q = query.shape()
    var k = key.shape()
    var v = value.shape()
    if len(q) < 2 or len(k) < 2 or len(v) < 2:
        raise Error("attention requires tensors with at least two dimensions")
    var width = q[len(q) - 1]
    if width == 0 or width != k[len(k) - 1] or k[len(k) - 2] != v[len(v) - 2]:
        raise Error("attention contraction dimensions do not match")
    var keys = key.copy()
    var values = value.copy()
    if enable_gqa:
        if (
            len(q) < 3
            or len(k) < 3
            or len(v) < 3
            or k[len(k) - 3] != v[len(v) - 3]
        ):
            raise Error(
                "grouped attention requires matching key/value head axes"
            )
        keys = _repeat_heads(key, q[len(q) - 3])
        values = _repeat_heads(value, q[len(q) - 3])
    var order = List[Int](capacity=len(k))
    for axis in range(len(k) - 2):
        order.append(axis)
    order.append(len(k) - 1)
    order.append(len(k) - 2)
    var scores = (query @ keys.permute(order))._scaled(1 / sqrt(Float32(width)))
    if is_causal:
        if attn_mask:
            raise Error("causal attention cannot use an explicit mask")
        var rows = q[len(q) - 2]
        var cols = k[len(k) - 2]
        var mask = List[Float32](capacity=_size([rows, cols]))
        for row in range(rows):
            for col in range(cols):
                mask.append(0 if col <= row else -inf[DType.float32]())
        scores = scores + Tensor.from_typed(
            TypedTensor[.float32](
                mask^, [rows, cols], device=query._node[].data.buffer.device
            )
        )
    elif case .Some(mask) = attn_mask:
        scores = scores + mask
    return (
        scores.softmax(-1).dropout(rng, dropout_p, training=training) @ values
    )


def scaled_dot_product_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    mut rng: RNG,
    attn_mask: TypedTensor[.bool],
    *,
    dropout_p: Float64 = 0,
    enable_gqa: Bool = False,
    training: Bool = False,
) raises -> Tensor:
    query._node[].data.buffer.check_device(attn_mask._buffer)
    var values = List[Float32]()
    for allowed in attn_mask.values():
        values.append(0 if allowed else -inf[DType.float32]())
    var mask = Tensor.from_typed(
        TypedTensor[.float32](
            values^, attn_mask.shape(), device=attn_mask._buffer.device
        )
    )
    return scaled_dot_product_attention(
        query,
        key,
        value,
        rng,
        attn_mask=mask^,
        dropout_p=dropout_p,
        enable_gqa=enable_gqa,
        training=training,
    )
