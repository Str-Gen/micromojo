"""Single-sequence dense transformer inference from GGUF weights."""

from std.math import cos, inf, isfinite, pow, sin

from .gguf import GGUFArchive
from .layout import Slice, _size
from .nn import _constant, linear, scaled_dot_product_attention
from .random import RNG
from .storage import GPU
from .tensor import Tensor
from .typed_tensor import TypedTensor


def _int(archive: GGUFArchive, key: String, default: Int) raises -> Int:
    if archive.has_metadata(key):
        return archive.scalar(key).integer()
    return default


def _round_half(value: Tensor) raises -> Tensor:
    # Typed casts are host operations. Stage only the final rounded values
    # when the source is device-resident.
    var data = value.values()
    for i in range(len(data)):
        data[i] = Float32(Float16(data[i]))
    return Tensor.from_typed(
        TypedTensor[.float32](data^, value.shape(), device=value.device())
    )


def _weight(
    mut archive: GGUFArchive,
    name: String,
    shape: List[Int],
    device: Optional[GPU],
    half_weights: Bool,
) raises -> Tensor:
    if archive.shape(name) != shape:
        raise Error(t"GGUF model weight {name} has the wrong shape")
    var weight: TypedTensor[.float32]
    match archive.dtype(name):
        case .float32:
            weight = archive.load[.float32](name)
        case .float16:
            weight = archive.load[.float16](name).cast[.float32]()
        case .bfloat16:
            weight = archive.load[.bfloat16](name).cast[.float32]()
        case _:
            raise Error(
                t"GGUF model weight {name} must have a supported floating dtype"
            )
    if half_weights:
        weight = weight.cast[.float16]().cast[.float32]()
    return Tensor.from_typed(weight.to(device))


def _norm(x: Tensor, weight: Tensor, eps: Tensor) raises -> Tensor:
    return (x * (x.square().mean(-1, keepdim=True) + eps).rsqrt()) * weight


@fieldwise_init
struct _ModelConfig(Copyable):
    var dim: Int
    var hidden: Int
    var heads: Int
    var kv_heads: Int
    var head_dim: Int
    var rope_dim: Int
    var context: Int
    var llama: Bool
    var half_weights: Bool
    var device: Optional[GPU]


@fieldwise_init
struct _Cache(Copyable):
    var key: Tensor
    var value: Tensor


def _rope(x: Tensor, cosine: Tensor, sine: Tensor, width: Int) raises -> Tensor:
    var half = width // 2
    var first = x.slice([Slice(), Slice(), Slice(0, half)])
    var second = x.slice([Slice(), Slice(), Slice(half, width)])
    var rotated = (first * cosine - second * sine).cat(
        second * cosine + first * sine, -1
    )
    if width == x.shape()[2]:
        return rotated^
    return rotated.cat(x.slice([Slice(), Slice(), Slice(width)]), -1)


def _llama_projection(
    weight: Tensor, heads: Int, width: Int, rope: Int
) raises -> Tensor:
    var input_width = weight.shape()[1]
    var w = weight.reshape([heads, width, input_width])
    var prefix = width - rope
    var tail = w.slice([Slice(), Slice(prefix), Slice()])
    var reordered = (
        tail.reshape([heads, rope // 2, 2, input_width])
        .permute([0, 2, 1, 3])
        .reshape([heads, rope, input_width])
    )
    if prefix == 0:
        return reordered.reshape([heads * width, input_width])
    return (
        w.slice([Slice(), Slice(0, prefix), Slice()])
        .cat(reordered, 1)
        .reshape([heads * width, input_width])
    )


@fieldwise_init
struct _Projection(Copyable):
    var weight: Tensor
    var bias: Optional[Tensor]
    var norm: Optional[Tensor]

    def apply(
        self, x: Tensor, heads: Int, width: Int, eps: Tensor
    ) raises -> Tensor:
        var out = linear(x, self.weight, self.bias)
        if case .Some(weight) = self.norm:
            if weight.shape()[0] != width:
                out = _norm(out, weight, eps)
        out = out.reshape([x.shape()[0], heads, width]).permute([1, 0, 2])
        if case .Some(weight) = self.norm:
            if weight.shape()[0] == width:
                out = _norm(out, weight, eps)
        return out^


def _projection(
    mut archive: GGUFArchive,
    prefix: String,
    suffix: String,
    c: _ModelConfig,
    heads: Int,
    bias: Bool,
    norm_dim: Int,
) raises -> _Projection:
    var rows = heads * c.head_dim
    var name = prefix + suffix
    var weight = _weight(
        archive, name + ".weight", [rows, c.dim], c.device, c.half_weights
    )
    if c.llama and suffix != "attn_v":
        # The pinned Llama loader reorders queries with a partial rotary
        # suffix and keys across the full head width.
        var rotary = c.rope_dim if suffix == "attn_q" else c.head_dim
        weight = _llama_projection(weight, heads, c.head_dim, rotary)
    var offset: Optional[Tensor] = None
    if bias:
        offset = _weight(
            archive, name + ".bias", [rows], c.device, c.half_weights
        )
    var norm: Optional[Tensor] = None
    if norm_dim:
        norm = _weight(
            archive, name + "_norm.weight", [norm_dim], c.device, c.half_weights
        )
    return _Projection(weight^, offset^, norm^)


struct _DenseBlock(Copyable):
    var _attn_norm: Tensor
    var _q: _Projection
    var _k: _Projection
    var _v: _Projection
    var _attn_output: Tensor
    var _ffn_norm: Tensor
    var _gate: Tensor
    var _up: Tensor
    var _down: Tensor

    def __init__(
        out self, mut archive: GGUFArchive, c: _ModelConfig, index: Int
    ) raises:
        var p = String(t"blk.{index}.")
        var bias = archive.contains(p + "attn_q.bias")
        if bias != archive.contains(
            p + "attn_k.bias"
        ) or bias != archive.contains(p + "attn_v.bias"):
            raise Error("GGUF model requires consistent QKV bias")
        var norm_dim = 0
        if archive.contains(p + "attn_q_norm.weight"):
            var q_shape = archive.shape(p + "attn_q_norm.weight")
            if len(q_shape) != 1 or q_shape[0] <= 0:
                raise Error("invalid GGUF query normalization shape")
            norm_dim = q_shape[0]
            if norm_dim != c.head_dim and (
                norm_dim != c.heads * c.head_dim or c.heads != c.kv_heads
            ):
                raise Error("unsupported GGUF QK normalization shape")
        elif archive.contains(p + "attn_k_norm.weight"):
            raise Error("GGUF key normalization requires query normalization")
        self._attn_norm = _weight(
            archive, p + "attn_norm.weight", [c.dim], c.device, c.half_weights
        )
        self._q = _projection(archive, p, "attn_q", c, c.heads, bias, norm_dim)
        self._k = _projection(
            archive, p, "attn_k", c, c.kv_heads, bias, norm_dim
        )
        self._v = _projection(archive, p, "attn_v", c, c.kv_heads, bias, 0)
        self._attn_output = _weight(
            archive,
            p + "attn_output.weight",
            [c.dim, c.heads * c.head_dim],
            c.device,
            c.half_weights,
        )
        self._ffn_norm = _weight(
            archive, p + "ffn_norm.weight", [c.dim], c.device, c.half_weights
        )
        self._gate = _weight(
            archive,
            p + "ffn_gate.weight",
            [c.hidden, c.dim],
            c.device,
            c.half_weights,
        )
        self._up = _weight(
            archive,
            p + "ffn_up.weight",
            [c.hidden, c.dim],
            c.device,
            c.half_weights,
        )
        self._down = _weight(
            archive,
            p + "ffn_down.weight",
            [c.dim, c.hidden],
            c.device,
            c.half_weights,
        )

    def run(
        self,
        x: Tensor,
        c: _ModelConfig,
        eps: Tensor,
        cosine: Tensor,
        sine: Tensor,
        mask: Optional[Tensor],
        previous: Optional[_Cache],
        mut rng: RNG,
    ) raises -> Tuple[Tensor, _Cache]:
        var normalized = _norm(x, self._attn_norm, eps)
        var q = _rope(
            self._q.apply(normalized, c.heads, c.head_dim, eps),
            cosine,
            sine,
            c.rope_dim,
        )
        var k = _round_half(
            _rope(
                self._k.apply(normalized, c.kv_heads, c.head_dim, eps),
                cosine,
                sine,
                c.rope_dim,
            )
        )
        var v = _round_half(
            self._v.apply(normalized, c.kv_heads, c.head_dim, eps)
        )
        if case .Some(cache) = previous:
            k = cache.key.cat(k, 1)
            v = cache.value.cat(v, 1)
        var attended = scaled_dot_product_attention(
            q, k, v, rng, attn_mask=mask, enable_gqa=True
        )
        var rows = x.shape()[0]
        var residual = x + linear(
            attended.permute([1, 0, 2]).reshape([rows, c.heads * c.head_dim]),
            self._attn_output,
        )
        var ffn = _norm(residual, self._ffn_norm, eps)
        var gate = linear(ffn, self._gate)
        var out = residual + linear(
            gate * gate.sigmoid() * linear(ffn, self._up), self._down
        )
        return (out^, _Cache(k^, v^))


struct GGUFTransformer(Movable):
    """Run dense Llama, Qwen2 and Qwen3 GGUF models with a per-instance KV cache.
    """

    var _config: _ModelConfig
    var _blocks: List[_DenseBlock]
    var _embedding: Tensor
    var _output: Tensor
    var _output_norm: Tensor
    var _eps: Tensor
    var _cos: Tensor
    var _sin: Tensor
    var _cache: List[_Cache]
    var _position: Int

    def __init__(
        out self,
        mut archive: GGUFArchive,
        *,
        max_context: Optional[Int] = None,
        half_weights: Bool = True,
        device: Optional[GPU] = None,
    ) raises:
        var arch = archive.scalar("general.architecture").text()
        if arch not in ("llama", "qwen2", "qwen3"):
            raise Error(t"unsupported dense GGUF architecture {arch}")
        var prefix = arch + "."
        var blocks = archive.scalar(prefix + "block_count").integer()
        var dim = archive.scalar(prefix + "embedding_length").integer()
        var hidden = archive.scalar(prefix + "feed_forward_length").integer()
        var heads = archive.scalar(prefix + "attention.head_count").integer()
        var kv_heads = archive.scalar(
            prefix + "attention.head_count_kv"
        ).integer()
        var context = archive.scalar(prefix + "context_length").integer()
        if case .Some(limit) = max_context:
            context = min(limit, context)
        if (
            blocks <= 0
            or blocks > len(archive.names()) // 9
            or dim <= 0
            or hidden <= 0
            or heads <= 0
            or kv_heads <= 0
            or heads % kv_heads
            or context <= 0
        ):
            raise Error("invalid dense GGUF model dimensions")
        var width = _int(archive, prefix + "attention.key_length", dim // heads)
        var rotary = _int(archive, prefix + "rope.dimension_count", width)
        var eps = Float32(
            archive.scalar(prefix + "attention.layer_norm_rms_epsilon").number()
        )
        var theta = archive.scalar(prefix + "rope.freq_base").number()
        if (
            width <= 0
            or heads > Int.MAX // width
            or rotary <= 0
            or rotary > width
            or rotary % 2
            or (arch == "llama" and width % 2)
            or not isfinite(eps)
            or eps <= 0
            or not isfinite(theta)
            or theta <= 0
            or _int(archive, prefix + "attention.value_length", width) != width
            or _int(archive, prefix + "attention.kv_lora_rank", 0)
            or _int(archive, prefix + "expert_count", 0)
            or _int(archive, prefix + "nextn_predict_layers", 0)
        ):
            raise Error("unsupported dense GGUF attention configuration")
        var vocab = archive.array_length("tokenizer.ggml.tokens")
        if vocab == 0:
            raise Error("GGUF model vocabulary is empty")
        var config = _ModelConfig(
            dim,
            hidden,
            heads,
            kv_heads,
            width,
            rotary,
            context,
            arch == "llama",
            half_weights,
            device.copy(),
        )
        var embedding = _weight(
            archive, "token_embd.weight", [vocab, dim], device, half_weights
        )
        var output = embedding.copy()
        if archive.contains("output.weight"):
            output = _weight(
                archive, "output.weight", [vocab, dim], device, half_weights
            )
        var output_norm = _weight(
            archive, "output_norm.weight", [dim], device, half_weights
        )
        var layers = List[_DenseBlock](capacity=blocks)
        for i in range(blocks):
            layers.append(_DenseBlock(archive, config, i))
        var half = rotary // 2
        var trig_shape: List[Int] = [context, half]
        var cells = _size(trig_shape)
        var cosine = List[Float32](capacity=cells)
        var sine = List[Float32](capacity=cells)
        var freqs = List[Float32](capacity=half)
        for i in range(half):
            freqs.append(
                1 / pow(Float32(theta), Float32(2 * i) / Float32(rotary))
            )
        for position in range(context):
            for frequency in freqs:
                var phase = Float32(position) * frequency
                cosine.append(cos(phase))
                sine.append(sin(phase))
        self._eps = _constant([], eps, device)
        self._cos = Tensor.from_typed(
            TypedTensor[.float32](cosine^, trig_shape.copy(), device=device)
        )
        self._sin = Tensor.from_typed(
            TypedTensor[.float32](sine^, trig_shape^, device=device)
        )
        self._config = config^
        self._embedding = embedding^
        self._output = output^
        self._output_norm = output_norm^
        self._blocks = layers^
        self._cache = []
        self._position = 0

    def position(self) -> Int:
        return self._position

    def max_context(self) -> Int:
        return self._config.context

    def prefill(mut self, tokens: List[Int]) raises -> Tensor:
        """Replace the cached prompt and return FP32 logits for its last token.
        """
        return self._run(tokens, 0)

    def decode(mut self, token: Int) raises -> Tensor:
        """Append a token to a successful prefill and return its FP32 logits."""
        if self._position == 0:
            raise Error("GGUF decode requires a cached prompt")
        return self._run([token], self._position)

    def _run(mut self, tokens: List[Int], start: Int) raises -> Tensor:
        ref c = self._config
        var rows = len(tokens)
        if rows == 0 or rows > c.context - start:
            raise Error("GGUF token chunk is empty or exceeds the context")
        var vocab = self._embedding.shape()[0]
        var ids = List[Int64](capacity=rows)
        for token in tokens:
            if token < 0 or token >= vocab:
                raise Error("GGUF input token is outside the vocabulary")
            ids.append(Int64(token))
        var x = self._embedding.index(
            [0], [TypedTensor[.int64](ids^, [rows], device=c.device)]
        )
        var stop = start + rows
        var cosine = self._cos.slice([Slice(start, stop), Slice()])
        var sine = self._sin.slice([Slice(start, stop), Slice()])
        var mask: Optional[Tensor] = None
        if rows > 1:
            var cells = List[Float32](capacity=_size([rows, stop]))
            for row in range(rows):
                for col in range(stop):
                    cells.append(0 if col <= start + row else -inf[.float32]())
            mask = Tensor.from_typed(
                TypedTensor[.float32](cells^, [rows, stop], device=c.device)
            )
        var next = List[_Cache](capacity=len(self._blocks))
        var rng = RNG(0)
        for i in range(len(self._blocks)):
            var previous: Optional[_Cache] = None
            if start > 0:
                previous = self._cache[i].copy()
            var result = self._blocks[i].run(
                x, c, self._eps, cosine, sine, mask, previous, rng
            )
            x = result[0].copy()
            next.append(result[1].copy())
        var last = x.slice([Slice(rows - 1, rows), Slice()])
        var logits = linear(
            _norm(last, self._output_norm, self._eps), self._output
        ).reshape([vocab])
        self._cache = next^
        self._position = stop
        return logits^
