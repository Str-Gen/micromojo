"""Multi-head latent attention with a shared KV cache and decoupled RoPE.

A small version of the algebra in DeepSeek-V2 §2.1. The compressed and
explicit forms share weights, including low-rank query projections.
"""

from std.math import sqrt
from std.testing import assert_equal
from micromojo import Device, RNG, log_softmax
from micromojo.nn import scaled_dot_product_attention
from ramp_common import BATCH, TOKENS, WIDTH, F32, Model
from ramp_sequence import check_vjp, close, rope, rotations


struct LatentAttention(Model):
    var query_down: F32
    var query_up: F32
    var kv_down: F32
    var position: F32
    var keys: List[F32]
    var values: List[F32]
    var output: F32
    var rotation: F32

    def __init__(
        out self, device: Device, mut rng: RNG, *, width: Int = WIDTH, length: Int = TOKENS,
        heads: Int = 2, rank: Int = 3, classes: Int = 3, train: Bool = True,
    ) raises:
        if heads <= 0 or width < 2 or width % heads or rank <= 0 or rank + 4 > 128:
            raise Error("invalid latent attention dimensions")

        def matrix(rows: Int, cols: Int) raises {mut rng, imm} -> F32:
            var bound = 1 / sqrt(Float64(rows))
            return rng.uniform([rows, cols], -bound, bound, device, requires_grad=train)

        var d = width // heads
        self.query_down = matrix(width, width // 2)
        self.query_up = matrix(width // 2, heads * (d + 4))
        self.kv_down = matrix(width, rank)
        self.position = matrix(width, 4)
        self.keys = [matrix(rank, d) for _ in range(heads)]
        self.values = [matrix(rank, d) for _ in range(heads)]
        self.output = matrix(width, classes)
        self.rotation = rotations(device, length)

    def parameters(self) -> List[F32]:
        var p: List[F32] = [self.query_down.copy(), self.query_up.copy(), self.kv_down.copy(), self.position.copy()]
        p.extend(self.keys.copy())
        p.extend(self.values.copy())
        p.append(self.output.copy())
        return p^

    def cache(self, x: F32, offset: Int = 0) raises -> F32:
        """Save just the latent vector and one rotary key per token for all heads."""
        var angle = self.rotation.narrow(0, offset, x.shape()[1])
        return F32.cat([x @ self.kv_down, rope(x @ self.position, angle)], -1)

    def attend(self, x: F32, cache: F32, *, dense_mask: Optional[F32] = None) raises -> F32:
        """Read the final T queries of an S-token prefix. A mask selects the dense oracle."""
        var t = x.shape()[1]
        var s = cache.shape()[1]
        var rank = self.kv_down.shape()[1]
        var d = self.keys[0].shape()[1]
        var angle = self.rotation.narrow(0, s - t, t)
        var queries = x @ self.query_down @ self.query_up
        var outputs = List[F32]()
        var folded = List[F32]()
        var heads = len(self.keys)
        for h in range(heads):
            var start = h * (d + 4)
            var q = queries.narrow(-1, start, d)
            var r = rope(queries.narrow(-1, start + d, 4), angle)
            if case .some(mask) = dense_mask:
                var c = cache.narrow(-1, 0, rank)
                var k = F32.cat([c @ self.keys[h], cache.narrow(-1, rank, 4)], -1)
                var scores = F32.cat([q^, r^], -1).matmul(k, transpose_b=True) / sqrt(Float64(d + 4))
                outputs.append(log_softmax(scores + mask).exp() @ (c @ self.values[h]))
            else:
                # q (c Wk)^T = (q Wk^T) c^T. Share one KV head across queries.
                folded.extend([q.matmul(self.keys[h], transpose_b=True), r^])
        if folded:
            var adjusted = F32.cat(folded, -1) * sqrt(Float64(rank + 4) / Float64(d + 4))
            var mixed = scaled_dot_product_attention(adjusted, cache, cache, heads=heads, causal=True)
            for h in range(heads):
                # P (c Wv) = (P c) Wv. Skip the four rotary output columns.
                outputs.append(mixed.narrow(-1, h * (rank + 4), rank) @ self.values[h])
        return F32.cat(outputs, -1).reshape([-1, self.output.shape()[0]]) @ self.output

    def __call__(self, x: F32) raises -> F32:
        return self.attend(x, self.cache(x))


def check_latent(model: LatentAttention, device: Device) raises:
    var rng = RNG(38)
    var x = rng.uniform([BATCH, TOKENS, WIDTH], -1, 1, device)
    var cache = model.cache(x)
    assert_equal(cache.shape(), [BATCH, TOKENS, 7])
    var last = x.narrow(1, TOKENS - 1, 1)
    var prefix = model.cache(x.narrow(1, 0, TOKENS - 1))
    var appended = F32.cat([prefix^, model.cache(last, TOKENS - 1)], 1)
    close(cache, appended)
    var y = model(x)
    close(model.attend(last, appended), y.reshape([BATCH, TOKENS, 3]).select(1, TOKENS - 1))
    var mask = [Float32(0) if j <= i else Float32(-1e9) for i in range(TOKENS) for j in range(TOKENS)]
    var ref_y = model.attend(x, cache, dense_mask=F32(mask, [1, TOKENS, TOKENS], device))
    var seed = rng.uniform(y.shape(), -1, 1, device, requires_grad=False)
    var params = model.parameters()
    params.append(x.copy())
    check_vjp(y, ref_y, seed, params)
    print("  latent cache append, suffix decode, dense output and all gradients PASS")
