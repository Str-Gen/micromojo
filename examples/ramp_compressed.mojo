"""Causal sliding-window attention mixed with learned summaries of older blocks.

Each token queries the completed blocks once. Treat positions within a block
as query heads so the summary keys and values never need to be repeated.
"""

from std.math import ceildiv, sqrt
from micromojo import Device, RNG, softmax
from micromojo.nn import scaled_dot_product_attention, sigmoid
from ramp_common import BATCH, TOKENS, WIDTH, F32, Model
from ramp_sequence import check_vjp, close


struct CompressedAttention(Model):
    var block: Int
    var query: F32
    var kv: F32
    var score: F32
    var gate: F32
    var output: F32

    def __init__(
        out self, device: Device, mut rng: RNG, *, width: Int = WIDTH, block: Int = 2,
        classes: Int = 3, train: Bool = True,
    ) raises:
        if block < 1 or width < 1 or width > 128:
            raise Error("expected positive block size and width in 1..128")
        self.block = block
        var bound = 1 / sqrt(Float64(width))

        def matrix(cols: Int) raises {mut rng, imm} -> F32:
            return rng.uniform([width, cols], -bound, bound, device, requires_grad=train)

        self.query = matrix(width)
        self.kv = matrix(width)
        self.score = matrix(width)
        self.gate = matrix(width)
        self.output = matrix(classes)

    def parameters(self) -> List[F32]:
        return [self.query.copy(), self.kv.copy(), self.score.copy(), self.gate.copy(), self.output.copy()]

    def masks(self, t: Int) raises -> List[F32]:
        """Only for the dense reference. Position zero in memory is a null entry."""
        var r = self.block
        var blocks = ceildiv(t, r)
        var local = [Float32(0) if i - r < j <= i else Float32(-1e9) for i in range(t) for j in range(t)]
        var past = [Float32(0) if j <= i // r else Float32(-1e9) for i in range(t) for j in range(blocks)]
        return [F32(local, [1, t, t], self.query.device()), F32(past, [1, t, blocks], self.query.device())]

    def attend(self, x: F32, masks: List[F32] = []) raises -> F32:
        var shape = x.shape()
        var b, t, d = shape[0], shape[1], shape[2]
        var r = self.block
        var blocks = ceildiv(t, r)
        var padded = blocks * r
        var q = x @ self.query
        var kv = x @ self.kv
        # A channel can learn to favor a different token in each block.
        # The current (possibly partial) block never contributes a summary.
        shape = [b, blocks - 1, r, d]
        var logits = (x @ self.score).narrow(1, 0, padded - r).reshape(shape.copy())
        var values = kv.narrow(1, 0, padded - r).reshape(shape^)
        var summary = (softmax(logits, 2) * values).sum(2)
        var memory = F32.cat([F32.full([b, 1, d], 0, x.device()), summary^], 1)
        var local: F32
        var past: F32
        if masks:
            local = scaled_dot_product_attention(q, kv, kv, mask=masks[0].copy())
            past = scaled_dot_product_attention(q, memory, memory, mask=masks[1].copy())
        else:
            local = scaled_dot_product_attention(q, kv, kv, causal=True, window=r)
            if padded > t:
                q = F32.cat([q.copy(), F32.full([b, padded - t, d], 0, x.device())], 1)
            var grouped = q.reshape([b, blocks, r * d])
            past = scaled_dot_product_attention(grouped, memory, memory, heads=r, causal=True).reshape([b, padded, d])
            if padded > t:
                past = past.narrow(1, 0, t)
        var mixed = local + sigmoid(x @ self.gate) * (past - local)
        return mixed.reshape([b * t, d]) @ self.output

    def __call__(self, x: F32) raises -> F32:
        return self.attend(x)


def check_compressed(model: CompressedAttention, device: Device) raises:
    var rng = RNG(83)
    var x = rng.uniform([BATCH, TOKENS, WIDTH], -1, 1, device)
    var y = model(x)
    with device.no_grad():
        for t in range(1, TOKENS):
            var prefix = model(x.narrow(1, 0, t))
            close(prefix, y.reshape([BATCH, TOKENS, 3]).narrow(1, 0, t).reshape([-1, 3]))
    var ref_y = model.attend(x, model.masks(TOKENS))
    var seed = rng.uniform(y.shape(), -1, 1, device, requires_grad=False)
    var params = model.parameters()
    params.append(x.copy())
    check_vjp(y, ref_y, seed, params)
    print("  completed blocks, every prefix, dense output and all gradients PASS")
