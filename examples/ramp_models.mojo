"""Small dense, convolutional, recurrent, and Transformer probes."""

from std.math import sin, cos
from std.testing import assert_true, assert_equal
from micromojo import BatchNorm, Conv2d, Device, Embedding, LayerNorm, Linear, RMSNorm, RNG, log_softmax, max_pool2d
from micromojo.nn import ExpertRoutes, scaled_dot_product_attention, sigmoid, silu, tanh
from ramp_common import BATCH, TOKENS, WIDTH, VOCAB, F32, I32, Model


struct CNN(Model):
    var conv: Conv2d
    var head: Linear

    def __init__(out self, device: Device, mut rng: RNG) raises:
        self.conv = Conv2d(1, 3, 3, device, rng, padding=1)
        self.head = Linear(3 * 3 * 3, 3, device, rng)

    def __call__(self, x: F32) raises -> F32:
        return self.head(max_pool2d(self.conv(x).relu()).flatten())

    def parameters(self) -> List[F32]:
        var p = self.conv.parameters()
        p.extend(self.head.parameters())
        return p^


struct Residual(Model):
    var c1: Conv2d
    var c2: Conv2d
    var bn1: BatchNorm
    var bn2: BatchNorm
    var head: Linear

    def __init__(out self, device: Device, mut rng: RNG) raises:
        self.c1 = Conv2d(3, 3, 3, device, rng, padding=1)
        self.c2 = Conv2d(3, 3, 3, device, rng, padding=1)
        self.bn1 = BatchNorm(3, device)
        self.bn2 = BatchNorm(3, device)
        self.head = Linear(3, 3, device, rng)

    def block(self, x: F32, *, training: Bool = True, update_stats: Bool = True) raises -> F32:
        var h = self.bn1(self.c1(x), training=training, update_stats=update_stats).relu()
        h = self.bn2(self.c2(h), training=training, update_stats=update_stats)
        return h.add_relu(x)

    def __call__(self, x: F32) raises -> F32:
        return self.head(self.block(x).flatten(2).mean(-1))

    def parameters(self) -> List[F32]:
        var p = self.c1.parameters()
        p.extend(self.c2.parameters())
        p.extend(self.bn1.parameters())
        p.extend(self.bn2.parameters())
        p.extend(self.head.parameters())
        return p^


struct LSTM(Model):
    var input_gates: List[Linear]
    var recurrent: List[F32]
    var head: Linear

    def __init__(out self, device: Device, mut rng: RNG) raises:
        self.input_gates = []
        self.recurrent = []
        for _ in range(4):
            self.input_gates.append(Linear(WIDTH, WIDTH, device, rng))
            self.recurrent.append(rng.uniform([WIDTH, WIDTH], -0.3, 0.3, device))
        self.head = Linear(WIDTH, 3, device, rng)

    def __call__(self, x: F32) raises -> F32:
        var h = F32.full([BATCH, WIDTH], 0, x.device())
        var c = F32.full([BATCH, WIDTH], 0, x.device())
        for t in range(TOKENS):
            var xt = x.select(1, t)
            var gates = List[F32]()
            for i in range(4):
                gates.append(self.input_gates[i](xt) + h @ self.recurrent[i])
            c = sigmoid(gates[1]) * c + sigmoid(gates[0]) * tanh(gates[2])
            h = sigmoid(gates[3]) * tanh(c)
        return self.head(h)

    def parameters(self) -> List[F32]:
        var p = List[F32]()
        for gate in self.input_gates:
            p.extend(gate.parameters())
        p.extend(self.recurrent.copy())
        p.extend(self.head.parameters())
        return p^


struct Transformer(Model):
    """One pre-norm causal block; modern=True adds RMSNorm, GQA, RoPE, SwiGLU."""

    comptime dtype = DType.int32

    var modern: Bool
    var moe: Bool
    var embedding: Embedding
    var position: F32
    var q: F32
    var k: F32
    var v: F32
    var output: F32
    var up: F32
    var down: F32
    var gate: F32
    var layers: List[LayerNorm]
    var rms: List[RMSNorm]
    var head: F32
    var mask: F32
    var rotations: F32
    var router: F32
    var expert_up: List[F32]
    var expert_gate: List[F32]
    var expert_down: List[F32]

    def __init__(out self, device: Device, mut rng: RNG, modern: Bool, moe: Bool = False) raises:
        self.modern = modern
        self.moe = moe
        self.embedding = Embedding(VOCAB, WIDTH, device, rng)
        self.position = rng.uniform([TOKENS, WIDTH], -0.1, 0.1, device, requires_grad=not modern)
        self.q = rng.uniform([WIDTH, WIDTH], -0.3, 0.3, device)
        var kv_width = 4 if modern else WIDTH
        self.k = rng.uniform([WIDTH, kv_width], -0.3, 0.3, device)
        self.v = rng.uniform([WIDTH, kv_width], -0.3, 0.3, device)
        self.output = rng.uniform([WIDTH, WIDTH], -0.3, 0.3, device)
        self.up = rng.uniform([WIDTH, 13], -0.3, 0.3, device, requires_grad=not moe)
        self.down = rng.uniform([13, WIDTH], -0.3, 0.3, device, requires_grad=not moe)
        self.gate = rng.uniform([WIDTH, 13], -0.3, 0.3, device, requires_grad=modern and not moe)
        self.head = rng.uniform([WIDTH, VOCAB], -0.3, 0.3, device)
        self.layers = [LayerNorm(WIDTH, device) for _ in range(0 if modern else 3)]
        self.rms = [RMSNorm(WIDTH, device) for _ in range(3 if modern else 0)]
        var mask = List[Float32]()
        var rotation = List[Float32](length=TOKENS * 16, fill=0)
        for t in range(TOKENS):
            for j in range(TOKENS):
                mask.append(Float32(-1e9) if j > t else Float32(0))
            for pair in range(2):
                var angle = Float64(t) * (1.0 if pair == 0 else 0.01)
                var i = t * 16 + pair * 2 * 4 + pair * 2
                rotation[i] = Float32(cos(angle))
                rotation[i + 1] = Float32(sin(angle))
                rotation[i + 4] = -Float32(sin(angle))
                rotation[i + 5] = Float32(cos(angle))
        self.mask = F32(mask, [1, TOKENS, TOKENS], device)
        self.rotations = F32(rotation, [TOKENS, 4, 4], device)
        self.router = rng.uniform([WIDTH, 4], -0.3, 0.3, device, requires_grad=moe)
        self.expert_up = []
        self.expert_gate = []
        self.expert_down = []
        if moe:
            for _ in range(4):
                self.expert_up.append(rng.uniform([WIDTH, 13], -0.3, 0.3, device))
                self.expert_gate.append(rng.uniform([WIDTH, 13], -0.3, 0.3, device))
                self.expert_down.append(rng.uniform([13, WIDTH], -0.3, 0.3, device))

    def norm(self, x: F32, i: Int) raises -> F32:
        var y = self.rms[i](x) if self.modern else self.layers[i](x)
        return y.reshape([-1, WIDTH])

    def routing(self, logits: F32) raises -> F32:
        var pair = logits.top_two()
        var weights = log_softmax(pair[1]).exp()
        # The dense expert loop still consumes one weight per expert.
        return (pair[0].one_hot(logits.shape()[1]) * weights.reshape([-1, 2, 1])).sum(1)

    def dense_experts(self, z: F32) raises -> F32:
        """Dense reference for the packed feed-forward path."""
        var weights = _dense_routing(z @ self.router)
        var result = F32.full(z.shape(), 0, z.device())
        for e in range(len(self.expert_up)):
            var gate = z @ self.expert_gate[e]
            var expert = ((z @ self.expert_up[e]) * silu(gate)) @ self.expert_down[e]
            result = result + expert * weights.narrow(-1, e, 1)
        return result^

    def feed_forward(self, z: F32) raises -> F32:
        if self.moe:
            var routes = ExpertRoutes(z @ self.router)
            var rows = z.gather(routes.token_ids)
            var gate = routes.matmul(rows, self.expert_gate)
            var hidden = routes.matmul(rows, self.expert_up) * silu(gate)
            var result = routes.matmul(hidden, self.expert_down) * routes.weights.reshape([-1, 1])
            return result.scatter_add(routes.token_ids, z.shape()[0])
        var ff = z @ self.up
        if self.modern:
            var gate = z @ self.gate
            ff = ff * silu(gate)
        else:
            ff = ff.relu()
        return ff @ self.down

    def heads(self, x: F32, count: Int) raises -> F32:
        return x.reshape([BATCH, TOKENS, count, 4]).permute([0, 2, 1, 3])

    def rope(self, x: F32, count: Int) raises -> F32:
        var rows = x.permute([2, 0, 1, 3]).reshape([TOKENS, BATCH * count, 4])
        return (rows @ self.rotations).reshape([TOKENS, BATCH, count, 4]).permute([1, 2, 0, 3])

    def __call__(self, x: I32) raises -> F32:
        var h = self.embedding(x)
        if not self.modern:
            h = h + self.position
        var z = self.norm(h, 0)
        var kv_heads = 1 if self.modern else 2
        var q = self.heads(z @ self.q, 2)
        var k = self.heads(z @ self.k, kv_heads)
        var v = self.heads(z @ self.v, kv_heads)
        if self.modern:
            q = self.rope(q, 2)
            k = self.rope(k, 1).expand([BATCH, 2, TOKENS, 4])
            v = v.expand([BATCH, 2, TOKENS, 4])
        q = q.reshape([BATCH * 2, TOKENS, 4])
        k = k.reshape([BATCH * 2, TOKENS, 4])
        v = v.reshape([BATCH * 2, TOKENS, 4])
        var context = scaled_dot_product_attention(q, k, v, mask=self.mask.copy())
        context = context.reshape([BATCH, 2, TOKENS, 4]).permute([0, 2, 1, 3]).reshape([-1, WIDTH])
        h = h + (context @ self.output).reshape([BATCH, TOKENS, WIDTH])
        z = self.norm(h, 1)
        h = h + self.feed_forward(z).reshape([BATCH, TOKENS, WIDTH])
        return self.norm(h, 2) @ self.head

    def parameters(self) -> List[F32]:
        var p: List[F32] = [
            self.embedding.weight.copy(),
            self.q.copy(),
            self.k.copy(),
            self.v.copy(),
            self.output.copy(),
            self.head.copy(),
        ]
        for norm in self.rms:
            p.extend(norm.parameters())
        if self.moe:
            p.append(self.router.copy())
            p.extend(self.expert_up.copy())
            p.extend(self.expert_gate.copy())
            p.extend(self.expert_down.copy())
        else:
            p.append(self.up.copy())
            p.append(self.down.copy())
            if self.modern:
                p.append(self.gate.copy())
        if not self.modern:
            p.append(self.position.copy())
            for norm in self.layers:
                p.extend(norm.parameters())
        return p^


def check_causality(model: Transformer, x: I32) raises:
    var altered = I32([0, 1, 2, 3, 9, 4, 3, 2, 1, 10], [BATCH, TOKENS], x.device())
    var original = model(x).values()
    var changed = model(altered).values()
    var final_difference: Float64 = 0
    for b in range(BATCH):
        for t in range(TOKENS):
            for c in range(VOCAB):
                var i = (b * TOKENS + t) * VOCAB + c
                var difference = abs(Float64(original[i]) - Float64(changed[i]))
                if t + 1 < TOKENS:
                    assert_true(difference < 1e-6, "future token affected past logits")
                else:
                    final_difference += difference
    assert_true(final_difference > 1e-3, "token change was ignored")


def _dense_routing(logits: F32) raises -> F32:
    """Original pairwise equations, independent of top_two and packing."""
    var ties = F32([Float32(1) if j < i else Float32(0) for i in range(4) for j in range(4)], [1, 4, 4], logits.device())
    var a = logits.reshape([-1, 4, 1])
    var b = logits.reshape([-1, 1, 4])
    var ranks = (b.gt(a) + b.eq(a) * ties).sum(-1)
    var selected = F32.full([], 2, logits.device()).gt(ranks)
    var masked = log_softmax(logits).exp() * selected
    return masked / masked.sum(-1, keepdim=True)


def check_routing(model: Transformer, device: Device) raises:
    var logits = F32([0, 0, 0, 0, 1, 4, 3, 2, 2, 2, 3, 2], [3, 4], device, requires_grad=True)
    var routed = model.routing(logits)
    var weights = routed.values()
    # The selected IDs are exact. exp(-log(2)) can round below 0.5.
    var expected_ids: List[Int32] = [0, 1, 1, 2, 2, 0]
    assert_equal(logits.top_two()[0].values(), expected_ids)
    assert_true(abs(weights[0] - 0.5) <= 1e-7)
    assert_equal(weights[0], weights[1])
    assert_equal(weights[2], Float32(0))
    assert_equal(weights[3], Float32(0))
    assert_equal(weights[4], Float32(0))
    assert_equal(weights[7], Float32(0))
    assert_true(weights[5] > weights[6] and weights[6] > 0)
    assert_true(abs(weights[5] + weights[6] - 1) < 1e-6)

    # Round-trip token rows through the packed routes before applying any experts.
    var routes = ExpertRoutes(logits)
    var tokens = F32([1, 2, 3, 4, 5, 6], [3, 2], device)
    var rows = tokens.gather(routes.token_ids) * routes.weights.reshape([-1, 1])
    var restored = rows.scatter_add(routes.token_ids, 3)
    assert_true((restored - tokens).square().max().item() < 1e-10)

    # Independent dense reference, including a tie for the second slot.
    var dense = _dense_routing(logits)
    var expected = dense.values()
    var seed = F32([1, 2, 3, 4], [4], device)
    (dense * seed).sum().backward()
    var reference = logits.grad().values()
    logits.zero_grad()
    (routed * seed).sum().backward()
    var actual = logits.grad().values()
    for i in range(len(weights)):
        assert_true(abs(weights[i] - expected[i]) < 1e-6)
        assert_true(abs(actual[i] - reference[i]) < 1e-6)
