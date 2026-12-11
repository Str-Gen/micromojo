"""Small dense, convolutional, recurrent, and Transformer probes."""

from std.math import sin, cos
from std.testing import assert_true, assert_equal
from micromojo import Conv2d, Device, Linear, RNG, log_softmax, max_pool2d
from ramp_common import BATCH, TOKENS, WIDTH, VOCAB, F32, I32, Model, sigmoid, tanh, norm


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
    var scales: List[F32]
    var biases: List[F32]
    var head: Linear

    def __init__(out self, device: Device, mut rng: RNG) raises:
        self.c1 = Conv2d(3, 3, 3, device, rng, padding=1)
        self.c2 = Conv2d(3, 3, 3, device, rng, padding=1)
        self.scales = []
        self.biases = []
        for _ in range(2):
            self.scales.append(F32.full([3], 1, device, requires_grad=True))
            self.biases.append(F32.full([3], 0, device, requires_grad=True))
        self.head = Linear(3, 3, device, rng)

    def batch_norm(self, x: F32, i: Int) raises -> F32:
        # Training statistics over N,H,W; no inference running statistics.
        var rows = x.permute([0, 2, 3, 1]).reshape([-1, 3])
        var centered = rows - rows.mean(0, keepdim=True)
        var y = centered / (centered.square().mean(0, keepdim=True) + 1e-5).sqrt()
        return (y * self.scales[i] + self.biases[i]).reshape([BATCH, 7, 7, 3]).permute([0, 3, 1, 2])

    def __call__(self, x: F32) raises -> F32:
        var h = self.batch_norm(self.c1(x), 0).relu()
        h = (self.batch_norm(self.c2(h), 1) + x).relu()
        return self.head(h.mean(-1).mean(-1))

    def parameters(self) -> List[F32]:
        var p = self.c1.parameters()
        p.extend(self.c2.parameters())
        p.extend(self.scales.copy())
        p.extend(self.biases.copy())
        p.extend(self.head.parameters())
        return p^


struct LSTM(Model):
    var input_gates: List[Linear]
    var recurrent: List[F32]
    var selectors: List[F32]
    var head: Linear

    def __init__(out self, device: Device, mut rng: RNG) raises:
        self.input_gates = []
        self.recurrent = []
        self.selectors = []
        for _ in range(4):
            self.input_gates.append(Linear(WIDTH, WIDTH, device, rng))
            self.recurrent.append(rng.uniform([WIDTH, WIDTH], -0.3, 0.3, device))
        for t in range(TOKENS):
            self.selectors.append(I32([Int32(t)], [1], device).one_hot(TOKENS).reshape([1, TOKENS, 1]))
        self.head = Linear(WIDTH, 3, device, rng)

    def __call__(self, x: F32) raises -> F32:
        var h = F32.full([BATCH, WIDTH], 0, x.device())
        var c = F32.full([BATCH, WIDTH], 0, x.device())
        for t in range(TOKENS):
            var xt = (x * self.selectors[t]).sum(1)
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

    var modern: Bool
    var moe: Bool
    var embedding: F32
    var position: F32
    var q: F32
    var k: F32
    var v: F32
    var output: F32
    var up: F32
    var down: F32
    var gate: F32
    var scales: List[F32]
    var biases: List[F32]
    var head: F32
    var mask: F32
    var rotations: F32
    var router: F32
    var expert_up: List[F32]
    var expert_gate: List[F32]
    var expert_down: List[F32]
    var expert_selectors: List[F32]
    var tie_order: F32

    def __init__(out self, device: Device, mut rng: RNG, modern: Bool, moe: Bool = False) raises:
        self.modern = modern
        self.moe = moe
        self.embedding = rng.uniform([VOCAB, WIDTH], -0.3, 0.3, device)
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
        self.scales = []
        self.biases = []
        for _ in range(3):
            self.scales.append(F32.full([WIDTH], 1, device, requires_grad=True))
            self.biases.append(F32.full([WIDTH], 0, device, requires_grad=not modern))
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
        self.expert_selectors = []
        if moe:
            for e in range(4):
                self.expert_up.append(rng.uniform([WIDTH, 13], -0.3, 0.3, device))
                self.expert_gate.append(rng.uniform([WIDTH, 13], -0.3, 0.3, device))
                self.expert_down.append(rng.uniform([13, WIDTH], -0.3, 0.3, device))
                self.expert_selectors.append(I32([Int32(e)], [1], device).one_hot(4))
        var ties = List[Float32]()
        for i in range(4):
            for j in range(4):
                ties.append(Float32(1) if j < i else Float32(0))
        self.tie_order = F32(ties, [1, 4, 4], device)

    def routing(self, logits: F32) raises -> F32:
        # Rank by descending score, breaking exact ties by lower expert id.
        # Comparisons are deliberately untracked; selected scores stay tracked.
        var a = logits.reshape([-1, 4, 1])
        var b = logits.reshape([-1, 1, 4])
        var ranks = (b.gt(a) + b.eq(a) * self.tie_order).sum(-1)
        var selected = F32.full([], 2, logits.device()).gt(ranks)
        var weights = log_softmax(logits).exp() * selected
        return weights / weights.sum(-1, keepdim=True)

    def feed_forward(self, z: F32) raises -> F32:
        if self.moe:
            var weights = self.routing(z @ self.router)
            var result = F32.full([BATCH * TOKENS, WIDTH], 0, z.device())
            for e in range(4):
                var gate = z @ self.expert_gate[e]
                var expert = ((z @ self.expert_up[e]) * gate * sigmoid(gate)) @ self.expert_down[e]
                var weight = (weights * self.expert_selectors[e]).sum(-1, keepdim=True)
                result = result + expert * weight
            return result^
        var ff = z @ self.up
        if self.modern:
            var gate = z @ self.gate
            ff = ff * (gate * sigmoid(gate))
        else:
            ff = ff.relu()
        return ff @ self.down

    def heads(self, x: F32, count: Int) raises -> F32:
        return x.reshape([BATCH, TOKENS, count, 4]).permute([0, 2, 1, 3])

    def rope(self, x: F32, count: Int) raises -> F32:
        var rows = x.permute([2, 0, 1, 3]).reshape([TOKENS, BATCH * count, 4])
        return (rows @ self.rotations).reshape([TOKENS, BATCH, count, 4]).permute([1, 2, 0, 3])

    def __call__(self, x: F32) raises -> F32:
        # One-hot @ weight is an exact dense embedding with a weight gradient.
        var h = (x.reshape([-1, VOCAB]) @ self.embedding).reshape([BATCH, TOKENS, WIDTH])
        if not self.modern:
            h = h + self.position
        var z = norm(h, self.scales[0], self.biases[0], self.modern).reshape([-1, WIDTH])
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
        var scores = q.matmul(k, transpose_b=True) * 0.5 + self.mask
        var context = log_softmax(scores).exp() @ v
        context = context.reshape([BATCH, 2, TOKENS, 4]).permute([0, 2, 1, 3]).reshape([-1, WIDTH])
        h = h + (context @ self.output).reshape([BATCH, TOKENS, WIDTH])
        z = norm(h, self.scales[1], self.biases[1], self.modern).reshape([-1, WIDTH])
        h = h + self.feed_forward(z).reshape([BATCH, TOKENS, WIDTH])
        return norm(h, self.scales[2], self.biases[2], self.modern).reshape([-1, WIDTH]) @ self.head

    def parameters(self) -> List[F32]:
        var p: List[F32] = [
            self.embedding.copy(),
            self.q.copy(),
            self.k.copy(),
            self.v.copy(),
            self.output.copy(),
            self.head.copy(),
        ]
        p.extend(self.scales.copy())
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
            p.extend(self.biases.copy())
        return p^


def check_causality(model: Transformer, x: F32) raises:
    var altered = I32([0, 1, 2, 3, 9, 4, 3, 2, 1, 10], [BATCH, TOKENS], x.device()).one_hot(VOCAB)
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


def check_routing(model: Transformer, device: Device) raises:
    var logits = F32([0, 0, 0, 0, 1, 4, 3, 2], [2, 4], device)
    var weights = model.routing(logits).values()
    assert_equal(weights[0], Float32(0.5))
    assert_equal(weights[1], Float32(0.5))
    assert_equal(weights[2], Float32(0))
    assert_equal(weights[3], Float32(0))
    assert_equal(weights[4], Float32(0))
    assert_equal(weights[7], Float32(0))
    assert_true(weights[5] > weights[6] and weights[6] > 0)
    assert_true(abs(weights[5] + weights[6] - 1) < 1e-6)
