"""Attention and selective state-space equations using existing tensor ops.

These are unfused references. Neither the online softmax graph nor the unrolled
selective scan claims the IO/memory properties of a specialized GPU kernel.
"""

from std.math import sin, cos
from std.testing import assert_true, assert_equal
from micromojo import Device, Linear, RNG, log_softmax
from ramp_common import BATCH, TOKENS, WIDTH, F32, I32, Model, sigmoid, softplus, finite


def selectors(device: Device) raises -> List[F32]:
    var result = List[F32]()
    for t in range(TOKENS):
        result.append(I32([Int32(t)], [1], device).one_hot(TOKENS).reshape([1, TOKENS, 1]))
    return result^


def token(x: F32, selection: F32) raises -> F32:
    return (x * selection).sum(1)


def rotations(device: Device) raises -> F32:
    var values = List[Float32](length=TOKENS * 16, fill=0)
    for t in range(TOKENS):
        for pair in range(2):
            var angle = Float64(t) * (1.0 if pair == 0 else 0.01)
            var i = t * 16 + pair * 10
            values[i] = Float32(cos(angle))
            values[i + 1] = Float32(sin(angle))
            values[i + 4] = -Float32(sin(angle))
            values[i + 5] = Float32(cos(angle))
    return F32(values, [TOKENS, 4, 4], device)


def rope(x: F32, rotation: F32) raises -> F32:
    return (x.permute([1, 0, 2]) @ rotation).permute([1, 0, 2])


def feature_map(x: F32) raises -> F32:
    # ELU(x) + 1, strictly positive, without evaluating exp(large positive x).
    return x.relu() + (x - x.relu()).exp()


def linear_attention(q: F32, k: F32, v: F32) raises -> F32:
    var numerator = q @ k.matmul(v, transpose_a=True)
    var denominator = (q * k.sum(1, keepdim=True)).sum(-1, keepdim=True)
    return numerator / (denominator + 1e-6)


def causal_linear(q: F32, k: F32, v: F32, selection: List[F32]) raises -> F32:
    var state = F32.full([BATCH, 4, 4], 0, q.device())
    var normalizer = F32.full([BATCH, 4], 0, q.device())
    var result = F32.full([BATCH, TOKENS, 4], 0, q.device())
    for t in range(TOKENS):
        var qt = token(q, selection[t])
        var kt = token(k, selection[t])
        var vt = token(v, selection[t])
        state = state + kt.reshape([BATCH, 4, 1]) * vt.reshape([BATCH, 1, 4])
        normalizer = normalizer + kt
        var numerator = (qt.reshape([BATCH, 1, 4]) @ state).reshape([BATCH, 4])
        var y = numerator / ((qt * normalizer).sum(-1, keepdim=True) + 1e-6)
        result = result + y.reshape([BATCH, 1, 4]) * selection[t]
    return result^


def online_softmax(q: F32, k: F32, v: F32, selection: List[F32]) raises -> F32:
    """One-key tiles with online max/normalizer, exact dense attention equations.

    Autograd retains this unfused graph. This is NOT a FlashAttention kernel.
    """
    var maximum = F32.full([BATCH, TOKENS, 1], -1e9, q.device())
    var denominator = F32.full([BATCH, TOKENS, 1], 0, q.device())
    var numerator = F32.full([BATCH, TOKENS, 4], 0, q.device())
    for t in range(TOKENS):
        var kt = token(k, selection[t]).reshape([BATCH, 1, 4])
        var vt = token(v, selection[t]).reshape([BATCH, 1, 4])
        var score = q.matmul(kt, transpose_b=True) * 0.5
        # Treat stability shifts as constants; quotient invariance preserves gradients.
        var next_max = maximum.maximum(score)
        var correction = (maximum - next_max).exp()
        var probability = (score - next_max).exp()
        numerator = numerator * correction + probability * vt
        denominator = denominator * correction + probability
        maximum = next_max^
    return numerator / denominator


struct Attention(Model):
    """0=SDPA, 1=RoPE SDPA, 2=linear, 3=causal linear, 4=online softmax."""

    var query: Linear
    var key: Linear
    var value: Linear
    var head: Linear
    var kind: Int
    var selection: List[F32]
    var rotation: F32

    def __init__(out self, device: Device, mut rng: RNG, kind: Int) raises:
        self.query = Linear(WIDTH, 4, device, rng)
        self.key = Linear(WIDTH, 4, device, rng)
        self.value = Linear(WIDTH, 4, device, rng)
        self.head = Linear(4, 3, device, rng)
        self.kind = kind
        self.selection = selectors(device)
        self.rotation = rotations(device)

    def __call__(self, x: F32) raises -> F32:
        var rows = x.reshape([-1, WIDTH])
        var q = self.query(rows).reshape([BATCH, TOKENS, 4])
        var k = self.key(rows).reshape([BATCH, TOKENS, 4])
        var v = self.value(rows).reshape([BATCH, TOKENS, 4])
        var y: F32
        if self.kind == 2:
            y = linear_attention(feature_map(q), feature_map(k), v)
        elif self.kind == 3:
            y = causal_linear(feature_map(q), feature_map(k), v, self.selection)
        elif self.kind == 4:
            y = online_softmax(q, k, v, self.selection)
        else:
            if self.kind == 1:
                q = rope(q, self.rotation)
                k = rope(k, self.rotation)
            y = log_softmax(q.matmul(k, transpose_b=True) * 0.5).exp() @ v
        return self.head(y.reshape([-1, 4]))

    def parameters(self) -> List[F32]:
        var p = self.query.parameters()
        p.extend(self.key.parameters())
        p.extend(self.value.parameters())
        p.extend(self.head.parameters())
        return p^


struct SelectiveSSM(Model):
    """Mamba-1 selective recurrence, state size 3, no parallel scan kernel."""

    var log_a: F32
    var skip: F32
    var delta_in: Linear
    var delta_out: Linear
    var input_b: Linear
    var input_c: Linear
    var selection: List[F32]

    def __init__(out self, device: Device, mut rng: RNG) raises:
        self.log_a = rng.uniform([WIDTH, 3], -0.5, 0.5, device)
        self.skip = F32.full([WIDTH], 1, device, requires_grad=True)
        self.delta_in = Linear(WIDTH, 1, device, rng)
        self.delta_out = Linear(1, WIDTH, device, rng)
        self.input_b = Linear(WIDTH, 3, device, rng)
        self.input_c = Linear(WIDTH, 3, device, rng)
        self.selection = selectors(device)

    def terms(self, x: F32) raises -> Tuple[List[F32], List[F32], List[F32]]:
        var decay = List[F32]()
        var injection = List[F32]()
        var readout = List[F32]()
        var a = -self.log_a.exp()
        for t in range(TOKENS):
            var xt = token(x, self.selection[t])
            var dt = softplus(self.delta_out(self.delta_in(xt))).reshape([BATCH, WIDTH, 1])
            var bt = self.input_b(xt).reshape([BATCH, 1, 3])
            decay.append((dt * a).exp())
            # Mamba reference uses exp(delta*A) and delta*B*x for discretization.
            injection.append(dt * bt * xt.reshape([BATCH, WIDTH, 1]))
            readout.append(self.input_c(xt).reshape([BATCH, 1, 3]))
        return (decay^, injection^, readout^)

    def __call__(self, x: F32) raises -> F32:
        var terms = self.terms(x)
        var state = F32.full([BATCH, WIDTH, 3], 0, x.device())
        var result = F32.full([BATCH, TOKENS, WIDTH], 0, x.device())
        for t in range(TOKENS):
            state = terms[0][t] * state + terms[1][t]
            var y = (state * terms[2][t]).sum(-1) + token(x, self.selection[t]) * self.skip
            result = result + y.reshape([BATCH, 1, WIDTH]) * self.selection[t]
        return result^

    def reference(self, x: F32) raises -> F32:
        # Independent O(T^2) expansion: sum every past input times intervening decays.
        var terms = self.terms(x)
        var result = F32.full([BATCH, TOKENS, WIDTH], 0, x.device())
        for t in range(TOKENS):
            var state = F32.full([BATCH, WIDTH, 3], 0, x.device())
            for s in range(t + 1):
                var contribution = terms[1][s].copy()
                for j in range(s + 1, t + 1):
                    contribution = contribution * terms[0][j]
                state = state + contribution
            var y = (state * terms[2][t]).sum(-1) + token(x, self.selection[t]) * self.skip
            result = result + y.reshape([BATCH, 1, WIDTH]) * self.selection[t]
        return result^

    def parameters(self) -> List[F32]:
        var p: List[F32] = [self.log_a.copy(), self.skip.copy()]
        p.extend(self.delta_in.parameters())
        p.extend(self.delta_out.parameters())
        p.extend(self.input_b.parameters())
        p.extend(self.input_c.parameters())
        return p^


struct Mamba(Model):
    """Tiny Mamba-1-style residual block: causal depthwise conv, SSM, SiLU gate."""

    var input: Linear
    var gate: Linear
    var output: Linear
    var conv: List[F32]
    var bias: F32
    var scan: SelectiveSSM
    var selection: List[F32]

    def __init__(out self, device: Device, mut rng: RNG) raises:
        self.input = Linear(WIDTH, WIDTH, device, rng)
        self.gate = Linear(WIDTH, WIDTH, device, rng)
        self.output = Linear(WIDTH, WIDTH, device, rng)
        self.conv = []
        for _ in range(3):
            self.conv.append(rng.uniform([WIDTH], -0.3, 0.3, device))
        self.bias = F32.full([WIDTH], 0, device, requires_grad=True)
        self.scan = SelectiveSSM(device, rng)
        self.selection = selectors(device)

    def __call__(self, x: F32) raises -> F32:
        var u = self.input(x.reshape([-1, WIDTH])).reshape([BATCH, TOKENS, WIDTH])
        var z = self.gate(x.reshape([-1, WIDTH])).reshape([BATCH, TOKENS, WIDTH])
        var convolved = F32.full([BATCH, TOKENS, WIDTH], 0, x.device())
        for t in range(TOKENS):
            var y = self.bias.expand([BATCH, WIDTH])
            for lag in range(min(t + 1, 3)):
                y = y + token(u, self.selection[t - lag]) * self.conv[lag]
            convolved = convolved + y.reshape([BATCH, 1, WIDTH]) * self.selection[t]
        var scanned = self.scan(convolved * sigmoid(convolved))
        var gated = scanned * z * sigmoid(z)
        return x + self.output(gated.reshape([-1, WIDTH])).reshape([BATCH, TOKENS, WIDTH])

    def parameters(self) -> List[F32]:
        var p = self.input.parameters()
        p.extend(self.gate.parameters())
        p.extend(self.output.parameters())
        p.extend(self.conv.copy())
        p.append(self.bias.copy())
        p.extend(self.scan.parameters())
        return p^


def close(a: F32, b: F32, tolerance: Float64 = 2e-5) raises:
    assert_equal(a.shape(), b.shape())
    finite(a)
    finite(b)
    var error = Float64((a - b).square().max().sqrt().item())
    assert_true(error < tolerance, "GPU reference mismatch")


def check_attention(device: Device, kind: Int) raises:
    var rng = RNG(83)
    var q = rng.uniform([BATCH, TOKENS, 4], -0.5, 0.5, device)
    var k = rng.uniform([BATCH, TOKENS, 4], -0.5, 0.5, device)
    var v = rng.uniform([BATCH, TOKENS, 4], -0.5, 0.5, device)
    var seed = rng.uniform([BATCH, TOKENS, 4], -1, 1, device, requires_grad=False)
    var selection = selectors(device)
    var reference: F32
    var actual: F32
    if kind == 4:
        reference = log_softmax(q.matmul(k, transpose_b=True) * 0.5).exp() @ v
        actual = online_softmax(q, k, v, selection)
    else:
        var pq = feature_map(q)
        var pk = feature_map(k)
        var scores = pq.matmul(pk, transpose_b=True)
        if kind == 3:
            var mask = List[Float32]()
            for i in range(TOKENS):
                for j in range(TOKENS):
                    mask.append(Float32(1) if j <= i else Float32(0))
            scores = scores * F32(mask, [1, TOKENS, TOKENS], device)
            actual = causal_linear(pq, pk, v, selection)
        else:
            actual = linear_attention(pq, pk, v)
        reference = (scores @ v) / (scores.sum(-1, keepdim=True) + 1e-6)
    close(actual, reference)
    (reference * seed).sum().backward()
    var gradients: List[F32] = [q.grad(), k.grad(), v.grad()]
    q.zero_grad()
    k.zero_grad()
    v.zero_grad()
    (actual * seed).sum().backward()
    close(q.grad(), gradients[0])
    close(k.grad(), gradients[1])
    close(v.grad(), gradients[2])
    print("  GPU dense reference: forward + dQ/dK/dV PASS")


def check_scan(model: SelectiveSSM, x: F32) raises:
    var params = model.parameters()
    var rng = RNG(85)
    var seed = rng.uniform(x.shape(), -1, 1, x.device(), requires_grad=False)
    var actual = model(x)
    var reference = model.reference(x)
    close(actual, reference)
    (reference * seed).sum().backward()
    var gradients = List[F32]()
    for p in params:
        gradients.append(p.grad())
        p.zero_grad()
    (actual * seed).sum().backward()
    for i in range(len(params)):
        close(params[i].grad(), gradients[i], 5e-5)
        params[i].zero_grad()
    print("  GPU expanded recurrence reference: forward + all parameter gradients PASS")


def check_rope(device: Device) raises:
    var rng = RNG(84)
    var q = rng.uniform([BATCH, TOKENS, 4], -1, 1, device, requires_grad=False)
    var rotated = rope(q, rotations(device))
    close(q.square().sum(-1), rotated.square().sum(-1))
    var selection = selectors(device)
    close(token(q, selection[0]), token(rotated, selection[0]))
    # A common position rotation preserves q dot k.
    var k = rng.uniform(q.shape(), -1, 1, device, requires_grad=False)
    close((q * k).sum(-1), (rotated * rope(k, rotations(device))).sum(-1))
    print("  RoPE norm / position-zero identity / dot-product invariants PASS")


def check_sequence_causality[M: Model](model: M, x: F32) raises:
    var selection = selectors(x.device())
    var altered = x + selection[TOKENS - 1] * 0.7
    var original = model(x).reshape([BATCH, TOKENS, -1])
    var changed = model(altered).reshape([BATCH, TOKENS, -1])
    for t in range(TOKENS - 1):
        close(token(original, selection[t]), token(changed, selection[t]), 1e-6)
    assert_true(Float64((original - changed).square().sum().item()) > 1e-8, "input change ignored")
    print("  future-token isolation PASS")
