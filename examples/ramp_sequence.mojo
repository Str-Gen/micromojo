"""Attention and selective state-space equations using existing tensor ops.

These are unfused references. Neither the online softmax graph nor the unrolled
selective scan claims the IO/memory properties of a specialized GPU kernel.
"""

from std.math import sin, cos
from std.testing import assert_true, assert_equal
from micromojo import Tensor, Device, Linear, RNG, log_softmax
from micromojo.nn import elu, scaled_dot_product_attention, silu, softplus
from ramp_common import BATCH, TOKENS, WIDTH, F32, I32, Model, finite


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
    return elu(x) + 1


def linear_attention(q: F32, k: F32, v: F32) raises -> F32:
    var numerator = q @ k.matmul(v, transpose_a=True)
    var denominator = (q * k.sum(1, keepdim=True)).sum(-1, keepdim=True)
    return numerator / (denominator + 1e-6)


def causal_linear(q: F32, k: F32, v: F32) raises -> F32:
    var state = F32.full([BATCH, 4, 4], 0, q.device())
    var normalizer = F32.full([BATCH, 4], 0, q.device())
    var result = List[F32]()
    for t in range(TOKENS):
        var qt = q.select(1, t)
        var kt = k.select(1, t)
        var vt = v.select(1, t)
        state = state + kt.reshape([BATCH, 4, 1]) * vt.reshape([BATCH, 1, 4])
        normalizer = normalizer + kt
        var numerator = (qt.reshape([BATCH, 1, 4]) @ state).reshape([BATCH, 4])
        var y = numerator / ((qt * normalizer).sum(-1, keepdim=True) + 1e-6)
        result.append(y^)
    return F32.stack(result, 1)


def online_softmax(q: F32, k: F32, v: F32) raises -> F32:
    """One-key tiles with online max/normalizer, exact dense attention equations.

    Autograd retains this unfused graph. This is NOT a FlashAttention kernel.
    """
    var maximum = F32.full([BATCH, TOKENS, 1], -1e9, q.device())
    var denominator = F32.full([BATCH, TOKENS, 1], 0, q.device())
    var numerator = F32.full([BATCH, TOKENS, 4], 0, q.device())
    for t in range(TOKENS):
        var kt = k.narrow(1, t, 1)
        var vt = v.narrow(1, t, 1)
        var score = q.matmul(kt, transpose_b=True) * 0.5
        # A common stability shift cancels out of the quotient.
        var next_max = maximum.maximum(score.detach())
        var correction = (maximum - next_max).exp()
        var probability = (score - next_max).exp()
        numerator = numerator * correction + probability * vt
        denominator = denominator * correction + probability
        maximum = next_max^
    return numerator / denominator


struct Attention(Model):
    """0=SDPA, 1=RoPE, 2=linear, 3=causal linear, 4=eager online, 5/6=causal/window."""

    var query: Linear
    var key: Linear
    var value: Linear
    var head: Linear
    var kind: Int
    var rotation: F32

    def __init__(out self, device: Device, mut rng: RNG, kind: Int) raises:
        self.query = Linear(WIDTH, 4, device, rng)
        self.key = Linear(WIDTH, 4, device, rng)
        self.value = Linear(WIDTH, 4, device, rng)
        self.head = Linear(4, 3, device, rng)
        self.kind = kind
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
            y = causal_linear(feature_map(q), feature_map(k), v)
        elif self.kind == 4:
            y = online_softmax(q, k, v)
        else:
            if self.kind == 1:
                q = rope(q, self.rotation)
                k = rope(k, self.rotation)
            y = scaled_dot_product_attention(q, k, v, causal=self.kind >= 5, window=3 if self.kind == 6 else 0)
        return self.head(y.reshape([-1, 4]))

    def parameters(self) -> List[F32]:
        var p = self.query.parameters()
        p.extend(self.key.parameters())
        p.extend(self.value.parameters())
        p.extend(self.head.parameters())
        return p^


def compose_affine(a: F32, b: F32, c: F32, d: F32) raises -> Tuple[F32, F32]:
    """Apply (a, b) first, then (c, d)."""
    return (c * a, c * b + d)


def unrolled_scan(a: F32, b: F32) raises -> F32:
    """Inclusive states along axis 1, starting from zero."""
    var states = List[F32]()
    var shape = b.shape()
    var length = shape.pop(1)
    var state = F32.full(shape^, 0, b.device())
    for t in range(length):
        state = a.select(1, t) * state + b.select(1, t)
        states.append(state.copy())
    return F32.stack(states, 1)


def affine_scan(a: F32, b: F32) raises -> F32:
    """Scan adjacent pairs in parallel. Autograd traverses the same tree in reverse."""
    if a.shape() != b.shape() or a.ndim() < 2 or a.numel() == 0:
        raise Error("expected matching affine coefficients with nonempty batch and time axes")
    var shape = a.shape()
    var length = shape[1]
    if length <= 16:
        return unrolled_scan(a, b)

    # A dummy final token cannot affect the real prefixes.
    var count = (length + 1) // 2
    var zero = F32.full([shape[0], 1, a.numel() // (shape[0] * length)], 0, a.device())

    def pairs(x: F32) raises {imm} -> F32:
        var flat = x.reshape([shape[0], length, -1])
        if length % 2:
            flat = F32.cat([flat^, zero.copy()], 1)
        return flat.reshape([shape[0], count, 2, -1])

    var paired_a = pairs(a)
    var paired_b = pairs(b)
    var even_a = paired_a.select(2, 0)
    var even_b = paired_b.select(2, 0)
    # Pair endpoints give odd states. Each even state needs only the preceding endpoint.
    var combined = compose_affine(even_a, even_b, paired_a.select(2, 1), paired_b.select(2, 1))
    var odd = affine_scan(combined[0], combined[1])
    var previous = F32.cat([zero^, odd.narrow(1, 0, count - 1)], 1)
    var even = even_a * previous + even_b
    var states = F32.stack([even^, odd^], 2).reshape([shape[0], count * 2, -1])
    if length % 2:
        states = states.narrow(1, 0, length)
    return states.reshape(shape^)


struct SelectiveSSM(Model):
    """Mamba-1 selective recurrence with state size 3."""

    var log_a: F32
    var skip: F32
    var delta_in: Linear
    var delta_out: Linear
    var input_b: Linear
    var input_c: Linear

    def __init__(out self, device: Device, mut rng: RNG) raises:
        self.log_a = rng.uniform([WIDTH, 3], -0.5, 0.5, device)
        self.skip = F32.full([WIDTH], 1, device, requires_grad=True)
        self.delta_in = Linear(WIDTH, 1, device, rng)
        self.delta_out = Linear(1, WIDTH, device, rng)
        self.input_b = Linear(WIDTH, 3, device, rng)
        self.input_c = Linear(WIDTH, 3, device, rng)

    def terms(self, rows: F32) raises -> Tuple[F32, F32, F32]:
        var dt = softplus(self.delta_out(self.delta_in(rows))).reshape([-1, WIDTH, 1])
        var bt = self.input_b(rows).reshape([-1, 1, 3])
        var decay = (dt * -self.log_a.exp()).exp()
        var injection = dt * bt * rows.reshape([-1, WIDTH, 1])
        return (decay^, injection^, self.input_c(rows).reshape([-1, 1, 3]))

    def __call__(self, x: F32) raises -> F32:
        var shape = x.shape()
        var terms = self.terms(x.reshape([-1, WIDTH]))
        var states = affine_scan(
            terms[0].reshape([shape[0], shape[1], WIDTH, 3]),
            terms[1].reshape([shape[0], shape[1], WIDTH, 3]),
        )
        return (states * terms[2].reshape([shape[0], shape[1], 1, 3])).sum(-1) + x * self.skip

    def reference(self, x: F32) raises -> F32:
        # Independent O(T^2) expansion: sum every past input times intervening decays.
        var selection = selectors(x.device())
        var terms = [self.terms(token(x, mask)) for mask in selection]
        var result = F32.full([BATCH, TOKENS, WIDTH], 0, x.device())
        for t in range(TOKENS):
            var state = F32.full([BATCH, WIDTH, 3], 0, x.device())
            for s in range(t + 1):
                var contribution = terms[s][1].copy()
                for j in range(s + 1, t + 1):
                    contribution = contribution * terms[j][0]
                state = state + contribution
            var y = (state * terms[t][2]).sum(-1) + token(x, selection[t]) * self.skip
            result = result + y.reshape([BATCH, 1, WIDTH]) * selection[t]
        return result^

    def parameters(self) -> List[F32]:
        var p: List[F32] = [self.log_a.copy(), self.skip.copy()]
        p.extend(self.delta_in.parameters())
        p.extend(self.delta_out.parameters())
        p.extend(self.input_b.parameters())
        p.extend(self.input_c.parameters())
        return p^


def causal_depthwise3(x: F32, weights: List[F32], bias: F32) raises -> F32:
    """Left-pad [batch, time, channels] once. Tap zero uses the current token."""
    var shape = x.shape()
    var padding = F32.full([shape[0], 2, shape[2]], 0, x.device())
    var padded = F32.cat([padding^, x.copy()], 1)
    var y = bias + x * weights[0]
    for lag in range(1, 3):
        y = y + padded.narrow(1, 2 - lag, shape[1]) * weights[lag]
    return y^


struct Mamba(Model):
    """Tiny Mamba-1-style residual block: causal depthwise conv, SSM, SiLU gate."""

    var input: Linear
    var gate: Linear
    var output: Linear
    var conv: List[F32]
    var bias: F32
    var scan: SelectiveSSM

    def __init__(out self, device: Device, mut rng: RNG) raises:
        self.input = Linear(WIDTH, WIDTH, device, rng)
        self.gate = Linear(WIDTH, WIDTH, device, rng)
        self.output = Linear(WIDTH, WIDTH, device, rng)
        self.conv = []
        for _ in range(3):
            self.conv.append(rng.uniform([WIDTH], -0.3, 0.3, device))
        self.bias = F32.full([WIDTH], 0, device, requires_grad=True)
        self.scan = SelectiveSSM(device, rng)

    def __call__(self, x: F32) raises -> F32:
        var rows = x.reshape([-1, WIDTH])
        var u = self.input(rows).reshape(x.shape())
        var z = self.gate(rows).reshape(x.shape())
        var convolved = causal_depthwise3(u, self.conv, self.bias)
        var scanned = self.scan(silu(convolved))
        var gated = scanned * silu(z)
        return x + self.output(gated.reshape([-1, WIDTH])).reshape(x.shape())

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
    assert_true(error < tolerance, "reference mismatch")


def check_vjp(actual: F32, reference: F32, seed: F32, inputs: List[F32], tolerance: Float64 = 2e-5) raises:
    """Compare two equivalent programs with shared inputs and a nonuniform seed."""
    close(actual, reference)
    reference.backward(seed)
    var expected = [p.grad() for p in inputs]
    for p in inputs:
        p.zero_grad()
    actual.backward(seed)
    for i in range(len(inputs)):
        close(inputs[i].grad(), expected[i], tolerance)
        inputs[i].zero_grad()


def check_attention(device: Device, kind: Int) raises:
    var rng = RNG(83)
    var q = rng.uniform([BATCH, TOKENS, 4], -0.5, 0.5, device)
    var k = rng.uniform([BATCH, TOKENS, 4], -0.5, 0.5, device)
    var v = rng.uniform([BATCH, TOKENS, 4], -0.5, 0.5, device)
    var seed = rng.uniform([BATCH, TOKENS, 4], -1, 1, device, requires_grad=False)
    var reference: F32
    var actual: F32
    if kind >= 4:
        var scores = q.matmul(k, transpose_b=True) * 0.5
        if kind == 4:
            actual = online_softmax(q, k, v)
        else:
            var window = 3 if kind == 6 else 0
            var mask = List[Float32]()
            for i in range(TOKENS):
                for j in range(TOKENS):
                    var keep = j <= i and (not window or j > i - window)
                    mask.append(Float32(0) if keep else Float32(-1e9))
            scores = scores + F32(mask, [1, TOKENS, TOKENS], device)
            actual = scaled_dot_product_attention(q, k, v, causal=True, window=window)
        reference = log_softmax(scores).exp() @ v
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
            actual = causal_linear(pq, pk, v)
        else:
            actual = linear_attention(pq, pk, v)
        reference = (scores @ v) / (scores.sum(-1, keepdim=True) + 1e-6)
    check_vjp(actual, reference, seed, [q.copy(), k.copy(), v.copy()])
    print("  dense reference: forward + dQ/dK/dV PASS")


def check_scan(model: SelectiveSSM, device: Device) raises:
    var params = model.parameters()
    var rng = RNG(85)
    var x = rng.uniform([BATCH, TOKENS, WIDTH], -0.5, 0.5, device)
    params.append(x.copy())
    var seed = rng.uniform(x.shape(), -1, 1, x.device(), requires_grad=False)
    var actual = model(x)
    var reference = model.reference(x)
    check_vjp(actual, reference, seed, params, 5e-5)
    print("  expanded recurrence reference: forward + input and all parameter gradients PASS")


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


def check_sequence_causality[M: Model](model: M, x: Tensor[M.dtype]) raises:
    var selection = selectors(x.device())
    var altered = x + (selection[TOKENS - 1] * 0.7).cast[M.dtype]()
    var original = model(x).reshape([BATCH, TOKENS, -1])
    var changed = model(altered).reshape([BATCH, TOKENS, -1])
    for t in range(TOKENS - 1):
        close(token(original, selection[t]), token(changed, selection[t]), 1e-6)
    assert_true(Float64((original - changed).square().sum().item()) > 1e-8, "input change ignored")
    print("  future-token isolation PASS")
