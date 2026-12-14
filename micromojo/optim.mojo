"""Optimizers that update parameters in place, after tinygrad's nn/optim.py.

As upstream, SGD and Muon are configurations of LARS, and Adam and AdamW of LAMB.
"""

from std.math import isfinite
from .tensor import Tensor

comptime F32 = Tensor[DType.float32]


def _both_positive(a: Float32, b: Float32) -> Float32:
    return 1 if a > 0 and b > 0 else 0


def _pick(ok: Float32, value: Float32) -> Float32:
    return value if ok > 0 else 1


def _trust(r1: F32, numerator: F32, denominator: F32, r2: F32) raises -> F32:
    """`numerator / denominator` where both norms are positive, else 1."""
    return r1.map[_both_positive](r2).map[_pick](numerator / denominator)


def newton_schulz(g: F32, steps: Int, coefficients: List[Float64], eps: Float64 = 1e-7) raises -> F32:
    """Odd-polynomial orthogonalization of a matrix."""
    var s = g.shape()
    if s[0] > s[1]:
        return newton_schulz(g.transpose(), steps, coefficients, eps).transpose()
    var x = g / (g.square().sum().sqrt() + eps)
    for _ in range(steps):
        var a = x.matmul(x, transpose_b=True)
        var power = x.copy()
        var next = x * coefficients[0]
        for c in coefficients[1:]:
            power = a @ power
            next = next + power * c
        x = next^
    return x^


def _params(params: List[F32]) raises -> List[F32]:
    var out = List[F32]()
    for p in params:
        if not p.requires_grad():
            continue
        var seen = False
        for q in out:
            seen = seen or q.is_same(p)
        if not seen:
            out.append(p.copy())
    if not out:
        raise Error("optimizer needs at least one parameter")
    return out^


def clip_grad_norm(params: List[F32], max_norm: Float32) raises -> F32:
    """Clip the joint L2 norm in place and return its original value on device."""
    if not isfinite(max_norm) or max_norm <= 0:
        raise Error("max_norm must be finite and positive")
    var unique = _params(params)
    var device = unique[0].device()
    var peak = F32.full([], 0, device)
    for p in unique:
        var g = p.grad()
        if g.numel():
            peak = peak.maximum(g.maximum(-g).max())

    # Scale before squaring so large finite gradients do not overflow the sum.
    var divisor = peak.map[_pick](peak)
    var total = F32.full([], 0, device)
    for p in unique:
        if p.numel():
            total = total + (p.grad() / divisor).square().sum()
    var norm = divisor * total.sqrt()
    var limit = F32.full([], Float64(max_norm), device)
    var factor = limit / norm.maximum(limit)
    # Distinct parameters can share a gradient buffer after an addition.
    var clipped = [p.grad() * factor for p in unique]
    for i in range(len(unique)):
        unique[i].grad().assign(clipped[i])
    return norm^


def _zeros_like(params: List[F32]) raises -> List[F32]:
    var out = List[F32]()
    for p in params:
        out.append(F32.full(p.shape(), 0, p.device()))
    return out^


trait Optimizer:
    def step(mut self) raises:
        ...

    def zero_grad(self):
        ...


struct LARS(Movable, Optimizer):
    var params: List[F32]
    var lr: Float64
    var momentum: Float64
    var weight_decay: Float64
    var ns_steps: Int
    var ns_coefficients: List[Float64]
    var nesterov: Bool
    var classic: Bool
    var pre_wd: Bool
    var tcoef: Float64
    var b: List[F32]

    def __init__(
        out self,
        params: List[F32],
        lr: Float64 = 0.001,
        momentum: Float64 = 0.9,
        weight_decay: Float64 = 1e-4,
        ns_steps: Int = 0,
        var ns_coefficients: List[Float64] = [],
        nesterov: Bool = False,
        classic: Bool = True,
        pre_wd: Bool = True,
        tcoef: Float64 = 0.001,
    ) raises:
        if lr < 0 or momentum < 0:
            raise Error("learning rate and momentum must be nonnegative")
        self.params = _params(params)
        self.lr = lr
        self.momentum = momentum
        self.weight_decay = weight_decay
        self.ns_steps = ns_steps
        self.ns_coefficients = ns_coefficients^
        self.nesterov = nesterov
        self.classic = classic
        self.pre_wd = pre_wd
        self.tcoef = tcoef
        self.b = _zeros_like(self.params) if momentum != 0 else []

    def zero_grad(self):
        for p in self.params:
            p.zero_grad()

    def step(mut self) raises:
        var updates = List[F32]()
        var wd = self.weight_decay
        for i in range(len(self.params)):
            var t = self.params[i].detach()
            var g = self.params[i].grad()
            var r = F32.full([], 1, t.device())
            if self.tcoef != 0:
                var r1 = t.square().sum().sqrt()
                var r2 = g.square().sum().sqrt()
                r = _trust(r1, r1 * self.tcoef, r2 + r1 * wd, r2)
            if self.pre_wd and wd > 0:
                g = g + t * wd
            if self.classic:
                g = g * r * self.lr
            if self.momentum != 0:
                self.b[i].assign(self.b[i] * self.momentum + g)
                g = (g + self.b[i] * self.momentum) if self.nesterov else self.b[i].copy()
            if self.ns_coefficients:
                var shape = g.shape()
                g = newton_schulz(g.reshape([shape[0], -1]), self.ns_steps, self.ns_coefficients).reshape(shape^)
            if not self.classic:
                g = g * r * self.lr
            if not self.pre_wd and wd > 0:
                g = g + t * (wd * self.lr)
            updates.append(g^)
        for i in range(len(self.params)):
            self.params[i].assign(self.params[i].detach() - updates[i])


struct LAMB(Movable, Optimizer):
    var params: List[F32]
    var lr: Float64
    var b1: Float64
    var b2: Float64
    var eps: Float64
    var weight_decay: Float64
    var adam: Bool
    var b1_t: Float64
    var b2_t: Float64
    var m: List[F32]
    var v: List[F32]

    def __init__(
        out self,
        params: List[F32],
        lr: Float64 = 0.001,
        b1: Float64 = 0.9,
        b2: Float64 = 0.999,
        eps: Float64 = 1e-6,
        weight_decay: Float64 = 0.0,
        adam: Bool = False,
    ) raises:
        if lr < 0 or weight_decay < 0:
            raise Error("learning rate and weight decay must be nonnegative")
        self.params = _params(params)
        self.lr = lr
        self.b1 = b1
        self.b2 = b2
        self.eps = eps
        self.weight_decay = weight_decay
        self.adam = adam
        self.b1_t = 1
        self.b2_t = 1
        self.m = _zeros_like(self.params)
        self.v = _zeros_like(self.params)

    def zero_grad(self):
        for p in self.params:
            p.zero_grad()

    def step(mut self) raises:
        self.b1_t *= self.b1
        self.b2_t *= self.b2
        var updates = List[F32]()
        for i in range(len(self.params)):
            var t = self.params[i].detach()
            var g = self.params[i].grad()
            self.m[i].assign(self.m[i] * self.b1 + g * (1 - self.b1))
            self.v[i].assign(self.v[i] * self.b2 + (g * g) * (1 - self.b2))
            var m_hat = self.m[i] / (1 - self.b1_t)
            var v_hat = self.v[i] / (1 - self.b2_t)
            var up = m_hat / (v_hat.sqrt() + self.eps) + t * self.weight_decay
            if not self.adam:
                var r1 = t.square().sum().sqrt()
                var r2 = up.square().sum().sqrt()
                up = up * _trust(r1, r1, r2, r2)
            updates.append(up * self.lr)
        for i in range(len(self.params)):
            self.params[i].assign(self.params[i].detach() - updates[i])


def SGD(
    params: List[F32],
    lr: Float64 = 0.001,
    momentum: Float64 = 0.0,
    weight_decay: Float64 = 0.0,
    nesterov: Bool = False,
    classic: Bool = False,
) raises -> LARS:
    return LARS(params, lr, momentum, weight_decay, 0, [], nesterov, classic, True, 0.0)


def Muon(
    params: List[F32],
    lr: Float64 = 0.001,
    momentum: Float64 = 0.95,
    weight_decay: Float64 = 0.1,
    ns_steps: Int = 5,
    var ns_coefficients: List[Float64] = [3.4445, -4.775, 2.0315],
    nesterov: Bool = True,
) raises -> LARS:
    return LARS(params, lr, momentum, weight_decay, ns_steps, ns_coefficients^, nesterov, False, False, 0.0)


def Adam(
    params: List[F32], lr: Float64 = 0.001, b1: Float64 = 0.9, b2: Float64 = 0.999, eps: Float64 = 1e-8
) raises -> LAMB:
    return LAMB(params, lr, b1, b2, eps, 0.0, True)


def AdamW(
    params: List[F32],
    lr: Float64 = 0.001,
    b1: Float64 = 0.9,
    b2: Float64 = 0.999,
    eps: Float64 = 1e-8,
    weight_decay: Float64 = 0.01,
) raises -> LAMB:
    return LAMB(params, lr, b1, b2, eps, weight_decay, True)


struct OneCycle(Copyable):
    """Three-phase linear 1-cycle policy, evaluated before each optimizer update.

    LR: max_lr/div -> max_lr -> max_lr/div -> max_lr/div/final_div.
    Momentum: high -> low -> high, then held high during the final anneal.
    Steps are zero-based in [0, total_steps); no hidden cursor or optimizer reset.
    """

    var total_steps: Int
    var peak_step: Int
    var anneal_step: Int
    var max_lr: Float64
    var initial_lr: Float64
    var final_lr: Float64
    var max_momentum: Float64
    var min_momentum: Float64

    def __init__(
        out self,
        total_steps: Int,
        max_lr: Float64,
        *,
        div: Float64 = 10,
        final_div: Float64 = 100,
        anneal_pct: Float64 = 0.1,
        max_momentum: Float64 = 0.95,
        min_momentum: Float64 = 0.85,
    ) raises:
        if total_steps < 4 or not isfinite(max_lr) or not max_lr > 0:
            raise Error("OneCycle needs at least four updates and a finite positive max_lr")
        if not isfinite(div) or not isfinite(final_div) or not (div >= 1 and final_div >= 1):
            raise Error("OneCycle divisors must be finite and at least one")
        if not (anneal_pct > 0 and anneal_pct < 1):
            raise Error("OneCycle anneal_pct must be between zero and one")
        if not (min_momentum >= 0 and min_momentum <= max_momentum and max_momentum < 1):
            raise Error("OneCycle needs 0 <= min_momentum <= max_momentum < 1")
        self.total_steps = total_steps
        self.anneal_step = total_steps - 1 - max(1, Int(Float64(total_steps - 1) * anneal_pct))
        self.peak_step = self.anneal_step // 2
        if self.peak_step < 1:
            raise Error("OneCycle leaves too few updates before the final anneal")
        self.max_lr = max_lr
        self.initial_lr = max_lr / div
        self.final_lr = self.initial_lr / final_div
        self.max_momentum = max_momentum
        self.min_momentum = min_momentum

    def __call__(self, step: Int) raises -> Tuple[Float64, Float64]:
        """Return (learning rate, momentum); steps outside the cycle are errors."""
        if step < 0 or step >= self.total_steps:
            raise Error("OneCycle step is outside [0, total_steps)")
        if step > self.anneal_step:
            var t = Float64(step - self.anneal_step) / Float64(self.total_steps - 1 - self.anneal_step)
            return (self.initial_lr * (1 - t) + self.final_lr * t, self.max_momentum)
        var t = Float64(step) / Float64(self.peak_step) if step <= self.peak_step else (
            Float64(self.anneal_step - step) / Float64(self.anneal_step - self.peak_step)
        )
        return (self.initial_lr * (1 - t) + self.max_lr * t, self.max_momentum * (1 - t) + self.min_momentum * t)

    def apply(self, mut optimizer: LARS, step: Int, *, cycle_momentum: Bool = True) raises:
        var lr, momentum = self(step)
        if cycle_momentum:
            # SGD defaults to no momentum buffers; enabling momentum must create them.
            if momentum != 0 and not optimizer.b:
                optimizer.b = _zeros_like(optimizer.params)
            optimizer.momentum = momentum
        optimizer.lr = lr

    def apply(self, mut optimizer: LAMB, step: Int, *, cycle_momentum: Bool = True) raises:
        var lr, momentum = self(step)
        optimizer.lr = lr
        if cycle_momentum:
            optimizer.b1 = momentum
