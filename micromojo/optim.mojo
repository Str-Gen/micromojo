"""Optimizers that update parameters in place, after tinygrad's nn/optim.py.

As upstream, SGD and Muon are configurations of LARS, and Adam and AdamW of LAMB.
"""

from std.collections import Set
from std.math import ceildiv, isfinite, sqrt
from layout import Coord
from .device import Ptr, ptr
from std.utils import StaticTuple
from std.sys import simd_width_of
from .tensor import NORM, Tensor, _row_fold

comptime F32 = Tensor[DType.float32]


@fieldwise_init
struct _EMA(TrivialRegisterPassable):
    var dst: Ptr[.float32]
    var src: Ptr[.float32]


@fieldwise_init
struct _Span[T: TrivialRegisterPassable](TrivialRegisterPassable):
    var data: Self.T
    var size: Int


def _apply[
    limit: Int, T: TrivialRegisterPassable, Make: def(Int) raises -> T,
    Op: (def[w: Int](T, Int) -> None) & RegisterPassable & ImplicitlyCopyable,
](params: List[F32], i: Int, make: Make, op: Op) raises -> Int:
    """Group adjacent elementwise updates on one stream without packing tensor storage."""
    ref dev = params[i].node[].device
    var parts = StaticTuple[_Span[T], limit](fill=_Span[T](make(i), params[i].numel()))
    var total, stop = parts[0].size, i + 1
    var width = 4 if dev.is_gpu else simd_width_of[DType.float32]()
    var aligned = True
    while stop < min(i + limit, len(params)):
        if dev != params[stop].node[].device or (not dev.is_gpu and total % width):
            break
        aligned = aligned and total % width == 0
        parts[stop - i] = _Span[T](make(stop), params[stop].numel())
        total += parts[stop - i].size
        stop += 1

    def update[w: Int, al: Int = 1](c: Coord) {var}:
        var j, segment = Int(c[0]), parts[0]
        comptime for t in range(1, limit):
            if j >= segment.size:
                j -= segment.size
                segment = parts[t]
        op[w](segment.data, j)

    # A scalar GPU lane cannot cross a boundary between ragged parameters.
    if aligned:
        dev.launch[gpu_width=4](total, update)
    else:
        dev.launch(total, update)
    return stop


def update_ema(target: List[F32], source: List[F32], decay: Float64) raises:
    """Update independent, frozen FP32 weights in place after an optimizer step.

    Each destination gets decay * target + (1 - decay) * source. Validate the
    entire list first, including aliases made with detach() and reshape().
    """
    if not 0 <= decay <= 1 or len(target) != len(source):
        raise Error("EMA needs matching parameter lists and decay in [0, 1]")
    var seen = Set[Int]()
    for p in source:
        _ = seen.insert(Int(Pointer(to=p.node[].buf[])))
    for i in range(len(target)):
        ref t = target[i]
        t._check_match(source[i])
        if t.requires_grad() or seen.insert(Int(Pointer(to=t.node[].buf[]))):
            raise Error("EMA destinations must be frozen and have independent storage")
    if decay == 1:
        return
    var prior, fresh = Float32(decay), Float32(1 - decay)

    def part(i: Int) raises {imm} -> _EMA:
        return _EMA(target[i].unsafe_ptr(), source[i].unsafe_ptr())

    def blend[w: Int](p: _EMA, j: Int) {var}:
        var dst, src = p.dst.unsafe_offset(j), p.src.unsafe_offset(j)
        var value = src.unsafe_load[width=w]()
        if prior != 0:
            value = dst.unsafe_load[width=w]() * prior + value * fresh
        dst.unsafe_store(value)

    var i = 0
    while i < len(target):
        i = _apply[8, _EMA](target, i, part, blend) if i + 1 < len(target) else _apply[1, _EMA](target, i, part, blend)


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
    var seen = Set[Int]()
    var out = List[F32]()
    for p in params:
        if p.requires_grad() and not seen.insert(Int(Pointer(to=p.node[]))):
            out.append(p.copy())
    if not out:
        raise Error("optimizer needs at least one parameter")
    return out^


def _norm(inputs: List[F32]) raises -> F32:
    var device = inputs[0].device()
    var total, start = 0, 0
    for x in inputs:
        if x.device() != device:
            raise Error("joint norm needs one device")
        total += max(1, ceildiv(x.numel(), 1024))
    var chunks = F32.unsafe_empty(device, [total])
    for x in inputs:
        ref buf = x.node[].buf[]
        var parts = max(1, ceildiv(x.numel(), 1024))
        _row_fold[NORM](device, chunks.node[].buf[], buf, buf, 1, x.numel(), parts, offset=start)
        start += parts
    return chunks._fold[NORM]([0]).reshape([]) if total > 1 else chunks.reshape([])


def _descent(
    p: F32, var g: F32, buf: F32, lr: Float64, coefficient: Float64, decay: Float64 = 0,
    momentum: Float64 = 0, classic: Bool = False, nesterov: Bool = False, pre_wd: Bool = True,
    steps: Int = 0, coefficients: List[Float64] = [],
) raises:
    """SGD, LARS and the final LAMB step share one pass. Muon splits it around orthogonalization."""
    var r = _norm([p.copy()]) if coefficient else p.copy()
    var n = _norm([g.copy()]) if coefficient else g.copy()
    var a, b, x, velocity = r.unsafe_ptr(), n.unsafe_ptr(), p.unsafe_ptr(), buf.unsafe_ptr()
    var rate, mom, c, wd = Float32(lr), Float32(momentum), Float32(coefficient), Float32(decay)
    for phase in range(2 if coefficients else 1):
        var first, last = phase == 0, phase == 1 or not coefficients
        var outp = p.copy() if last else F32.unsafe_empty(p.device(), p.shape())
        var src, dst = g.unsafe_ptr(), outp.unsafe_ptr()
        def update[w: Int, al: Int = 1](coord: Coord) {var}:
            var i = Int(coord[0])
            var t = x.unsafe_offset(i).unsafe_load[width=w]()
            var u = src.unsafe_offset(i).unsafe_load[width=w]()
            var trust = c * a[] / (b[] + wd * a[]) if c != 0 and a[] > 0 and b[] > 0 else Float32(1)
            if first and pre_wd and wd > 0:
                u += t * wd
            if first and classic:
                u *= trust * rate
            if first and mom != 0:
                var v = velocity.unsafe_offset(i).unsafe_load[width=w]() * mom + u
                velocity.unsafe_offset(i).unsafe_store(v)
                u = u + v * mom if nesterov else v
            if last and not classic:
                u *= trust * rate
            if last and not pre_wd and wd > 0:
                u += t * (wd * rate)
            dst.unsafe_offset(i).unsafe_store(t - u if last else u)

        p.node[].device.launch[gpu_width=4](p.numel(), update)
        if not last:
            g = newton_schulz(outp.reshape([p.node[].shape[0], -1]), steps, coefficients).reshape(p.shape())
    _ = (r^, n^, g^)


def clip_grad_norm(params: List[F32], max_norm: Float32) raises -> F32:
    """Clip the joint L2 norm in place and return its original value on device."""
    if not isfinite(max_norm) or max_norm <= 0:
        raise Error("max_norm must be finite and positive")
    var grads = [p.grad() for p in _params(params)]
    var norm = _norm(grads)
    var length = norm.unsafe_ptr()
    for g in grads:
        var p = g.unsafe_ptr()
        def apply[w: Int, al: Int = 1](c: Coord) {var}:
            var dst = p.unsafe_offset(Int(c[0]))
            dst.unsafe_store(dst.unsafe_load[width=w]() * (max_norm / max(max_norm, length[])))
        g.node[].device.launch[gpu_width=4](g.numel(), apply)
    return norm^


def _validate[adam: Bool = False](params: List[F32], *states: List[F32]) raises:
    for s in states:
        if len(s) != len(params):
            raise Error("optimizer needs one state tensor per parameter")
    for i in range(len(params)):
        ref p = params[i]
        if not p.node[].grad:
            raise Error("no gradient; call backward first")
        if adam and p.node[].device._state[].recording:
            raise Error("step after replay so Adam bias correction advances")
        for state in states:
            p._check_match(state[i])


def _zeros_like(params: List[F32]) raises -> List[F32]:
    return [F32.full(p.shape(), 0, p.device()) for p in params]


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
        out self, params: List[F32], lr: Float64 = 0.001, momentum: Float64 = 0.9,
        weight_decay: Float64 = 1e-4, ns_steps: Int = 0, var ns_coefficients: List[Float64] = [],
        nesterov: Bool = False, classic: Bool = True, pre_wd: Bool = True, tcoef: Float64 = 0.001,
    ) raises:
        if lr < 0 or momentum < 0:
            raise Error("learning rate and momentum must be nonnegative")
        self.params = _params(params)
        self.lr, self.momentum, self.weight_decay = lr, momentum, weight_decay
        self.ns_steps = ns_steps
        self.ns_coefficients = ns_coefficients^
        self.nesterov, self.classic = nesterov, classic
        self.pre_wd, self.tcoef = pre_wd, tcoef
        self.b = _zeros_like(self.params) if momentum != 0 else []

    def zero_grad(self):
        for p in self.params:
            p.zero_grad()

    def step(mut self) raises:
        if self.momentum:
            _validate(self.params, self.b)
        else:
            _validate(self.params)
        for i in range(len(self.params)):
            ref p = self.params[i]
            var b = self.b[i].copy() if self.momentum else p.copy()
            _descent(p, p.grad(), b, self.lr, self.tcoef, self.weight_decay, self.momentum,
                     self.classic, self.nesterov, self.pre_wd, self.ns_steps, self.ns_coefficients)


@fieldwise_init
struct _Moments(TrivialRegisterPassable):
    var weights: Ptr[.float32]
    var grads: Ptr[.float32]
    var first: Ptr[.float32]
    var second: Ptr[.float32]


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
        out self, params: List[F32], lr: Float64 = 0.001,
        b1: Float64 = 0.9, b2: Float64 = 0.999, eps: Float64 = 1e-6,
        weight_decay: Float64 = 0.0, adam: Bool = False,
    ) raises:
        if lr < 0 or weight_decay < 0:
            raise Error("learning rate and weight decay must be nonnegative")
        self.params = _params(params)
        self.lr, self.weight_decay, self.adam = lr, weight_decay, adam
        self.b1, self.b2, self.eps = b1, b2, eps
        self.b1_t, self.b2_t = 1, 1
        self.m = _zeros_like(self.params)
        self.v = _zeros_like(self.params)

    def zero_grad(self):
        for p in self.params:
            p.zero_grad()

    def _moments[limit: Int](self, i: Int, out_step: F32) raises -> Int:
        """Group adjacent Adam parameters on one stream. LAMB needs a direction per parameter."""
        def part(j: Int) raises {imm} -> _Moments:
            ref node = self.params[j].node[]
            return _Moments(
                ptr(node.buf), ptr(node.grad.value()[].buf), ptr(self.m[j].node[].buf), ptr(self.v[j].node[].buf),
            )

        var output = out_step.unsafe_ptr()
        var adam = self.adam
        var b1, b2 = Float32(self.b1), Float32(self.b2)
        var alpha, beta = Float32(1 - self.b1), Float32(1 - self.b2)
        var inv_m, inv_v = Float32(1 / (1 - self.b1_t)), Float32(1 / (1 - self.b2_t))
        var eps, wd, lr = Float32(self.eps), Float32(self.weight_decay), Float32(self.lr)

        def update[w: Int](segment: _Moments, j: Int) {var}:
            var dst = segment.weights if adam else output
            var x = segment.weights.unsafe_offset(j).unsafe_load[width=w]()
            var g = segment.grads.unsafe_offset(j).unsafe_load[width=w]()
            var m = segment.first.unsafe_offset(j).unsafe_load[width=w]() * b1 + g * alpha
            var v = segment.second.unsafe_offset(j).unsafe_load[width=w]() * b2 + (g * g) * beta
            segment.first.unsafe_offset(j).unsafe_store(m)
            segment.second.unsafe_offset(j).unsafe_store(v)
            var step = (m * inv_m) / (sqrt(v * inv_v) + eps) + x * wd
            dst.unsafe_offset(j).unsafe_store(x - step * lr if adam else step)

        return _apply[limit, _Moments](self.params, i, part, update)

    def step(mut self) raises:
        _validate[True](self.params, self.m, self.v)
        self.b1_t *= self.b1
        self.b2_t *= self.b2
        var i = 0
        while i < len(self.params):
            ref p = self.params[i]
            if self.adam:
                i = self._moments[8](i, p) if i + 1 < len(self.params) else self._moments[1](i, p)
            else:
                var up = F32.unsafe_empty(p.device(), p.shape())
                i = self._moments[1](i, up)
                _descent(p, up^, p, self.lr, 1)


def SGD(
    params: List[F32], lr: Float64 = 0.001, momentum: Float64 = 0.0,
    weight_decay: Float64 = 0.0, nesterov: Bool = False, classic: Bool = False,
) raises -> LARS:
    return LARS(params, lr, momentum, weight_decay, 0, [], nesterov, classic, True, 0.0)


def Muon(
    params: List[F32], lr: Float64 = 0.001, momentum: Float64 = 0.95,
    weight_decay: Float64 = 0.1, ns_steps: Int = 5,
    var ns_coefficients: List[Float64] = [3.4445, -4.775, 2.0315], nesterov: Bool = True,
) raises -> LARS:
    return LARS(params, lr, momentum, weight_decay, ns_steps, ns_coefficients^, nesterov, False, False, 0.0)


def Adam(
    params: List[F32], lr: Float64 = 0.001, b1: Float64 = 0.9, b2: Float64 = 0.999, eps: Float64 = 1e-8
) raises -> LAMB:
    return LAMB(params, lr, b1, b2, eps, 0.0, True)


def AdamW(
    params: List[F32], lr: Float64 = 0.001, b1: Float64 = 0.9, b2: Float64 = 0.999,
    eps: Float64 = 1e-8, weight_decay: Float64 = 0.01,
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
        out self, total_steps: Int, max_lr: Float64, *,
        div: Float64 = 10, final_div: Float64 = 100, anneal_pct: Float64 = 0.1,
        max_momentum: Float64 = 0.95, min_momentum: Float64 = 0.85,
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
        self.max_lr, self.initial_lr = max_lr, max_lr / div
        self.final_lr = self.initial_lr / final_div
        self.max_momentum, self.min_momentum = max_momentum, min_momentum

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
