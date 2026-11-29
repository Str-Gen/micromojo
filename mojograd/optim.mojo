"""Eager FP32 optimizers that update registered tensor handles in place."""

from std.math import isfinite
from std.memory import ArcPointer
from .storage import (
    _Array,
    _adam_update,
    SUB,
    MUL,
    AXPBY,
    DIV_SQRT,
    INV_NORM,
    LARS_RATIO,
    LAMB_RATIO,
    MAT,
    MAT_AT,
    MAT_BT,
)
from .layout import _size
from .pointwise import RECIPROCAL
from .state import StateDict, Stateful, _state_key
from .tensor import Tensor, _LEAF


@fieldwise_init
struct _Momentum:
    var coefficient: Float32
    var nesterov: Bool
    var classic: Bool
    var pre_decay: Bool
    var trust_coefficient: Float32
    var ns_steps: Int
    var ns_coefficients: List[Float32]


@fieldwise_init
struct _Adaptive:
    var b1: Float32
    var b2: Float32
    var eps: Float32
    var trust_ratio: Bool


def _squared_norm(data: _Array) raises -> _Array:
    return data.binary[MUL](data).total()


def _orthogonalize(
    var x: _Array, rows: Int, cols: Int, steps: Int, coefficients: List[Float32]
) raises -> _Array:
    var norm = _squared_norm(x)
    x = x.binary[MUL](norm.binary[INV_NORM](norm, 1e-7))
    for _ in range(steps):
        var term = x.copy()
        var result = term.scale(coefficients[0])
        if len(coefficients) > 1:
            # Apply successive powers of the smaller Gram matrix.
            if rows <= cols:
                var gram = x.matmul[MAT_BT](x, rows, cols, rows)
                for i in range(1, len(coefficients)):
                    term = gram.matmul[MAT](term, rows, rows, cols)
                    result = result.binary[AXPBY](term, 1, coefficients[i])
            else:
                var gram = x.matmul[MAT_AT](x, cols, rows, cols)
                for i in range(1, len(coefficients)):
                    term = term.matmul[MAT](gram, rows, cols, cols)
                    result = result.binary[AXPBY](term, 1, coefficients[i])
        x = result^
    return x^


@fieldwise_init
struct _OptimizerState:
    var params: List[Tensor]
    var buffers: List[Tensor]
    var first: List[Tensor]
    var second: List[Tensor]
    var powers: List[Tensor]
    var packed_sizes: List[Int]
    var momentum: Optional[_Momentum]
    var adaptive: Optional[_Adaptive]
    var weight_decay: Float32
    var lr: ArcPointer[Float32]


struct Optimizer(Copyable, Stateful):
    """An eager optimizer over ordered FP32 leaves on one device.

    Copies share the optimizer state and parameter handles.
    """

    var _state: ArcPointer[_OptimizerState]

    def __init__(
        out self,
        params: List[Tensor],
        lr: Float32,
        weight_decay: Float32,
        var momentum: Optional[_Momentum],
        var adaptive: Optional[_Adaptive],
        fused: Bool,
    ) raises:
        if not isfinite(weight_decay) or weight_decay < 0:
            raise Error("weight decay must be finite and nonnegative")
        self._state = ArcPointer(
            _OptimizerState(
                [],
                [],
                [],
                [],
                [],
                [],
                momentum^,
                adaptive^,
                weight_decay,
                ArcPointer(Float32(0)),
            )
        )
        self.set_learning_rate(lr)
        ref state = self._state[]
        for p in params:
            ref node = p._node[]
            if not node.tracked:
                if not _contains(state.buffers, p):
                    state.buffers.append(p.copy())
                continue
            if node.op != _LEAF:
                raise Error("optimizer requires a tracked leaf parameter")
            if _contains(state.params, p):
                continue
            if len(state.params) > 0:
                state.params[0]._node[].data.check_device(node.data)
            state.params.append(p.copy())
        if len(state.params) == 0:
            raise Error(
                "optimizer requires at least one tracked leaf parameter"
            )
        var shapes = List[List[Int]]()
        if fused:
            var packed_size = 0
            for p in state.params:
                var size = p._node[].layout.size
                if size > Int.MAX - packed_size:
                    raise Error("packed optimizer size exceeds Int")
                packed_size += size
                state.packed_sizes.append(size)
            shapes.append([packed_size])
        else:
            for p in state.params:
                shapes.append(p.shape())
        ref anchor = state.params[0]._node[].data
        if case .Some(options) = state.momentum:
            for shape in shapes:
                if len(options.ns_coefficients) > 0 and (
                    len(shape) == 0 or shape[0] == 0
                ):
                    raise Error(
                        "Muon orthogonalization requires a nonempty first axis"
                    )
                if options.coefficient != 0:
                    state.first.append(_filled(anchor, shape, 0))
        if state.adaptive:
            for shape in shapes:
                state.first.append(_filled(anchor, shape, 0))
                state.second.append(_filled(anchor, shape, 0))
            state.powers = [_filled(anchor, [1], 1), _filled(anchor, [1], 1)]

    def parameter(self, index: Int = 0) -> Tensor:
        return self._state[].params[index].copy()

    def parameters(self) -> List[Tensor]:
        return self._state[].params.copy()

    def buffers(self) -> List[Tensor]:
        """Return registered untracked buffers in registration order."""
        return self._state[].buffers.copy()

    def momentum_buffers(self) -> List[Tensor]:
        if self._state[].momentum:
            return self._state[].first.copy()
        return []

    def first_moments(self) -> List[Tensor]:
        if self._state[].adaptive:
            return self._state[].first.copy()
        return []

    def second_moments(self) -> List[Tensor]:
        return self._state[].second.copy()

    def beta_powers(self) -> List[Tensor]:
        return self._state[].powers.copy()

    def learning_rate(self) -> Float32:
        return self._state[].lr[]

    def set_learning_rate(self, lr: Float32) raises:
        if not isfinite(lr) or lr < 0:
            raise Error("learning rate must be finite and nonnegative")
        self._state[].lr[] = lr

    def add_state(self, mut state: StateDict, prefix: String) raises:
        """Register mutable optimizer state. Model tensors are registered separately.
        """
        state._add_lr(_state_key(prefix, "lr"), self._state[].lr)
        _register_buffers(state, prefix, "momentum", self.momentum_buffers())
        _register_buffers(state, prefix, "first", self.first_moments())
        _register_buffers(state, prefix, "second", self.second_moments())
        _register_buffers(state, prefix, "beta_power", self.beta_powers())

    def zero_grad(self):
        for p in self._state[].params:
            p.zero_grad()

    def _check_gradients(self) raises:
        for p in self._state[].params:
            _ = p.grad_tensor()

    def step(self, *, training: Bool = True) raises:
        _check_training(training)
        self._check_gradients()
        self._step()

    def _step(self) raises:
        ref state = self._state[]
        var weights = state.params.copy()
        var gradients = List[Tensor](capacity=len(weights))
        for p in weights:
            gradients.append(p.grad_tensor())
        if len(state.packed_sizes) > 0:
            weights = [_pack(weights)]
            gradients = [_pack(gradients)]

        var next_params = List[Tensor](capacity=len(weights))
        var next_first = List[Tensor](capacity=len(state.first))
        var next_second = List[Tensor](capacity=len(state.second))
        var next_powers = List[Tensor](capacity=len(state.powers))
        if case .Some(options) = state.adaptive:
            var bp1 = state.powers[0]._scaled(options.b1)
            var bp2 = state.powers[1]._scaled(options.b2)
            var one = _filled(bp1._node[].data, [1], 1)
            var correction1 = (one - bp1)._node[].data.unary[RECIPROCAL]()
            var correction2 = (one - bp2)._node[].data.unary[RECIPROCAL]()
            for i in range(len(weights)):
                if not options.trust_ratio and _fusable(
                    weights[i], state.first[i], state.second[i]
                ):
                    # One in-place pass per leaf; equivalent to assigning the
                    # unfused results because every buffer here is a dense leaf.
                    _adam_update(
                        weights[i]._node[].data,
                        state.first[i]._node[].data,
                        state.second[i]._node[].data,
                        gradients[i]._node[].dense(),
                        correction1,
                        correction2,
                        options.b1,
                        options.b2,
                        options.eps,
                        state.weight_decay,
                        state.lr[],
                    )
                    next_params.append(weights[i].copy())
                    next_first.append(state.first[i].copy())
                    next_second.append(state.second[i].copy())
                    continue
                var weight = weights[i]._node[].dense()
                var grad = gradients[i]._node[].dense()
                var shape = weights[i].shape()
                var m = (
                    state.first[i]
                    ._node[]
                    .data.binary[AXPBY](grad, options.b1, 1 - options.b1)
                )
                var v = (
                    state.second[i]
                    ._node[]
                    .data.binary[AXPBY](
                        grad.binary[MUL](grad), options.b2, 1 - options.b2
                    )
                )
                var direction = m.binary[MUL](correction1).binary[DIV_SQRT](
                    v.binary[MUL](correction2), options.eps
                )
                direction = direction.binary[AXPBY](
                    weight, 1, state.weight_decay
                )
                if options.trust_ratio:
                    var ratio = _squared_norm(weight).binary[LAMB_RATIO](
                        _squared_norm(direction)
                    )
                    direction = direction.binary[MUL](ratio)
                var updated = weight.binary[AXPBY](direction, 1, -state.lr[])
                next_params.append(Tensor(updated^, shape.copy(), False))
                next_first.append(Tensor(m^, shape.copy(), False))
                next_second.append(Tensor(v^, shape^, False))
            next_powers = [bp1^, bp2^]
        elif case .Some(options) = state.momentum:
            for i in range(len(weights)):
                var weight = weights[i]._node[].dense()
                var grad = gradients[i]._node[].dense()
                var shape = weights[i].shape()
                var ratio: Optional[_Array] = None
                if options.trust_coefficient != 0:
                    ratio = _squared_norm(weight).binary[LARS_RATIO](
                        _squared_norm(grad),
                        options.trust_coefficient,
                        state.weight_decay,
                    )
                if options.pre_decay and state.weight_decay > 0:
                    grad = grad.binary[AXPBY](weight, 1, state.weight_decay)
                if options.classic:
                    grad = _scale_update(grad^, ratio, state.lr[])
                if options.coefficient != 0:
                    var velocity = (
                        state.first[i]
                        ._node[]
                        .data.binary[AXPBY](grad, options.coefficient, 1)
                    )
                    if options.nesterov:
                        grad = grad.binary[AXPBY](
                            velocity, 1, options.coefficient
                        )
                    else:
                        grad = velocity.copy()
                    next_first.append(Tensor(velocity^, shape.copy(), False))
                if len(options.ns_coefficients) > 0:
                    var rows = shape[0]
                    var cols = grad.size() // rows
                    grad = _orthogonalize(
                        grad^,
                        rows,
                        cols,
                        options.ns_steps,
                        options.ns_coefficients,
                    )
                if not options.classic:
                    grad = _scale_update(grad^, ratio, state.lr[])
                if not options.pre_decay and state.weight_decay > 0:
                    grad = grad.binary[AXPBY](
                        weight, 1, state.weight_decay * state.lr[]
                    )
                next_params.append(
                    Tensor(weight.binary[SUB](grad), shape^, False)
                )

        if len(state.packed_sizes) > 0:
            var parts = next_params[0].split(state.packed_sizes)
            for i in range(len(parts)):
                parts[i] = parts[i].reshape(state.params[i].shape())
            next_params = parts^
        # Compute all updates from the old values before writing any aliases.
        _assign_all(state.params, next_params)
        _assign_all(state.first, next_first)
        _assign_all(state.second, next_second)
        _assign_all(state.powers, next_powers)


def _dense_leaf(tensor: Tensor) -> Bool:
    ref node = tensor._node[]
    return (
        node.layout.contiguous()
        and node.layout.offset == 0
        and node.layout.size == node.data.size()
    )


def _fusable(weight: Tensor, first: Tensor, second: Tensor) -> Bool:
    """Whether a fused in-place update matches the assign-based semantics."""
    return (
        _dense_leaf(weight)
        and _dense_leaf(first)
        and _dense_leaf(second)
        and not weight._node[].data.buffer.shares_storage(
            first._node[].data.buffer
        )
        and not weight._node[].data.buffer.shares_storage(
            second._node[].data.buffer
        )
    )


def _register_buffers(
    mut state: StateDict, prefix: String, name: String, buffers: List[Tensor]
) raises:
    for i in range(len(buffers)):
        state.add(_state_key(prefix, String(t"{name}.{i}")), buffers[i])


def _check_training(training: Bool) raises:
    if not training:
        raise Error("training must be enabled to step an optimizer")


def _assign_all(destinations: List[Tensor], sources: List[Tensor]) raises:
    for i in range(len(destinations)):
        destinations[i].assign(sources[i])


def _pack(tensors: List[Tensor]) raises -> Tensor:
    if len(tensors) == 1:
        return tensors[0].detach().reshape([-1])
    var values = List[Float32]()
    for tensor in tensors:
        values.extend(tensor.values())
    var shape: List[Int] = [len(values)]
    var data = _Array(tensors[0]._node[].data.buffer.from_host(values^))
    return Tensor(data^, shape^, False)


def _scale_update(
    var update: _Array, ratio: Optional[_Array], lr: Float32
) raises -> _Array:
    if case .Some(scale) = ratio:
        update = update.binary[MUL](scale)
    return update.scale(lr)


def _contains(params: List[Tensor], candidate: Tensor) -> Bool:
    for p in params:
        if p.is_same(candidate):
            return True
    return False


def _filled(anchor: _Array, shape: List[Int], value: Float32) raises -> Tensor:
    return Tensor(anchor.filled(_size(shape), value), shape.copy(), False)


struct OptimizerGroup(Movable, Sized, Stateful):
    """Run optimizers in order with independently configured hyperparameters."""

    var _optimizers: List[Optimizer]

    def __init__(out self, var optimizers: List[Optimizer]):
        self._optimizers = optimizers^

    def __getitem__(self, index: Int) -> Optimizer:
        return self._optimizers[index].copy()

    def __len__(self) -> Int:
        return len(self._optimizers)

    def parameters(self) -> List[Tensor]:
        var params = List[Tensor]()
        for optimizer in self._optimizers:
            for p in optimizer._state[].params:
                params.append(p.copy())
        return params^

    def buffers(self) -> List[Tensor]:
        var buffers = List[Tensor]()
        for optimizer in self._optimizers:
            for p in optimizer._state[].buffers:
                buffers.append(p.copy())
        return buffers^

    def add_state(self, mut state: StateDict, prefix: String) raises:
        for i in range(len(self._optimizers)):
            self._optimizers[i].add_state(state, _state_key(prefix, String(i)))

    def zero_grad(self):
        for optimizer in self._optimizers:
            optimizer.zero_grad()

    def step(self, *, training: Bool = True) raises:
        _check_training(training)
        for optimizer in self._optimizers:
            optimizer._check_gradients()
        for optimizer in self._optimizers:
            optimizer._step()


def LARS(
    params: List[Tensor],
    *,
    lr: Float32 = 0.001,
    momentum: Float32 = 0.9,
    weight_decay: Float32 = 1e-4,
    ns_steps: Int = 0,
    var ns_coefficients: List[Float32] = [],
    nesterov: Bool = False,
    classic: Bool = True,
    pre_wd: Bool = True,
    tcoef: Float32 = 0.001,
    fused: Bool = False,
) raises -> Optimizer:
    if not isfinite(momentum) or momentum < 0:
        raise Error("momentum must be finite and nonnegative")
    if ns_steps < 0:
        raise Error("Newton–Schulz steps must be nonnegative")
    return Optimizer(
        params,
        lr,
        weight_decay,
        _Momentum(
            momentum,
            nesterov,
            classic,
            pre_wd,
            tcoef,
            ns_steps,
            ns_coefficients^,
        ),
        None,
        fused,
    )


def SGD(
    params: List[Tensor],
    *,
    lr: Float32 = 0.001,
    momentum: Float32 = 0,
    weight_decay: Float32 = 0,
    nesterov: Bool = False,
    classic: Bool = False,
    fused: Bool = False,
) raises -> Optimizer:
    return LARS(
        params,
        lr=lr,
        momentum=momentum,
        weight_decay=weight_decay,
        nesterov=nesterov,
        classic=classic,
        tcoef=0,
        fused=fused,
    )


def LAMB(
    params: List[Tensor],
    *,
    lr: Float32 = 0.001,
    b1: Float32 = 0.9,
    b2: Float32 = 0.999,
    eps: Float32 = 1e-6,
    weight_decay: Float32 = 0,
    adam: Bool = False,
    fused: Bool = False,
) raises -> Optimizer:
    if not (
        b1 >= 0 and b1 < 1 and b2 >= 0 and b2 < 1 and eps > 0 and isfinite(eps)
    ):
        raise Error(
            "adaptive optimizer requires betas in [0, 1) and finite positive"
            " epsilon"
        )
    return Optimizer(
        params, lr, weight_decay, None, _Adaptive(b1, b2, eps, not adam), fused
    )


def Adam(
    params: List[Tensor],
    *,
    lr: Float32 = 0.001,
    b1: Float32 = 0.9,
    b2: Float32 = 0.999,
    eps: Float32 = 1e-8,
    fused: Bool = False,
) raises -> Optimizer:
    return LAMB(params, lr=lr, b1=b1, b2=b2, eps=eps, adam=True, fused=fused)


struct AdamW(Movable, Stateful):
    var optimizer: Optimizer

    def __init__(
        out self,
        p: Tensor,
        *,
        lr: Float32 = 0.001,
        weight_decay: Float32 = 0.01,
        b1: Float32 = 0.9,
        b2: Float32 = 0.999,
        eps: Float32 = 1e-8,
        fused: Bool = False,
    ) raises:
        self = Self(
            [p.copy()],
            lr=lr,
            weight_decay=weight_decay,
            b1=b1,
            b2=b2,
            eps=eps,
            fused=fused,
        )

    def __init__(
        out self,
        params: List[Tensor],
        *,
        lr: Float32 = 0.001,
        weight_decay: Float32 = 0.01,
        b1: Float32 = 0.9,
        b2: Float32 = 0.999,
        eps: Float32 = 1e-8,
        fused: Bool = False,
    ) raises:
        self.optimizer = LAMB(
            params,
            lr=lr,
            b1=b1,
            b2=b2,
            eps=eps,
            weight_decay=weight_decay,
            adam=True,
            fused=fused,
        )

    def parameter(self, index: Int = 0) -> Tensor:
        return self.optimizer.parameter(index)

    def add_state(self, mut state: StateDict, prefix: String) raises:
        self.optimizer.add_state(state, prefix)

    def zero_grad(self):
        self.optimizer.zero_grad()

    def step(self, *, training: Bool = True) raises:
        self.optimizer.step(training=training)


struct Muon(Movable, Stateful):
    var optimizer: Optimizer

    def __init__(
        out self,
        p: Tensor,
        *,
        lr: Float32 = 0.001,
        weight_decay: Float32 = 0.1,
        momentum: Float32 = 0.95,
        ns_steps: Int = 5,
        var ns_coefficients: List[Float32] = [3.4445, -4.775, 2.0315],
        nesterov: Bool = True,
        fused: Bool = False,
    ) raises:
        self = Self(
            [p.copy()],
            lr=lr,
            weight_decay=weight_decay,
            momentum=momentum,
            ns_steps=ns_steps,
            ns_coefficients=ns_coefficients^,
            nesterov=nesterov,
            fused=fused,
        )

    def __init__(
        out self,
        params: List[Tensor],
        *,
        lr: Float32 = 0.001,
        weight_decay: Float32 = 0.1,
        momentum: Float32 = 0.95,
        ns_steps: Int = 5,
        var ns_coefficients: List[Float32] = [3.4445, -4.775, 2.0315],
        nesterov: Bool = True,
        fused: Bool = False,
    ) raises:
        if fused:
            raise Error("Muon does not support fused optimizer state")
        self.optimizer = LARS(
            params,
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
            ns_steps=ns_steps,
            ns_coefficients=ns_coefficients^,
            nesterov=nesterov,
            classic=False,
            pre_wd=False,
            tcoef=0,
        )

    def parameter(self, index: Int = 0) -> Tensor:
        return self.optimizer.parameter(index)

    def add_state(self, mut state: StateDict, prefix: String) raises:
        self.optimizer.add_state(state, prefix)

    def zero_grad(self):
        self.optimizer.zero_grad()

    def step(self, *, training: Bool = True) raises:
        self.optimizer.step(training=training)
