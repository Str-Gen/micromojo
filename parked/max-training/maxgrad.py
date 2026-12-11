"""A minimal training library on MAX graphs: reverse-mode autograd, Linear, AdamW.

Everything here runs once, while a training step is being staged into a graph.
MAX then compiles the whole step (forward, backward, optimizer) into one model.
Kernels MAX lacks are Mojo custom ops in kernels/ (only xent_grad so far).
"""

from __future__ import annotations

import math
from pathlib import Path

from max.dtype import DType
from max.graph import BufferType, DeviceRef, TensorType, TensorValue, ops

KERNELS = Path(__file__).resolve().parent / "kernels"


class Var:
    """A graph value plus how to push its gradient to the values it came from."""

    def __init__(self, value: TensorValue, parents=(), backward=None):
        self.value, self.parents, self.backward = value, parents, backward

    def __matmul__(self, other: Var) -> Var:
        a, b = self.value, other.value
        return Var(a @ b, (self, other), lambda g: (g @ ops.transpose(b, -1, -2), ops.transpose(a, -1, -2) @ g))

    def __add__(self, other: Var) -> Var:
        a, b = self.value, other.value
        return Var(a + b, (self, other), lambda g: (_unbroadcast(g, a), _unbroadcast(g, b)))

    def relu(self) -> Var:
        x = self.value
        return Var(ops.relu(x), (self,), lambda g: (ops.where(x > 0, g, ops.constant(0.0, DType.float32, g.device)),))

    @property
    def T(self) -> Var:
        return Var(ops.transpose(self.value, -1, -2), (self,), lambda g: (ops.transpose(g, -1, -2),))


def _unbroadcast(g: TensorValue, like: TensorValue) -> TensorValue:
    """Sum a gradient back down to the shape of the operand that was broadcast."""
    while g.rank > like.rank:
        g = ops.squeeze(ops.sum(g, axis=0), 0)
    for axis, dim in enumerate(like.shape):
        if dim == 1 and g.shape[axis] != 1:
            g = ops.sum(g, axis=axis)
    return g


def cross_entropy(logits: Var, labels: TensorValue) -> Var:
    """Mean softmax cross-entropy over integer labels; the gradient is a Mojo kernel."""
    x = logits.value
    peak = ops.max(x, axis=-1)
    lse = ops.log(ops.sum(ops.exp(x - peak), axis=-1)) + peak
    picked = ops.gather_nd(x, ops.unsqueeze(labels, -1), batch_dims=1)
    loss = ops.mean(ops.squeeze(lse, -1) - picked, axis=0)

    def backward(g):
        out = TensorType(DType.float32, x.shape, x.device)
        grad = ops.custom("xent_grad", x.device, [x, labels], [out])[0].tensor
        return (grad * g,)

    return Var(loss, (logits,), backward)


def gradients(loss: Var, params: list[Var]) -> list[TensorValue]:
    """Reverse-mode sweep from a scalar loss; returns d(loss)/d(param) per param."""
    order, seen = [], set()

    def visit(v):
        if id(v) not in seen:
            seen.add(id(v))
            for p in v.parents:
                visit(p)
            order.append(v)

    visit(loss)
    grads = {id(loss): ops.constant(1.0, DType.float32, loss.value.device)}
    for v in reversed(order):
        if v.backward is None or id(v) not in grads:
            continue
        for parent, g in zip(v.parents, v.backward(grads[id(v)])):
            grads[id(parent)] = grads[id(parent)] + g if id(parent) in grads else g
    return [grads[id(p)] for p in params]


class Linear:
    """y = x @ W.T + b with W shaped (out, in), as in tinygrad and mojograd."""

    def __init__(self, name: str, fan_in: int, fan_out: int):
        self.shapes = {f"{name}.weight": (fan_out, fan_in), f"{name}.bias": (fan_out,)}
        self.bound = 1 / math.sqrt(fan_in)

    def __call__(self, x: Var, w: Var, b: Var) -> Var:
        return x @ w.T + b


class AdamW:
    """tinygrad's AdamW (LAMB with adam=True): state lives in mutable graph buffers."""

    def __init__(self, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8, weight_decay=0.01):
        self.lr, self.b1, self.b2, self.eps, self.wd = lr, b1, b2, eps, weight_decay

    @staticmethod
    def state_types(shapes: list[tuple], device: DeviceRef) -> list[BufferType]:
        """Buffers for params, m and v (each in shapes order), then b1_t, b2_t."""
        per = [BufferType(DType.float32, s, device) for s in shapes]
        return per * 3 + [BufferType(DType.float32, (1,), device)] * 2

    def step(self, params, ms, vs, b1_t, b2_t, grads):
        c = lambda v: ops.constant(v, DType.float32, grads[0].device)
        b1_now = ops.buffer_load(b1_t) * c(self.b1)
        b2_now = ops.buffer_load(b2_t) * c(self.b2)
        ops.buffer_store(b1_t, b1_now)
        ops.buffer_store(b2_t, b2_now)
        for p, m, v, g in zip(params, ms, vs, grads):
            m_new = c(self.b1) * ops.buffer_load(m) + c(1 - self.b1) * g
            v_new = c(self.b2) * ops.buffer_load(v) + c(1 - self.b2) * (g * g)
            m_hat = m_new / (c(1.0) - b1_now)
            v_hat = v_new / (c(1.0) - b2_now)
            t = ops.buffer_load(p)
            ops.buffer_store(m, m_new)
            ops.buffer_store(v, v_new)
            ops.buffer_store(p, t - c(self.lr) * (m_hat / (ops.sqrt(v_hat) + c(self.eps)) + c(self.wd) * t))
