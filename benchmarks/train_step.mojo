"""Steady-state training-step timing split into forward, backward and step.

Usage: mojo run -I . benchmarks/train_step.mojo {cpu|gpu} [batch] [hidden] [steps] [mlp|cnn|captured]

`hidden` sets the MLP width and is ignored by the MNIST-shaped CNN. The CNN
covers convolution, max pooling, channel bias and ReLU in addition to the
GEMMs, so it exercises the non-matmul kernels that dominate small models.
`captured` runs the same MLP step as one TinyJit plan over DeferredTensors
(forward, backward and AdamW) with a symbolic batch; it reports only the
total, and checks that a smaller batch replays without a new compilation.
"""

from std.sys import argv
from std.time import perf_counter_ns

from mojograd import (
    AdamW,
    Conv2d,
    CustomKernel,
    DeferredTensor,
    Dimension,
    TinyJit,
    linear,
    GPU,
    Linear,
    Model,
    RNG,
    Slice,
    Tensor,
    TypedTensor,
    cross_entropy,
    get_parameters,
)
from mojograd.layout import _Layout
from mojograd.state import StateDict, _state_key


struct MLP(Model):
    var l1: Linear
    var l2: Linear
    var l3: Linear

    def __init__(
        out self, mut rng: RNG, hidden: Int, device: Optional[GPU]
    ) raises:
        self.l1 = Linear(rng, 784, hidden, device=device)
        self.l2 = Linear(rng, hidden, hidden, device=device)
        self.l3 = Linear(rng, hidden, 10, device=device)

    def add_state(self, mut state: StateDict, prefix: String) raises:
        self.l1.add_state(state, _state_key(prefix, "l1"))
        self.l2.add_state(state, _state_key(prefix, "l2"))
        self.l3.add_state(state, _state_key(prefix, "l3"))

    def forward(self, x: Tensor) raises -> Tensor:
        return self.l3(self.l2(self.l1(x).relu()).relu())

    @staticmethod
    def flops_per_sample(hidden: Int) -> Float64:
        return 6.0 * Float64(784 * hidden + hidden * hidden + hidden * 10)


struct CNN(Model):
    var c1: Conv2d
    var c2: Conv2d
    var fc1: Linear
    var fc2: Linear

    def __init__(out self, mut rng: RNG, device: Optional[GPU]) raises:
        self.c1 = Conv2d(rng, 1, 32, [3, 3], device=device)
        self.c2 = Conv2d(rng, 32, 64, [3, 3], device=device)
        self.fc1 = Linear(rng, 64 * 5 * 5, 128, device=device)
        self.fc2 = Linear(rng, 128, 10, device=device)

    def add_state(self, mut state: StateDict, prefix: String) raises:
        self.c1.add_state(state, _state_key(prefix, "c1"))
        self.c2.add_state(state, _state_key(prefix, "c2"))
        self.fc1.add_state(state, _state_key(prefix, "fc1"))
        self.fc2.add_state(state, _state_key(prefix, "fc2"))

    def forward(self, x: Tensor) raises -> Tensor:
        var h = self.c1(x).relu().max_pool2d([2, 2])
        h = self.c2(h).relu().max_pool2d([2, 2])
        var batch = h.shape()[0]
        return self.fc2(self.fc1(h.reshape([batch, 64 * 5 * 5])).relu())

    @staticmethod
    def flops_per_sample() -> Float64:
        return 6.0 * Float64(
            26 * 26 * 32 * 9 + 11 * 11 * 64 * 32 * 9 + 64 * 25 * 128 + 128 * 10
        )


def _sync(device: Optional[GPU]) raises:
    if case .Some(gpu) = device:
        gpu.synchronize()


def bench[
    M: Model
](
    model: M,
    var x: Tensor,
    batch: Int,
    steps: Int,
    device: Optional[GPU],
    flops_per_sample: Float64,
    label: String,
) raises:
    var optimizer = AdamW(get_parameters(model), lr=1e-3)
    var labels = List[UInt8](capacity=batch)
    for i in range(batch):
        labels.append(UInt8(i % 10))
    var y = TypedTensor[.uint8](labels^, [batch], device=device)

    var fwd = 0
    var bwd = 0
    var opt = 0
    var last: Float32 = 0
    for step in range(steps + 2):
        _sync(device)
        var t0 = perf_counter_ns()
        var loss = cross_entropy(model.forward(x), y)
        _sync(device)
        var t1 = perf_counter_ns()
        loss.backward()
        _sync(device)
        var t2 = perf_counter_ns()
        optimizer.optimizer.step()
        optimizer.optimizer.zero_grad()
        _sync(device)
        var t3 = perf_counter_ns()
        if step >= 2:  # warmup
            fwd += Int(t1 - t0)
            bwd += Int(t2 - t1)
            opt += Int(t3 - t2)
        if step == steps + 1:
            last = loss.item()
    var n = Float64(steps)
    var total = Float64(fwd + bwd + opt) / n
    print(
        t"device={'gpu' if device else 'cpu'} {label} batch={batch}"
        t" fwd_ms={Float64(fwd) / n / 1e6} bwd_ms={Float64(bwd) / n / 1e6}"
        t" step_ms={Float64(opt) / n / 1e6} total_ms={total / 1e6}"
        t" samples_per_s={Float64(batch) / (total / 1e9)}"
        t" gflops={flops_per_sample * Float64(batch) / total} loss={last}"
    )


comptime _B1: Float32 = 0.9
comptime _B2: Float32 = 0.999
comptime _EPS: Float32 = 1e-8
comptime _LR: Float32 = 1e-3
comptime _WD: Float32 = 0.01


def _linear_forward(inputs: List[Tensor]) raises -> Tensor:
    return linear(inputs[0], inputs[1])


def _linear_backward(
    index: Int, grad: Tensor, inputs: List[Tensor]
) raises -> Tensor:
    if index == 0:
        return grad @ inputs[1]
    return grad.permute([1, 0]) @ inputs[0]


def _leaf(value: Tensor) raises -> Tensor:
    return Tensor.from_typed(value.detach().as_typed(), requires_grad=True)


def _xent_forward(inputs: List[Tensor]) raises -> Tensor:
    # Dense one-hot targets keep the labels on the device.
    return cross_entropy(inputs[0], inputs[1])


def _xent_backward(
    index: Int, grad: Tensor, inputs: List[Tensor]
) raises -> Tensor:
    var logits = _leaf(inputs[0])
    var targets: List[Tensor] = [logits.copy()]
    var loss = cross_entropy(logits, inputs[1])
    return loss.gradient(targets, grad)[0].copy()


def _scalar(like: DeferredTensor, value: Float32) raises -> DeferredTensor:
    return like._filled(_Layout([], 1), value)


def _captured_step(
    inputs: List[DeferredTensor], state: List[DeferredTensor]
) raises -> List[DeferredTensor]:
    """state: the six MLP parameters, their first and second moments, and
    the two beta powers."""
    var lin = CustomKernel("linear", _linear_forward, _linear_backward)
    var xent = CustomKernel("cross_entropy", _xent_forward, _xent_backward)
    var h = inputs[0].copy()
    for layer in range(3):
        var w = state[2 * layer].copy()
        var shape = h.shape()
        shape[1] = w.shape()[0]
        h = DeferredTensor.custom_kernel(lin, [h.copy(), w^], shape^)
        h = h + state[2 * layer + 1]
        if layer < 2:
            h = h.relu()
    var loss = DeferredTensor.custom_kernel(xent, [h^, inputs[1].copy()], [])
    var params = List[DeferredTensor]()
    for i in range(6):
        params.append(state[i].copy())
    var grads = loss.gradient(params)
    ref one = state[18]
    var power1 = state[18] * _scalar(one, _B1)
    var power2 = state[19] * _scalar(one, _B2)
    var c1 = (_scalar(one, 1) - power1).reciprocal()
    var c2 = (_scalar(one, 1) - power2).reciprocal()
    for i in range(6):
        ref g = grads[i]
        var first = state[6 + i] * _scalar(one, _B1) + g * _scalar(one, 1 - _B1)
        var second = state[12 + i] * _scalar(one, _B2) + (g * g) * _scalar(
            one, 1 - _B2
        )
        var direction = (first * c1) / (
            (second * c2).sqrt() + _scalar(one, _EPS)
        ) + state[i] * _scalar(one, _WD)
        state[i].assign(state[i] - direction * _scalar(one, _LR))
        state[6 + i].assign(first)
        state[12 + i].assign(second)
    state[18].assign(power1)
    state[19].assign(power2)
    return [loss^]


def _zeros(shape: List[Int], device: Optional[GPU]) raises -> DeferredTensor:
    return DeferredTensor(
        Tensor.from_typed(TypedTensor[.float32].full(shape.copy(), 0, device=device))
    )


def bench_captured(
    model: MLP, var x: Tensor, batch: Int, steps: Int, device: Optional[GPU]
) raises:
    var params = get_parameters(model)
    var state = List[DeferredTensor]()
    for p in params:
        state.append(DeferredTensor(p, requires_grad=True))
    for _ in range(2):
        for p in params:
            state.append(_zeros(p.shape(), device))
    for _ in range(2):
        state.append(
            DeferredTensor(
                Tensor.from_typed(TypedTensor[.float32].full([1], 1, device=device))
            )
        )
    var labels = List[Float32](length=batch * 10, fill=0)
    for i in range(batch):
        labels[i * 10 + i % 10] = 1
    var y = Tensor.from_typed(
        TypedTensor[.float32](labels^, [batch, 10], device=device)
    )
    var rows = Dimension("batch", 1, batch)
    var jit = TinyJit[_captured_step](
        [[rows.copy(), Dimension(784)], [rows.copy(), Dimension(10)]]
    )
    var total = 0
    var last: Float32 = 0
    for step in range(steps + 2):
        _sync(device)
        var t0 = perf_counter_ns()
        var loss = jit([DeferredTensor(x), DeferredTensor(y)], state)
        _sync(device)
        var t1 = perf_counter_ns()
        if step >= 2:
            total += Int(t1 - t0)
        if step == steps + 1:
            last = loss[0].item()
    # A smaller batch within the bounds replays the same plan.
    var half = batch // 2
    _ = jit(
        [
            DeferredTensor(x.slice([Slice(stop=half)])),
            DeferredTensor(y.slice([Slice(stop=half)])),
        ],
        state,
    )
    var ms = Float64(total) / Float64(steps) / 1e6
    print(
        t"device={'gpu' if device else 'cpu'} captured mlp batch={batch}"
        t" total_ms={ms} compilations={jit.compilation_count()} loss={last}"
    )


def main() raises:
    var args = argv()
    var on_gpu = len(args) > 1 and args[1] == "gpu"
    var batch = Int(String(args[2])) if len(args) > 2 else 512
    var hidden = Int(String(args[3])) if len(args) > 3 else 2048
    var steps = Int(String(args[4])) if len(args) > 4 else 20
    var kind = String(args[5]) if len(args) > 5 else String("mlp")
    var device: Optional[GPU] = None
    if on_gpu:
        device = GPU()
    var rng = RNG(0)
    if kind == "cnn":
        var model = CNN(rng, device)
        var x = Tensor.from_typed(
            rng.uniform([batch, 1, 28, 28], 0, 1, device=device),
            requires_grad=False,
        )
        bench(model, x^, batch, steps, device, CNN.flops_per_sample(), "cnn")
    elif kind == "captured":
        var model = MLP(rng, hidden, device)
        var x = Tensor.from_typed(
            rng.uniform([batch, 784], 0, 1, device=device), requires_grad=False
        )
        bench_captured(model, x^, batch, steps, device)
    elif kind == "mlp":
        var model = MLP(rng, hidden, device)
        var x = Tensor.from_typed(
            rng.uniform([batch, 784], 0, 1, device=device), requires_grad=False
        )
        bench(
            model,
            x^,
            batch,
            steps,
            device,
            MLP.flops_per_sample(hidden),
            String(t"mlp hidden={hidden}"),
        )
    else:
        raise Error(t"unknown model {kind}; use mlp, cnn or captured")
