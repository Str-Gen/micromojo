"""Steady-state training-step timing split into forward, backward and step.

Usage: mojo run -I . benchmarks/train_step.mojo {cpu|gpu} [batch] [hidden] [steps] [mlp|cnn]

`hidden` sets the MLP width and is ignored by the MNIST-shaped CNN. The CNN
covers convolution, max pooling, channel bias and ReLU in addition to the
GEMMs, so it exercises the non-matmul kernels that dominate small models.
"""

from std.sys import argv
from std.time import perf_counter_ns

from mojograd import (
    AdamW,
    Conv2d,
    GPU,
    Linear,
    Model,
    RNG,
    Tensor,
    TypedTensor,
    cross_entropy,
    get_parameters,
)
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
        raise Error(t"unknown model {kind}; use mlp or cnn")
