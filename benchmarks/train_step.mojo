"""Steady-state MLP training-step timing split into forward, backward and step.

Usage: mojo run -I . benchmarks/train_step.mojo {cpu|gpu} [batch] [hidden] [steps]
"""

from std.sys import argv
from std.time import perf_counter_ns

from mojograd import (
    AdamW,
    GPU,
    Linear,
    RNG,
    Tensor,
    TypedTensor,
    cross_entropy,
    get_parameters,
)
from mojograd.state import StateDict, Stateful, _state_key


struct MLP(Stateful):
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

    def __call__(self, x: Tensor) raises -> Tensor:
        return self.l3(self.l2(self.l1(x).relu()).relu())


def _sync(device: Optional[GPU]) raises:
    if case .Some(gpu) = device:
        gpu.synchronize()


def main() raises:
    var args = argv()
    var on_gpu = len(args) > 1 and args[1] == "gpu"
    var batch = Int(String(args[2])) if len(args) > 2 else 512
    var hidden = Int(String(args[3])) if len(args) > 3 else 2048
    var steps = Int(String(args[4])) if len(args) > 4 else 20
    var device: Optional[GPU] = None
    if on_gpu:
        device = GPU()
    var rng = RNG(0)
    var model = MLP(rng, hidden, device)
    var optimizer = AdamW(get_parameters(model), lr=1e-3)
    var x = Tensor.from_typed(
        rng.uniform([batch, 784], 0, 1, device=device), requires_grad=False
    )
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
        var loss = cross_entropy(model(x), y)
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
    var flops = 6.0 * Float64(batch) * Float64(
        784 * hidden + hidden * hidden + hidden * 10
    )
    print(
        t"device={'gpu' if on_gpu else 'cpu'} batch={batch} hidden={hidden}"
        t" fwd_ms={Float64(fwd) / n / 1e6} bwd_ms={Float64(bwd) / n / 1e6}"
        t" step_ms={Float64(opt) / n / 1e6} total_ms={total / 1e6}"
        t" matmul_gflops={flops / total} loss={last}"
    )
