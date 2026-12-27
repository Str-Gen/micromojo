"""Compare rollout with differentiable prefix reuse and complete re-encoding."""

from std.math import isfinite
from std.memory import ArcPointer
from std.sys import argv
from std.time import perf_counter_ns

from micromojo import AdamW, Device, RNG
from micromojo.nn import l1_loss
from jepa_actions import ActionPredictor
from ramp_common import F32
from steps import windows


def recompute(model: ActionPredictor, x: F32) raises -> F32:
    var prefix = x.copy()
    var steps = model.actions.shape()[1]
    for t in range(steps):
        var prediction = model._predict(prefix).narrow(1, t, 1)
        prefix = F32.cat([prefix.copy(), prediction^], 1)
    return prefix.narrow(1, 1, steps)


def measure(
    d: Device, steps: Int, batch: Int, patches: Int, train: Bool, cached: Bool, reps: Int,
    mut reference: List[F32], buffers: Bool,
) raises:
    var rng = RNG(55)
    var x = rng.uniform([batch, 1, patches, 128], -1, 1, d, requires_grad=False)
    var actions = rng.uniform([batch, steps, 7], -1, 1, d, requires_grad=False)
    var states = rng.uniform([batch, steps, 7], -1, 1, d, requires_grad=False)
    var future = rng.uniform([batch, steps, patches, 128], -1, 1, d, requires_grad=False)
    var model = ActionPredictor(actions, states, patches, 128, 64, d, rng, rollout=True)
    var opt = AdamW(model.parameters(), lr=1e-4)
    var result = ArcPointer(List[F32]())
    var variant = "cached" if cached else "recompute"
    if buffers:
        variant = "preallocated" if cached else "append"
    var mode = "train" if train else "infer"
    var label = String(t"{mode},{batch},{steps},{patches},{variant}")

    def predict() raises {imm} -> F32:
        if buffers:
            return model._rollout(x, preallocate=cached)
        return model(x) if cached else recompute(model, x)

    def compute() raises {imm}:
        result[].clear()
        if train:
            var loss = l1_loss(predict(), future)
            result[].append(loss.detach())
            loss.backward()
        else:
            with d.no_grad():
                var y = predict()
                if y.requires_grad() or len(y.node[].parents) or y.device() != d:
                    raise Error("wrong inference tracking or device")
                result[].append(y^)

    d.synchronize()
    var start = perf_counter_ns()
    var graph = d.capture(compute)
    var setup = perf_counter_ns() - start
    if buffers:
        # Device.alloc retains one byte view per allocation made during
        # capture. Exclude parameters and inputs allocated beforehand.
        var storage = 0
        for buf in graph._buffers[]:
            storage += len(buf)
        print(label, "captured_bytes", storage, sep=",")

    # Compare one replay at the same initialization, including every
    # parameter gradient, before AdamW changes the weights. Keep copies
    # independent of the buffers that the timed replay overwrites.
    graph.replay()
    var actual = result[].copy()
    if train:
        actual.extend([p.grad() for p in opt.params])
    if not reference:
        for item in actual:
            reference.append(item.cast[.float32]())
    else:
        if len(reference) != len(actual):
            raise Error("rollout output count mismatch")
        var worst = Float32(0)
        for j in range(len(actual)):
            if actual[j].shape() != reference[j].shape():
                raise Error("rollout shape mismatch")
            var x = actual[j].values()
            var y = reference[j].values()
            for i in range(len(x)):
                var error = abs(x[i] - y[i])
                if not (error <= 2e-5 + 2e-4 * abs(y[i])):
                    raise Error(String(t"rollout mismatch at {j},{i}, {x[i]} vs {y[i]}"))
                worst = max(worst, error)
        print(label, "verified", worst, sep=",")
        reference.clear()

    def step() raises {mut opt, imm}:
        graph.replay()
        if train:
            opt.step()

    windows(d, label, reps, step, setup)
    var sample = result[][0].square().mean().item()
    if not isfinite(sample):
        raise Error("nonfinite rollout output")
    print(label, "mean_square", sample, sep=",")


def main() raises:
    var args = argv()
    var reps = Int(args[1]) if len(args) > 1 else 12
    var steps = Int(args[2]) if len(args) > 2 else 4
    var batch = Int(args[3]) if len(args) > 3 else 4
    var patches = Int(args[4]) if len(args) > 4 else 64
    var reverse = Int(args[5]) if len(args) > 5 else 0
    var buffers = len(args) == 7 and args[6] == "--cache"
    if (len(args) > 6 and not buffers) or min(reps, steps, batch, patches) < 1:
        raise Error("usage: rollout [reps] [steps] [batch] [patches] [reverse] [--cache]")
    var d = Device.gpu(cache_bytes=512 << 20)
    for train in [False, True]:
        if buffers and train:
            continue
        var reference = List[F32]()
        for first in [True, False]:
            measure(d, steps, batch, patches, train, first == Bool(reverse), reps, reference, buffers)
