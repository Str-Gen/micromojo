"""Compare one residual block with local backward replay. Pass eager or replay for profiling."""

from std.collections import Set
from std.sys import argv, size_of
from micromojo import gpu_target_available
from std.testing import assert_equal, assert_true
from std.time import perf_counter_ns
from micromojo import AdamW, Device, RNG, cross_entropy
from micromojo.device import ptr
from micromojo.nn import dropout
from ramp_common import F32, I32
from ramp_models import Residual


def retained(x: F32, mut seen: Set[Int]) -> Int:
    # Count distinct activation buffers, excluding input and parameter storage.
    var pending: List[F32] = [x.copy()]
    var total = 0
    while pending:
        var t = pending.pop()
        var address = Int(ptr(t.node[].buf))
        if address not in seen:
            seen.add(address)
            total += t.numel() * size_of[Float32]()
        for parent in t.node[].parents:
            pending.append(F32(parent.copy()))
    return total


def run(device: Device, replay: Bool, repeats: Int, probability: Float64 = 0) raises -> List[F32]:
    var rng = RNG(123)
    var model = Residual(device, rng)
    var x = rng.uniform([2, 3, 32, 32], -1, 1, device)
    var labels = I32([0, 2], [2], device)
    var params = model.parameters()
    var opt = AdamW(params)
    var seen = Set[Int]()
    for p in params:
        seen.add(Int(ptr(p.node[].buf)))
    seen.add(Int(ptr(x.node[].buf)))
    var result = List[F32]()
    var start = perf_counter_ns()
    for i in range(repeats + 1):
        if i == 1:
            device.synchronize()
            start = perf_counter_ns()
        opt.zero_grad()
        x.zero_grad()
        var seed = rng.next()
        var h = dropout(model.block(x), probability, training=True, seed=seed)
        if replay:
            h = h.detach()
            h.node[].tracked = True
        if i == 0:
            print("replay", replay, "retained bytes", retained(h, seen))
        var loss = cross_entropy(model.head(h.flatten(2).mean(-1)), labels)
        loss.backward()
        if replay:
            # Seed just this block with the gradient from the head.
            var dy = h.grad()
            var block = model.block(x, update_stats=False)
            dropout(block, probability, training=True, seed=seed).backward(dy)
        opt.step()
        if i == repeats:
            result.append(loss.detach())
            result.append(x.grad())
            for p in params:
                result.append(p.grad())
                result.append(p.copy())
            for bn in [model.bn1.copy(), model.bn2.copy()]:
                result.append(bn.running_mean.copy())
                result.append(bn.running_var.copy())
    device.synchronize()
    print(device.name(), "ms/step", Float64(perf_counter_ns() - start) / 1e6 / Float64(repeats))
    return result^


def check_evaluation(device: Device) raises:
    var rng = RNG(10)
    var model = Residual(device, rng)
    var x = rng.uniform([2, 3, 5, 5], -1, 1, device)
    _ = model.block(x, training=True)
    var stats = [
        model.bn1.running_mean.copy(), model.bn1.running_var.copy(),
        model.bn2.running_mean.copy(), model.bn2.running_var.copy(),
    ]
    var before = [t.values() for t in stats]
    # In evaluation a sample must be independent of its batch companions.
    var first = x.narrow(0, 0, 1)
    var alone = model.block(first, training=False)
    var together = model.block(x, training=False).narrow(0, 0, 1)
    assert_true((alone - together).square().max().item() < 1e-10)
    for i in range(len(stats)):
        assert_equal(before[i], stats[i].values())


def compare(device: Device, probability: Float64) raises:
    var expected = run(device, False, 5, probability)
    var actual = run(device, True, 5, probability)
    for i in range(len(expected)):
        var a = actual[i].values()
        var b = expected[i].values()
        assert_equal(len(a), len(b))
        for j in range(len(a)):
            assert_true(abs(a[j] - b[j]) < 1e-6)
    print("PASS residual replay, dropout", probability, "loss", actual[0].item())


def check(device: Device) raises:
    check_evaluation(device)
    compare(device, 0)
    compare(device, 0.25)


def main() raises:
    var args = argv()
    if len(args) > 1:
        _ = run(Device.gpu(), args[1] == "replay", 5)
        return
    check(Device())
    comptime if gpu_target_available():
        check(Device.gpu())
