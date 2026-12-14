"""Schedule boundaries and real GPU updates against scalar recurrence references."""

from std.math import sqrt
from std.testing import assert_equal, assert_true, assert_raises
from micromojo import AdamW, Device, OneCycle, SGD, Tensor, clip_grad_norm

comptime F32 = Tensor[DType.float32]


def close(actual: Float64, expected: Float64, tolerance: Float64 = 1e-12) raises:
    assert_true(abs(actual - expected) < tolerance)


def test_schedule() raises:
    var cycle = OneCycle(11, 0.1, anneal_pct=0.2)
    var rates: List[Float64] = [0.01, 0.0325, 0.055, 0.0775, 0.1, 0.0775, 0.055, 0.0325, 0.01, 0.00505, 0.0001]
    var momenta: List[Float64] = [0.95, 0.925, 0.9, 0.875, 0.85, 0.875, 0.9, 0.925, 0.95, 0.95, 0.95]
    for i in range(11):
        var lr, momentum = cycle(i)
        close(lr, rates[i])
        close(momentum, momenta[i])
    # Random access/resumption has no scheduler cursor to restore.
    close(cycle(4)[0], cycle.copy()(4)[0])
    close(cycle(0)[0], 0.01)
    var short_cycle = OneCycle(4, 0.1)
    close(short_cycle(1)[0], 0.1)
    close(short_cycle(2)[0], 0.01)
    close(short_cycle(3)[0], 0.0001)
    with assert_raises():
        _ = cycle(-1)
    with assert_raises():
        _ = cycle(11)
    with assert_raises():
        _ = OneCycle(3, 0.1)
    with assert_raises():
        _ = OneCycle(11, 0)
    with assert_raises():
        _ = OneCycle(11, 0.1, div=0)
    with assert_raises():
        _ = OneCycle(11, 0.1, final_div=0.5)
    with assert_raises():
        _ = OneCycle(11, 0.1, anneal_pct=0)
    with assert_raises():
        _ = OneCycle(11, 0.1, anneal_pct=1)
    with assert_raises():
        _ = OneCycle(4, 0.1, anneal_pct=0.9)
    with assert_raises():
        _ = OneCycle(11, 0.1, min_momentum=-0.1)
    with assert_raises():
        _ = OneCycle(11, 0.1, min_momentum=0.99)
    with assert_raises():
        _ = OneCycle(11, 0.1, max_momentum=1)
    print("PASS OneCycle boundaries, values, resumption, invalid inputs")


def test_updates(device: Device) raises:
    var cycle = OneCycle(11, 0.1, anneal_pct=0.2)
    var a = F32.full([1], 2, device, requires_grad=True)
    var s = F32.full([1], 2, device, requires_grad=True)
    var adam = AdamW([a.copy()], b2=0.99, weight_decay=0.2)
    var sgd = SGD([s.copy()])  # Exercise enabling momentum after construction.
    assert_equal(len(sgd.b), 0)
    var expected_a: Float64 = 2
    var expected_s: Float64 = 2
    var m: Float64 = 0
    var v: Float64 = 0
    var buffer: Float64 = 0
    var beta1_product: Float64 = 1
    var beta2_product: Float64 = 1
    var gradients: List[Float64] = [1, -0.5, 0, 2, -1, 0.25, 0, -0.75, 0.5, 1, -0.25]
    for step in range(11):
        var lr, momentum = cycle(step)
        var g = gradients[step]
        adam.zero_grad()
        sgd.zero_grad()
        (a * g).sum().backward()
        (s * g).sum().backward()
        cycle.apply(adam, step)
        cycle.apply(sgd, step)
        adam.step()
        sgd.step()
        m = momentum * m + (1 - momentum) * g
        v = 0.99 * v + 0.01 * g * g
        beta1_product *= momentum
        beta2_product *= 0.99
        expected_a -= lr * (m / (1 - beta1_product) / (sqrt(v / (1 - beta2_product)) + 1e-8) + 0.2 * expected_a)
        buffer = momentum * buffer + g
        expected_s -= lr * buffer
        close(Float64(a.item()), expected_a, 2e-6)
        close(Float64(s.item()), expected_s, 2e-6)
        close(Float64(adam.m[0].item()), m, 2e-6)
        close(Float64(adam.v[0].item()), v, 2e-6)
        close(adam.b1_t, beta1_product)
        close(adam.b2, 0.99)
        close(adam.weight_decay, 0.2)
    # LR-only scheduling preserves the optimizer's momentum and state.
    cycle.apply(adam, 4, cycle_momentum=False)
    cycle.apply(sgd, 4, cycle_momentum=False)
    close(adam.lr, 0.1)
    close(sgd.lr, 0.1)
    close(adam.b1, 0.95)
    close(sgd.momentum, 0.95)
    close(Float64(sgd.b[0].item()), buffer, 2e-6)
    close(Float64(adam.m[0].item()), m, 2e-6)
    with assert_raises():
        cycle.apply(adam, 11)
    close(adam.lr, 0.1)
    var plain_sgd = SGD([s.copy()])
    cycle.apply(plain_sgd, 0, cycle_momentum=False)
    assert_equal(len(plain_sgd.b), 0)
    close(plain_sgd.momentum, 0)
    print("PASS GPU scheduled SGD and AdamW: 22 updates, beta products, decoupled decay, LR-only mode")


def test_clipping(device: Device) raises:
    var a = F32.full([1], 0, device, requires_grad=True)
    var b = F32.full([1], 0, device, requires_grad=True)
    var params: List[F32] = [a.copy(), b.copy(), a.copy()]
    var opt = SGD(params, lr=1)
    (a * 3 - b * 4).sum().backward()
    with assert_raises():
        _ = clip_grad_norm(params, 0)
    close(Float64(clip_grad_norm(params, 2.5).item()), 5)
    close(Float64(clip_grad_norm(params, 10).item()), 2.5)
    opt.step()
    close(Float64(a.item()), -1.5)
    close(Float64(b.item()), 2)
    opt.zero_grad()
    ((a + b) * 0).sum().backward()
    close(Float64(clip_grad_norm(params, 1).item()), 0)
    close(Float64(a.grad().item()), 0)
    opt.zero_grad()
    ((a + b) * 1e25).sum().backward()
    _ = clip_grad_norm(params, 1)
    close(Float64(a.grad().item()), 1 / sqrt(Float64(2)), 1e-6)
    close(Float64(b.grad().item()), 1 / sqrt(Float64(2)), 1e-6)
    print("PASS global clipping", device.name())


def main() raises:
    test_schedule()
    var device = Device.gpu()
    test_clipping(Device())
    test_clipping(device)
    test_updates(device)
    device.synchronize()
