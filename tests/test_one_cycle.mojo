"""Schedule boundaries and optimizer updates against scalar recurrences."""

from std.math import sqrt
from micromojo import gpu_target_available
from std.testing import assert_equal, assert_true, assert_raises
from micromojo import AdamW, Device, LAMB, LARS, Muon, OneCycle, SGD, Tensor, clip_grad_norm, update_ema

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
    print("PASS scheduled SGD and AdamW on", device.name())


def orthogonalize(var x: List[Float64]) -> List[Float64]:
    # Independent FP64 oracle for two Newton-Schulz steps on a 2 by 3 matrix.
    var norm: Float64 = 0
    for v in x:
        norm += v * v
    for i in range(6):
        x[i] /= sqrt(norm) + 1e-7
    for _ in range(2):
        var a = List[Float64](length=4, fill=0)
        for i in range(4):
            for j in range(3):
                a[i] += x[i // 2 * 3 + j] * x[i % 2 * 3 + j]
        var y = [v * 3.4445 for v in x]
        for i in range(2):
            for k in range(2):
                var b = -4.775 * a[i * 2 + k]
                for j in range(2):
                    b += 2.0315 * a[2 * i + j] * a[2 * j + k]
                for j in range(3):
                    y[i * 3 + j] += b * x[k * 3 + j]
        x = y^
    return x^


def test_descent(device: Device) raises:
    for mode in range(5):
        var classic, pre, nesterov = mode == 1 or mode == 3, mode < 3, mode != 1
        var coef: Float64 = 0.3 if 0 < mode < 4 else 0
        var x = [Float64(i - 3) / 4 for i in range(6)]
        var buf = List[Float64](length=6, fill=0)
        var w = F32([Float32(v) for v in x], [2, 3], device, requires_grad=True)
        var opt = Muon([w.copy()], 0.03, 0.7, 0.2, 2) if mode == 4 else LARS(
            [w.copy()], 0.03, 0.7, 0.2, nesterov=nesterov, classic=classic, pre_wd=pre, tcoef=coef,
        )
        for step in range(3):
            var g = [Float64((i + step) % 4 - 1) / 2 for i in range(6)]
            opt.zero_grad()
            w.backward(F32([Float32(v) for v in g], w.shape(), device))
            opt.step()
            var a, b = Float64(0), Float64(0)
            for i in range(6):
                a += x[i] * x[i]
                b += g[i] * g[i]
            var rate = 0.03 * (coef * sqrt(a) / (sqrt(b) + 0.2 * sqrt(a)) if coef else 1)
            for i in range(6):
                if pre:
                    g[i] += 0.2 * x[i]
                if classic:
                    g[i] *= rate
                buf[i] = buf[i] * 0.7 + g[i]
                g[i] = g[i] + 0.7 * buf[i] if nesterov else buf[i]
            if mode == 4:
                g = orthogonalize(g^)
            var actual = w.values()
            var velocity = opt.b[0].values()
            for i in range(6):
                x[i] -= g[i] * (1 if classic else rate) + (0 if pre else 0.006 * x[i])
                close(Float64(actual[i]), x[i], 2e-6)
                close(Float64(velocity[i]), buf[i], 2e-6)
    print("PASS SGD, LARS and Muon", device.name())


def test_trust(device: Device) raises:
    # A nonunit trust ratio and a zero norm exercise both LAMB branches.
    var p = F32([Float32(3), 4], [2], device, requires_grad=True)
    var q = F32.full([2], 0, device, requires_grad=True)
    var g = F32([Float32(2), -1], [2], device)
    var opt = LAMB([p.copy(), q.copy()], lr=0.1, weight_decay=0.25, eps=0.5)
    p.backward(g)
    with assert_raises():
        opt.step()
    assert_equal(p.values(), [Float32(3), 4])
    assert_equal(opt.b1_t, Float64(1))
    q.backward(g)
    opt.step()
    var x = 2.0 / 2.5 + 0.75
    var y = -1.0 / 1.5 + 1
    var scale = 0.5 / sqrt(x * x + y * y)
    close(Float64(p.values()[0]), 3 - scale * x, 2e-6)
    close(Float64(p.values()[1]), 4 - scale * y, 2e-6)
    close(Float64(q.values()[0]), -0.08, 2e-6)
    close(Float64(q.values()[1]), 0.1 / 1.5, 2e-6)
    print("PASS LAMB trust ratio", device.name())


def test_invalid_state(device: Device) raises:
    # A bad second parameter must leave the first weight and all state untouched.
    var p = F32.full([1], 5, device, requires_grad=True)
    var q = F32.full([3], 2, device, requires_grad=True)
    var params: List[F32] = [p.copy(), q.copy()]
    var sgd = SGD(params, 1, 0.9)
    var adam = AdamW(params)
    p.backward(F32.full([1], 4, device))
    with assert_raises():
        sgd.step()
    q.backward(F32.full([3], 3, device))
    sgd.b[1] = p.detach()
    adam.v[1] = p.detach()
    with assert_raises():
        sgd.step()
    with assert_raises():
        adam.step()
    sgd.b.clear()
    adam.v.clear()
    with assert_raises():
        sgd.step()
    with assert_raises():
        adam.step()
    assert_equal(adam.b1_t, Float64(1))
    assert_equal(adam.m[0].item(), Float32(0))
    assert_equal(p.item(), Float32(5))
    assert_equal(q.values(), [Float32(2), 2, 2])


def test_groups(device: Device) raises:
    # Two groups of eight then four on GPU. Cross empty segments and
    # ragged boundaries in both the second group and the short tail.
    var counts = [32, 0, 4096, 48, 16, 512, 16, 32, 16, 7, 31, 1, 0, 257, 3, 5, 9, 0, 256, 11]
    var params = [F32.full([n], 0.125, device, requires_grad=True) for n in counts]
    var opt = AdamW(params, lr=0.01, weight_decay=0.025)
    for step in range(2):
        opt.zero_grad()
        for i in range(len(params)):
            params[i].backward(F32.full([counts[i]], Float64(i + step + 1) / 8, device))
        opt.step()
    for i in range(len(params)):
        var a = Float64(i + 1) / 8
        var b = a + 0.125
        var m = (0.9 * a + b) * 0.1
        var v = (0.999 * a * a + b * b) * 0.001
        var w = 0.125 * (1 - 0.01 * 0.025) - 0.01 * a / (a + 1e-8)
        w = w * (1 - 0.01 * 0.025) - 0.01 * (m / 0.19) / (sqrt(v / 0.001999) + 1e-8)
        for pair in [(params[i].copy(), w), (opt.m[i].copy(), m), (opt.v[i].copy(), v)]:
            var actual = pair[0].values()
            assert_equal(len(actual), counts[i])
            for value in actual:
                close(Float64(value), pair[1], 2e-6)
    # Cross the same group boundaries in the independent teacher weights.
    var teacher = [F32.full([n], 1, device) for n in counts]
    update_ema(teacher, params, 0.75)
    for i in range(len(teacher)):
        var src = params[i].values()
        var dst = teacher[i].values()
        for j in range(len(dst)):
            close(Float64(dst[j]), 0.75 + 0.25 * Float64(src[j]), 1e-7)
    print("PASS grouped AdamW and EMA", device.name())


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
    # Compare a joint reduction against the host in FP64. Direct FP32
    # squares of the last two scales would overflow or underflow.
    for magnitude in [Float64(1), 1e25, 1e-25]:
        var ps = List[F32]()
        var seeds = List[F32]()
        var total = Float64(0)
        for n in [0, 3, 1023, 1024, 1025, 8197]:
            var data = [Float32(Float64(i % 11 - 6) * magnitude) for i in range(n)]
            for value in data:
                total += Float64(value) * Float64(value)
            ps.append(F32.full([n], 0, device, requires_grad=True))
            seeds.append(F32(data, [n], device))
            ps[len(ps) - 1].backward(seeds[len(seeds) - 1])
        var expected = sqrt(total)
        var norm = clip_grad_norm(ps, Float32(expected / 4))
        close(Float64(norm.item()) / expected, 1, 2e-6)
        for i in range(len(ps)):
            var clipped = ps[i].grad().values()
            var original = seeds[i].values()
            for j in range(len(clipped)):
                close((Float64(clipped[j]) - Float64(original[j]) / 4) / magnitude, 0, 4e-6)
    var empty = F32.full([0], 0, device, requires_grad=True)
    empty.backward(F32.full([0], 0, device))
    close(Float64(clip_grad_norm([empty^], 1).item()), 0)
    print("PASS global clipping", device.name())


def test_ema(device: Device) raises:
    var x = F32.full([17], 2, device, requires_grad=True)
    var y = F32.full([17], -2, device, requires_grad=True)
    var avg = F32.full([17], 6, device)
    var other = F32.full([17], 0, device)
    var source: List[F32] = [x.copy(), y.copy()]
    var target: List[F32] = [avg.copy(), other.copy()]
    update_ema(target, source, 0.75)
    assert_equal(avg.values(), List[Float32](length=17, fill=5))
    assert_equal(other.values(), List[Float32](length=17, fill=-0.5))
    x.assign(F32.full([17], 1, device))
    update_ema(target, source, 0.25)
    assert_equal(avg.values(), List[Float32](length=17, fill=2))
    assert_equal(other.values(), List[Float32](length=17, fill=-1.625))
    assert_true(not avg.requires_grad() and avg.is_leaf())
    with assert_raises():
        _ = x.grad()
    # A bad last entry must leave the entire list untouched.
    for bad in [y.copy(), x.detach(), avg.reshape([17]), F32.full([1, 17], 0, device)]:
        with assert_raises():
            update_ema([avg.copy(), bad.copy()], source, 0.5)
    with assert_raises():
        update_ema([avg.copy()], source, 0.5)
    for invalid in [-0.01, 1.01]:
        with assert_raises():
            update_ema(target, source, invalid)
    update_ema(target, source, 1)
    assert_equal(avg.values(), List[Float32](length=17, fill=2))
    update_ema(target, source, 0)
    assert_equal(avg.values(), x.values())
    assert_equal(other.values(), y.values())
    if device.is_gpu:
        with assert_raises():
            update_ema([avg.copy()], [F32.full([17], 1, Device())], 0.9)
        # A list can span streams as long as each individual pair matches.
        var cpu = Device()
        var local = F32.full([4], 0, cpu)
        update_ema(
            [avg.copy(), local.copy(), other.copy()],
            [y.copy(), F32.full([4], 8, cpu), x.copy()], 0.5,
        )
        assert_equal(local.values(), List[Float32](length=4, fill=4))
        assert_equal(avg.values(), List[Float32](length=17, fill=-0.5))
        assert_equal(other.values(), List[Float32](length=17, fill=-0.5))
    print("PASS EMA", device.name())


def main() raises:
    test_schedule()
    var device = Device()
    test_ema(device)
    test_clipping(device)
    test_updates(device)
    test_descent(device)
    test_trust(device)
    test_invalid_state(device)
    test_groups(device)
    comptime if gpu_target_available():
        var gpu = Device.gpu()
        test_ema(gpu)
        test_clipping(gpu)
        test_updates(gpu)
        test_descent(gpu)
        test_trust(gpu)
        test_invalid_state(gpu)
        test_groups(gpu)
