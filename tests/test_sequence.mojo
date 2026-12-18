"""Check Mamba's convolution and affine scan against token equations."""

from micromojo import gpu_target_available
from std.testing import assert_equal, assert_true, assert_raises
from micromojo import Device, RNG
from micromojo.nn import silu
from ramp_common import F32, WIDTH
from ramp_scan import selective_scan
from ramp_sequence import Mamba, affine_scan, causal_depthwise3, compose_affine, unrolled_scan


def close(actual: F32, expected: F32, tolerance: Float32 = 2e-6) raises:
    assert_equal(actual.shape(), expected.shape())
    var a = actual.values()
    var b = expected.values()
    for i in range(len(a)):
        assert_true(abs(a[i] - b[i]) < tolerance * (1 + abs(b[i])), String(t"{a[i]} vs {b[i]}"))


def check_affine(device: Device) raises:
    var one = F32.full([1], 1, device)
    var zero = F32.full([1], 0, device)
    var a = one * 2
    var b = one * 3
    var left = compose_affine(one, zero, a, b)
    var right = compose_affine(a, b, one, zero)
    close(left[0], a)
    close(left[1], b)
    close(right[0], a)
    close(right[1], b)
    var ordered = compose_affine(a, b, one * 5, one * 7)
    close(ordered[0], one * 10)
    close(ordered[1], one * 22)

    var rng = RNG(87)
    for length in [1, 5, 19]:
        var decay = rng.uniform([2, length, 3], 0.25, 0.95, device)
        var injection = rng.uniform(decay.shape(), -1, 1, device)
        var actual = affine_scan(decay, injection)
        var fused = selective_scan(decay, injection)
        close(fused, actual)
        var scale = F32.full([2, 3], 1, device)
        var shift = F32.full([2, 3], 0, device)
        for t in range(length):
            var pair = compose_affine(scale, shift, decay.select(1, t), injection.select(1, t))
            scale = pair[0].copy()
            shift = pair[1].copy()
            close(actual.select(1, t), shift)
        # A loss at one position must give zero gradients to all future inputs.
        var position = length // 2
        actual.select(1, position).sum().backward()
        var adjoint = F32.full([2, 3], 0, device)
        for t in reversed(range(length)):
            if t == position:
                adjoint = adjoint + 1
            close(injection.grad().select(1, t), adjoint)
            adjoint = adjoint * decay.detach().select(1, t)

    for length in [16, 17, 32, 33, 1025]:
        var a_seq = rng.uniform([2, length, 8, 3], 0.25, 0.95, device)
        var b_seq = rng.uniform(a_seq.shape(), -1, 1, device)
        var seed = rng.uniform(a_seq.shape(), -1, 1, device, requires_grad=False)
        var parallel = affine_scan(a_seq, b_seq)
        var serial = unrolled_scan(a_seq, b_seq)
        close(parallel, serial)
        (serial * seed).sum().backward()
        var da = a_seq.grad()
        var db = b_seq.grad()
        a_seq.zero_grad()
        b_seq.zero_grad()
        (parallel * seed).sum().backward()
        close(a_seq.grad(), da)
        close(b_seq.grad(), db)
        a_seq.zero_grad()
        b_seq.zero_grad()
        var states = selective_scan(a_seq, b_seq)
        close(states, serial)
        states.backward(seed)
        close(a_seq.grad(), da)
        close(b_seq.grad(), db)

    # A vector spanning a batch boundary takes the scalar path.
    for width in [1, 3, 7, 17]:
        var x = rng.uniform([5, 23, width], -0.5, 0.5, device)
        var dy = rng.uniform(x.shape(), -1, 1, device, requires_grad=False)
        unrolled_scan(x, x).backward(dy)
        var grad = x.grad()
        x.zero_grad()
        selective_scan(x, x).backward(dy)
        close(x.grad(), grad)
        with device.no_grad():
            assert_true(not selective_scan(x, x).requires_grad())
    with assert_raises():
        _ = selective_scan(one, one)
    with assert_raises():
        _ = selective_scan(one.reshape([1, 1]), F32.full([1, 2], 0, device))
    print("Affine scan PASS", device.name())


def check_mamba(device: Device) raises:
    var rng = RNG(88)
    var model = Mamba(device, rng)
    var length = 257
    var x = rng.uniform([2, length, WIDTH], -0.5, 0.5, device)
    var seed = rng.uniform(x.shape(), -1, 1, device, requires_grad=False)
    var rows = x.reshape([-1, WIDTH])
    var u = model.input(rows).reshape(x.shape())
    var z = model.gate(rows).reshape(x.shape())
    var convolved = silu(causal_depthwise3(u, model.conv, model.bias))
    var terms = model.scan.terms(convolved.reshape([-1, WIDTH]))
    var states = unrolled_scan(
        terms[0].reshape([2, length, WIDTH, 3]), terms[1].reshape([2, length, WIDTH, 3])
    )
    var scanned = (states * terms[2].reshape([2, length, 1, 3])).sum(-1) + convolved * model.scan.skip
    var serial = x + model.output((scanned * silu(z)).reshape([-1, WIDTH])).reshape(x.shape())
    var parallel = model(x)
    close(parallel, serial)
    var inputs = model.parameters()
    inputs.append(x.copy())
    (serial * seed).sum().backward()
    var gradients = [p.grad() for p in inputs]
    for p in inputs:
        p.zero_grad()
    (parallel * seed).sum().backward()
    for i in range(len(inputs)):
        close(inputs[i].grad(), gradients[i], 5e-5)
    print("Mamba input and parameter gradients PASS", device.name())


def check(device: Device) raises:
    check_affine(device)
    check_mamba(device)
    var rng = RNG(86)
    for length in [1, 2, 3, 7]:
        var x = rng.uniform([2, length, 4], -1, 1, device)
        var weights = [rng.uniform([4], -1, 1, device) for _ in range(3)]
        var bias = rng.uniform([4], -1, 1, device)
        var seed = rng.uniform(x.shape(), -1, 1, device, requires_grad=False)
        var actual = causal_depthwise3(x, weights, bias)
        var rows = List[F32]()
        for t in range(length):
            var y = bias.expand([2, 4])
            for lag in range(min(t + 1, 3)):
                y = y + x.select(1, t - lag) * weights[lag]
            rows.append(y^)
        var expected = F32.stack(rows, 1)
        close(actual, expected)

        (actual * seed).sum().backward()
        var dx = x.grad()
        var db = bias.grad()
        var dw = [w.grad() for w in weights]
        x.zero_grad()
        bias.zero_grad()
        for w in weights:
            w.zero_grad()
        (expected * seed).sum().backward()
        close(dx, x.grad())
        close(db, bias.grad())
        for lag in range(3):
            if lag < length:
                close(dw[lag], weights[lag].grad())
            else:
                close(dw[lag], F32.full([4], 0, device))
    print("Causal depthwise convolution PASS", device.name())


def main() raises:
    check(Device())
    comptime if gpu_target_available():
        check(Device.gpu())
