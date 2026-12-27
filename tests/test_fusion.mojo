"""A new composite scalar expression, its seeded VJP and graph ownership."""

from std.math import cos, exp, log1p, sin, tanh
from micromojo import gpu_target_available
from std.testing import assert_equal, assert_raises, assert_true
from micromojo import Device, Dual, Tensor, fused
from micromojo.nn import silu, swiglu

comptime F = Tensor[.float32]


def gate[dt: DType, w: Int](x: Dual[dt, w]) -> Dual[dt, w]:
    return (x * x + 1.5).tanh() * x.sigmoid() * x.softplus()


def wave[dt: DType, w: Int](x: Dual[dt, w]) -> Dual[dt, w]:
    return (x * 2).sin() * (x * 2).cos()


def periodic(device: Device) raises:
    var values = [Float32(i - 19) * 0.125 for i in range(39)]
    var x = F(values.copy(), [39], device, requires_grad=True)
    var y = fused[wave](x)
    y.backward(x.detach())
    var outputs = y.values()
    var grads = x.grad().values()
    for i in range(len(values)):
        var u = Float64(values[i])
        assert_true(abs(Float64(outputs[i]) - sin(4 * u) / 2) < 2e-6)
        assert_true(abs(Float64(grads[i]) - 2 * u * cos(4 * u)) < 3e-6)


def reference(x: Float64) -> Float64:
    return tanh(x * x + 1.5) * log1p(exp(x)) / (1 + exp(-x))


def product[dt: DType, w: Int](x: Dual[dt, w], y: Dual[dt, w]) -> Dual[dt, w]:
    return (x * y + x).tanh() * y


def compare(a: F, b: F) raises:
    assert_true((a - b).square().max().item() < 4e-10)


def binary(device: Device) raises:
    var u = F([Float32(i - 18) / 8 for i in range(37)], [37], device, requires_grad=True)
    var v = F([Float32(i % 7 - 3) for i in range(37)], [37], device, requires_grad=True)
    var seed = (u.detach() * 0.25 + 0.5)
    for case_id in range(4):
        var a = u.detach() if case_id == 1 else u.copy()
        var b = v.detach() if case_id == 2 else u.copy() if case_id == 3 else v.copy()
        for gate_case in [True, False]:
            var actual = swiglu(a, b) if gate_case else fused[product](a, b)
            var expected = a * silu(b) if gate_case else (a * b + a).tanh() * b
            compare(actual, expected)
            u.zero_grad()
            v.zero_grad()
            expected.backward(seed)
            var da = a.grad() if a.requires_grad() else seed.copy()
            var db = b.grad() if b.requires_grad() else seed.copy()
            u.zero_grad()
            v.zero_grad()
            actual.backward(seed)
            if a.requires_grad():
                compare(a.grad(), da)
            if b.requires_grad():
                compare(b.grad(), db)
    with assert_raises():
        _ = fused[product](u, v.narrow(0, 0, 1))


def reduced(device: Device) raises:
    for n in [1, 37, 1025, 4097, 65533]:
        var a = F([Float32(i % 23 - 11) / 8 for i in range(n)], [n, 1], device, requires_grad=True)
        var b = F([Float32(i % 17 - 8) / 8 for i in range(n)], [n, 1], device, requires_grad=True)
        for unary in [True, False]:
            var actual = fused[gate, mean=True](a) if unary else fused[product, mean=True](a, b)
            var expected = fused[gate](a).mean() if unary else fused[product](a, b).mean()
            assert_equal(actual.ndim(), 0)
            compare(actual, expected)
            var seed = F.full([], -Float64(n) * 0.75, device)
            a.zero_grad()
            b.zero_grad()
            expected.backward(seed)
            var da = a.grad()
            var db = b.grad() if not unary else seed.copy()
            a.zero_grad()
            b.zero_grad()
            actual.backward(seed)
            compare(a.grad(), da)
            if not unary:
                compare(b.grad(), db)
    with assert_raises():
        _ = fused[gate, mean=True](F.full([0], 0, device))


def biased(device: Device) raises:
    for cols in [1, 3, 17, 63, 65, 128, 513]:
        for frozen in range(3):
            var x = F([Float32(i % 23 - 11) / 8 for i in range(6 * cols)], [2, 3, cols],
                      device, requires_grad=frozen != 1)
            var b = F([Float32(i % 11 - 5) / 8 for i in range(cols)], [cols],
                      device, requires_grad=frozen != 2)
            var dy = x.detach() * 0.3 - 0.2
            var summed = [Float32(i % 23 - 11 + i % cols % 11 - 5) / 8 for i in range(6 * cols)]
            assert_equal((x + b).values(), summed)
            var actual = fused[gate](x, bias=b.copy())
            var expected = fused[gate](x + b)
            compare(actual, expected)
            expected.backward(dy)
            var dx = x.grad() if x.requires_grad() else dy.copy()
            var db = b.grad() if b.requires_grad() else dy.copy()
            x.zero_grad()
            b.zero_grad()
            actual.backward(dy)
            if x.requires_grad():
                compare(x.grad(), dx)
            if b.requires_grad():
                compare(b.grad(), db)
            compare(fused[gate, mean=True](x, bias=b.copy()), expected.mean())
    var u = F.full([128], 0.25, device, requires_grad=True)
    fused[gate](u, bias=u.copy()).sum().backward()
    var du = u.grad()
    u.zero_grad()
    fused[gate](u + u).sum().backward()
    compare(du, u.grad())
    with assert_raises():
        _ = fused[gate](u, bias=u.reshape([1, 128]))


def identity_vjp(y: F, seed: F, inputs: List[F]) raises -> List[Optional[F]]:
    return [seed.copy()]


def bad_shape(y: F, seed: F, inputs: List[F]) raises -> List[Optional[F]]:
    return [seed.sum()]


def bad_cycle(y: F, seed: F, inputs: List[F]) raises -> List[Optional[F]]:
    return [y.copy()]


def saved_vjp(y: F, seed: F, inputs: List[F]) raises -> List[Optional[F]]:
    # d(x * c)/dx for a unit seed, with a frozen c.
    return [inputs[1].copy(), None]


def isolation(device: Device) raises:
    var a = F.full([2], 2, device, requires_grad=True)
    var b = F.full([2], 3, device, requires_grad=True)
    var zero = F.full([2], 0, device)
    (a.reshape([1, 2]) + b.reshape([1, 2])).square().sum().backward()
    a.grad().assign(zero)
    assert_equal(b.grad().values(), [10.0, 10.0])
    a.zero_grad()
    var c = F.full([2], 7, device)
    (a * c).with_vjp([a.copy(), c.copy()], saved_vjp).sum().backward()
    a.grad().assign(zero)
    assert_equal(c.values(), [7.0, 7.0])


def custom(device: Device) raises:
    var x = F([1, 2], [2], device, requires_grad=True)
    var y = x.square()
    var seed = F([0.75, -1.5], [2], device)
    # Replacing the derivative must leave the original graph intact.
    var attached = y.with_vjp([x.copy()], identity_vjp)
    attached.backward(seed)
    assert_equal(x.grad().values(), seed.values())
    x.zero_grad()
    y.backward(seed)
    assert_equal(x.grad().values(), [1.5, -6.0])
    with assert_raises():
        y.with_vjp([x.copy(), x.copy()], identity_vjp).backward(seed)
    with assert_raises():
        y.with_vjp([x.copy()], bad_shape).backward(seed)
    with assert_raises():
        y.with_vjp([x.copy()], bad_cycle).backward(seed)
    assert_equal(x.grad().values(), [1.5, -6.0])
    with device.no_grad():
        assert_true(not y.with_vjp([x.copy()], identity_vjp).requires_grad())
    if device.is_gpu:
        with assert_raises():
            _ = y.with_vjp([x.to(Device())], identity_vjp)


def check(device: Device) raises:
    isolation(device)
    # Drop a temporary device with a populated cache. Memcheck catches
    # a context released before the buffers that enqueue frees on it.
    isolation(Device(gpu=device.is_gpu, cache_bytes=1 << 20))
    custom(device)
    binary(device)
    periodic(device)
    reduced(device)
    biased(device)
    var values = [Float32(i - 9) * 0.3 for i in range(19)]
    var weights = [Float32(i % 5 - 2) * 0.7 for i in range(19)]
    var x = F(values, [19], device, requires_grad=True)
    var seed = F(weights, [19], device)
    var z = fused[gate](x)
    var inference = fused[gate](x.detach())
    assert_true(not inference.requires_grad() and len(inference.node[].parents) == 0)
    assert_equal(len(z.node[].parents), 1)
    var result = z.values()
    assert_equal(inference.values(), result)
    var y = z * z + z + x
    with assert_raises():
        y.backward()
    with assert_raises():
        y.backward(seed.reshape([1, 19]))
    y.backward(seed)
    var first = x.grad().values()
    y.backward(seed)
    var second = x.grad().values()
    for i in range(19):
        var v = Float64(values[i])
        var f = reference(v)
        var slope = (reference(v + 1e-5) - reference(v - 1e-5)) / 2e-5
        var expected = Float64(weights[i]) * (1 + (2 * f + 1) * slope)
        assert_true(abs(Float64(result[i]) - f) <= 2e-5)
        assert_true(abs(Float64(first[i]) - expected) <= 2e-5 + 2e-4 * abs(expected))
        assert_true(abs(second[i] - 2 * first[i]) < 2e-5)
    x.zero_grad()
    var other = F.full([19], 1, device, requires_grad=True)
    (x + other).backward(seed)
    x.grad().assign(F.full([19], 0, device))
    assert_equal(other.grad().values(), weights)
    assert_equal(seed.values(), weights)
    x.zero_grad()
    x.backward(seed)
    x.backward(seed)
    assert_equal(x.grad().values(), (seed * 2).values())
    print("fusion PASS", device.name())


def main() raises:
    check(Device())
    comptime if gpu_target_available():
        check(Device.gpu())
