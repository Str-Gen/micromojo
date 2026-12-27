"""Scalar Gaussian characteristic functions and gradients on both sides of zero."""

from std.math import cos, exp, sin
from std.testing import assert_equal, assert_raises, assert_true
from micromojo import Device, RNG, gpu_target_available
from fourier import fourier_mean
from jepa import PatchGrid
from lejepa import LeJEPA, SIGReg
from ramp_common import F32


def check_moments(d: Device) raises:
    """Vary the seed of each real and imaginary component independently."""
    var rng = RNG(157)
    var freq = F32([-2.125, -0.5, 0, 0.125, 3], [5], d)
    var t = freq.values()
    for n, width in [(1, 1), (7, 13), (64, 32), (259, 17), (513, 3)]:
        var data = rng.uniform([2, n, width], -4, 4, d)
        var result = fourier_mean(data, freq)
        var shape: List[Int] = [2, 2, width, len(t)]
        assert_equal(result.shape(), shape)
        var seed = rng.uniform(result.shape(), -1, 1, d, requires_grad=False)
        result.backward(seed)
        var x, g = data.values(), seed.values()
        var values, dx = result.values(), data.grad().values()
        var half = len(values) // 2
        var grad = List[Float64](length=len(x), fill=0)
        for i in range(half):
            var group, k = divmod(i, len(t))
            var view, channel = divmod(group, width)
            var real, imag = Float64(0), Float64(0)
            for j in range(n):
                var p = (view * n + j) * width + channel
                var angle = Float64(t[k]) * Float64(x[p])
                real += cos(angle)
                imag += sin(angle)
                grad[p] += Float64(t[k]) * (Float64(g[i + half]) * cos(angle) - Float64(g[i]) * sin(angle))
            assert_true(abs(Float64(values[i]) - real / Float64(n)) < 3e-6)
            assert_true(abs(Float64(values[i + half]) - imag / Float64(n)) < 3e-6)
        for i in range(len(x)):
            assert_true(abs(Float64(dx[i]) - grad[i] / Float64(n)) < 3e-6)
        with d.no_grad():
            assert_true(not fourier_mean(data, freq).requires_grad())
    with assert_raises():
        _ = fourier_mean(F32.full([2, 0, 3], 0, d), freq)
    with assert_raises():
        _ = fourier_mean(F32.full([2, 3], 0, d), freq)
    with assert_raises():
        _ = fourier_mean(F32.full([2, 1, 3], 0, d), F32.full([1], 0, d, requires_grad=True))


def quadrature(z: F32, sketch: SIGReg) raises:
    var s = z.shape()
    var views, batch, width = s[0], s[1], s[2]
    var count = sketch.directions.shape()[1]
    var a = sketch.directions.values()
    var x = z.values()
    var value: Float64 = 0
    var grad = List[Float64](length=len(x), fill=0)
    for v in range(views):
        for j in range(count):
            var scores = List[Float64](length=batch, fill=0)
            for i in range(batch):
                for f in range(width):
                    scores[i] += Float64(a[f * count + j]) * Float64(x[(v * batch + i) * width + f])
            # Independently integrate the full interval [-3, 3].
            for k in range(-16, 17):
                var t = Float64(k) * 3 / 16
                var phi = exp(-t * t / 2)
                var w = 3.0 / 16 * phi / Float64(views * count)
                if abs(k) == 16:
                    w /= 2
                var real, imag = -phi, Float64(0)
                for u in scores:
                    real += cos(t * u) / Float64(batch)
                    imag += sin(t * u) / Float64(batch)
                value += Float64(batch) * w * (real * real + imag * imag)
                for i in range(batch):
                    var phase = t * scores[i]
                    var adjoint = 2 * t * w * (imag * cos(phase) - real * sin(phase))
                    for f in range(width):
                        grad[(v * batch + i) * width + f] += adjoint * Float64(a[f * count + j])
    var loss = sketch(z)
    assert_true(abs(Float64(loss.item()) - value) < 3e-6)
    loss.backward()
    var actual = z.grad().values()
    for i in range(len(x)):
        assert_true(abs(Float64(actual[i]) - grad[i]) < 3e-6)


def check(d: Device) raises:
    check_moments(d)
    var rng = RNG(981)
    var reg = SIGReg(5, 7, d, rng)
    assert_true(not reg.directions.requires_grad())
    var initial = reg.directions.values()
    quadrature(rng.uniform([3, 4, 5], -2, 2, d), reg)
    var collapsed = F32.full([2, 3, 5], 0, d, requires_grad=True)
    quadrature(collapsed, reg)
    assert_true(reg(collapsed).item() > 0)
    assert_equal(collapsed.grad().square().sum().item(), Float32(0))
    assert_equal(initial, reg.directions.values())
    var handle = reg.directions.copy()
    reg.resample(rng)
    assert_true(handle.is_same(reg.directions))
    assert_true(initial != handle.values())
    for norm in handle.square().sum(0).values():
        assert_true(abs(norm - 1) < 1e-6)
    with assert_raises():
        _ = SIGReg(5, 0, d, rng)
    with assert_raises():
        _ = reg(F32.full([3, 5], 0, d))
    with assert_raises():
        _ = reg(F32.full([2, 0, 5], 0, d))
    with assert_raises():
        _ = reg(F32.full([2, 3, 4], 0, d))
    var model = LeJEPA(PatchGrid(1, 2, 2), 3, 8, 5, 7, d, rng)
    var views = rng.uniform([2, 4, 4, 3], -1, 1, d)
    var first = views.select(0, 0)
    var same = model(F32.stack([first.copy(), first.copy()]))
    assert_equal(same.select(0, 0).item(), Float32(0))
    var terms = model(views)
    assert_true(terms.select(0, 0).item() > 0)
    terms.backward(F32([0.95, 0.05], [2], d))
    for i in range(2):
        assert_true(views.grad().select(0, i).square().sum().item() > 0)
    with assert_raises():
        _ = model(views.narrow(0, 0, 1))
    print("LeJEPA quadrature, gradients, views and resampling PASS", d.name())


def main() raises:
    check(Device())
    comptime if gpu_target_available():
        check(Device.gpu())
