"""Scalar Gaussian characteristic functions and gradients on both sides of zero."""

from std.math import cos, exp, sin
from std.testing import assert_equal, assert_raises, assert_true
from micromojo import Device, RNG, gpu_target_available
from micromojo.nn import gelu
from fourier import fourier_mean
from jepa import PatchGrid
from lejepa import LeJEPA, SIGReg, consistency, local_crops
from ramp_common import F32


def check_moments(d: Device) raises:
    """Vary the seed of each real and imaginary component independently."""
    # Resolve the phase error before averaging, including both endpoints
    # of the low-angle interval and the sign change at zero.
    var angles = [Float32(i - 256) / 256 for i in range(513)]
    var samples = F32(angles, [1, 1, len(angles)], d, requires_grad=True)
    var unit = fourier_mean(samples, F32([1], [1], d))
    var phases = unit.values()
    unit.sum().backward()
    var slopes = samples.grad().values()
    for i in range(len(angles)):
        var ca, sa = cos(Float64(angles[i])), sin(Float64(angles[i]))
        assert_true(abs(Float64(phases[i]) - ca) < 2e-7)
        assert_true(abs(Float64(phases[i + len(angles)]) - sa) < 2e-7)
        assert_true(abs(Float64(slopes[i]) - (ca - sa)) < 3e-7)

    var rng = RNG(157)
    var freq = F32([-2.125, -0.5, 0, 0.125, 3], [5], d)
    var t = freq.values()
    for n, width in [
        (1, 1), (7, 13), (64, 32), (127, 5), (128, 5), (259, 17),
        (513, 3), (1024, 1), (2049, 7), (4097, 3),
    ]:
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
            # The full batch and both shards use 64-sample ranges.
            if d.is_gpu and n == 1024:
                var a = fourier_mean(data.narrow(1, 0, n // 2), freq)
                var b = fourier_mean(data.narrow(1, n // 2, n // 2), freq)
                assert_equal(((a + b) * 0.5).values(), values)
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


def check_crops(d: Device) raises:
    """Compare resolution groups to one encoder and projector call per view."""
    var pixels = F32([Float32(i) for i in range(32)], [1, 4, 8, 1], d)
    var tiles = local_crops(pixels, 2)
    assert_equal(tiles.shape(), [6, 1, 2, 4])
    assert_equal(tiles.select(0, 4).values(), [Float32(i) for i in [18, 19, 26, 27, 20, 21, 28, 29]])
    with assert_raises():
        _ = local_crops(pixels.narrow(2, 0, 6), 2)
    var rng = RNG(712)
    var net = LeJEPA(PatchGrid(1, 2, 3), 5, 12, 7, 11, d, rng)
    var global_views = rng.uniform([2, 3, 6, 5], -1, 1, d)
    var local = rng.uniform([6, 3, 2, 5], -0.5, 1.5, d)
    var positions = PatchGrid(1, 1, 2).positions(12, d)
    var seed = F32([0.95, 0.05], [2], d)
    var joined = net.project_crops(global_views, local, positions)
    var terms = net.loss(joined, 2)
    terms.backward(seed)
    var leaves = net.parameters() + [global_views.copy(), local.copy()]
    var gradients = [p.grad() for p in leaves]
    for p in leaves:
        p.zero_grad()

    var rows = List[F32]()
    var encoder = net.encoder.copy()
    for i in range(8):
        if i == 2:
            encoder.position = positions.copy()
        var view = global_views.select(0, i) if i < 2 else local.select(0, i - 2)
        var pooled = encoder(view).mean(1)
        rows.append(net.down(gelu(net.up(pooled))))
    var z = F32.stack(rows)
    var center = (rows[0] + rows[1]) * 0.5
    var align = (z - center).square().mean()
    assert_true(abs(align.item() - consistency(z).item()) > 1e-6)
    var expected = F32.stack([align^, net.regularizer(z)])
    expected.backward(seed)

    def close(a: F32, b: F32) raises:
        assert_equal(a.shape(), b.shape())
        var x, y = a.values(), b.values()
        for i in range(len(x)):
            assert_true(abs(x[i] - y[i]) <= 2e-5 + 2e-4 * abs(y[i]))

    close(joined, z)
    close(terms, expected)
    for i in range(len(gradients)):
        close(gradients[i], leaves[i].grad())
    with assert_raises():
        _ = net.project_crops(global_views, local.narrow(1, 0, 2), positions)
    with assert_raises():
        _ = net.project_crops(global_views, local, net.encoder.position)
    with assert_raises():
        _ = net.project_crops(global_views, local, F32.full([2, 12], 0, d, requires_grad=True))
    with assert_raises():
        _ = consistency(joined, 9)


def check(d: Device) raises:
    check_moments(d)
    check_crops(d)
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
