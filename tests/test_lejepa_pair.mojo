"""Compare unequal-shard LeJEPA terms and feature VJPs against a joint batch."""

from std.sys import argv
from std.testing import assert_equal, assert_raises, assert_true
from flywheel import DeviceLink, LinkMethod
from micromojo import Device, RNG
from lejepa import SIGReg, consistency
from sketch_pair import SketchShard, exchange, resample
from ramp_common import F32


def check(a: Device, b: Device, mut link: DeviceLink[.float32], moments: Bool) raises:
    comptime views = 3
    var rng = RNG(38)
    var combined = SIGReg(5, 11, a, rng)
    var left = SketchShard(SIGReg(5, 11, a, rng), 2, 3, first=True, moments=moments, views=views)
    var right = SketchShard(SIGReg(5, 11, b, rng), 3, 2, first=False, moments=moments, views=views)
    var draws = RNG(191)
    var reference = RNG(191)
    var previous = left.sketch.directions.values()
    with assert_raises():
        left.backward()
    with assert_raises():
        exchange(link, left, right)
    with assert_raises():
        left.prepare(F32.full([views, 2, 5], 0, a))
    with assert_raises():
        left.prepare(F32.full([views, 3, 5], 0, a, requires_grad=True))
    for _ in range(2):
        combined.resample(reference)
        resample(left, right, draws)
        assert_equal(draws.state, reference.state)
        var directions = combined.directions.values()
        assert_equal(directions, left.sketch.directions.values())
        assert_equal(directions, right.sketch.directions.values())
        assert_true(directions != previous)
        previous = directions^
        # Separate the distributions so locally squared errors are detectably wrong.
        var u = rng.uniform([views, 2, 5], -1.5, 0, a)
        var v = rng.uniform([views, 3, 5], 0.5, 2, b)
        var joined = F32.cat([u.detach(), v.detach().to(a)], axis=1)
        var z = F32(joined.values(), joined.shape(), a, requires_grad=True)
        var full = F32.stack([consistency(z), combined(z)])
        full.backward(F32([0.95, 0.05], [2], a))
        var local = (left.sketch(u.detach()).item() * 2 + right.sketch(v.detach()).item() * 3) / 5
        var expected = full.values()
        assert_true(abs(local - expected[1]) > 1e-3)
        left.prepare(u)
        right.prepare(v)
        with assert_raises():
            exchange(link, right, left)
        exchange(link, left, right)
        left.backward()
        right.backward()
        var x = left.terms().values()
        var y = right.terms().values()
        assert_true(abs((2 * x[0] + 3 * y[0]) / 5 - expected[0]) < 2e-6)
        assert_equal(x[1], y[1])
        assert_true(abs(x[1] - expected[1]) < 2e-6)
        var actual = F32.cat([u.grad() * 0.4, v.grad().to(a) * 0.6], axis=1).values()
        var grad = z.grad().values()
        assert_equal(len(actual), len(grad))
        for i in range(len(grad)):
            assert_true(abs(actual[i] - grad[i]) < 2e-6)


def main() raises:
    var args = argv()
    var method = String(args[1]) if len(args) > 1 else "auto"
    var a = Device.gpu(0)
    var b = Device.gpu(1)
    var link = DeviceLink[.float32](a.gpu_context(), b.gpu_context(), method=LinkMethod.parse(method))
    check(a, b, link, False)
    check(a, b, link, True)
    print("LeJEPA 2+3 samples, features and moments PASS, peer", link.uses_peer())
