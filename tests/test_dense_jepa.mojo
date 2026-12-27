"""Dense context weighting, multi-level supervision and no leakage."""

from std.math import sqrt
from std.testing import assert_equal, assert_raises, assert_true
from micromojo import AdamW, Device, RNG, gpu_target_available, update_ema
from dense_jepa import DenseVideo
from jepa import PatchGrid
from ramp_common import F32


def distances(grid: PatchGrid, hidden: List[List[Int]], d: Device) raises:
    var rng = RNG(197)
    var model = DenseVideo(grid, hidden, 3, 8, 8, d, rng)
    var weights = model.weights.values()
    var plane = grid.rows * grid.cols
    var i = 0
    for row in hidden:
        for x in range(grid.size()):
            var closest = Int.max
            for y in row:
                var dt = x // plane - y // plane
                var dr = x % plane // grid.cols - y % plane // grid.cols
                var dc = x % grid.cols - y % grid.cols
                closest = min(closest, dt * dt + dr * dr + dc * dc)
            if closest:
                var expected = 1 / sqrt(sqrt(Float64(closest)))
                assert_true(abs(Float64(weights[i]) - expected) < 1e-7)
                i += 1
    assert_equal(i, len(weights))


def objective(d: Device) raises:
    var rng = RNG(733)
    var model = DenseVideo(PatchGrid(1, 1, 6), [[2, 0], [1, 4]], 3, 8, 8, d, rng)
    var data = [Float32(i % 7 - 3) for i in range(36)]
    var pred = F32(data, [2, 6, 3], d, requires_grad=True)
    var target = F32.full(pred.shape(), 1, d)
    var actual = model.terms(pred, target)
    actual.backward(F32([-2, 0.25], [2], d))
    var grad = pred.grad().values()
    var totals = List[Float64](length=2, fill=0)
    # Visible rows in sample 0 are 1, 3, 4, 5. All of sample 1's
    # context rows are adjacent to a masked row.
    var distance = [1, 1, 2, 3, 1, 1]
    for i in range(len(data)):
        var j = i // 3 % 6
        var context = j < 4
        var weight = 1 / sqrt(Float64(distance[j])) if i < 18 else Float64(1)
        var scale = weight / Float64(24 if context else 12)
        var error = Float64(data[i]) - 1
        totals[Int(context)] += abs(error) * scale
        var sign = 1 if error > 0 else (-1 if error < 0 else 0)
        var adjoint = scale * Float64(sign) * Float64(0.25 if context else -2.0)
        assert_true(abs(Float64(grad[i]) - adjoint) < 1e-7)
    for i in range(2):
        assert_true(abs(Float64(actual.values()[i]) - totals[i]) < 1e-6)


def levels(d: Device) raises:
    var rng = RNG(19)
    var other = RNG(19)
    var grid = PatchGrid(2, 2, 3)
    var hidden: List[List[Int]] = [[9, 5, 2], [6, 7, 0]]
    var model = DenseVideo(grid, hidden, 3, 8, 8, d, rng, depth=4, multi=True)
    var last = DenseVideo(grid, hidden, 3, 8, 8, d, other, depth=4)
    var x = rng.uniform([2, 12, 3], -1, 1, d)
    var y = model.targets(x)
    assert_true(not y.requires_grad())
    assert_equal(y.shape(), [2, 12, 32])
    assert_equal(y.narrow(2, 24, 8).values(), last.targets(x).values())
    var first = model.teacher.stem(x)
    assert_equal(y.narrow(1, 9, 3).narrow(2, 0, 8).values(), model.mask.select(first).values())
    var changed = x.values()
    changed[9 * 3] += 5
    var perturb = F32(changed, x.shape(), d)
    assert_equal(model.predict(perturb).values(), model.predict(x).values())
    assert_true(model.targets(perturb).values() != y.values())
    var opt = AdamW(model.parameters())
    model(x).backward(F32([1, 0.2], [2], d))
    assert_equal(model.mask.select(x.grad()).square().sum().item(), Float32(0))
    assert_true(model.mask.select(x.grad(), visible=True).square().sum().item() > 0)
    opt.step()
    assert_equal(model.targets(x).values(), y.values())
    update_ema(model.teacher.parameters(), model.encoder.parameters(), 0.95)
    assert_true(model.targets(x).values() != y.values())
    with assert_raises():
        _ = DenseVideo(grid, hidden, 3, 8, 8, d, rng, depth=0)


def check(d: Device) raises:
    distances(PatchGrid(3, 4, 5), [[0, 18, 55, 47], [58, 7, 10, 31]], d)
    distances(PatchGrid(11, 1, 1), [[10], [4]], d)
    distances(PatchGrid(1, 3, 7), [[12, 13, 14], [0, 1, 2]], d)
    objective(d)
    levels(d)
    print("Dense video distances, objectives and multi-level gradients PASS", d.name())


def main() raises:
    check(Device())
    comptime if gpu_target_available():
        check(Device.gpu())
