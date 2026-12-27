"""Compare unequal GPU shards to one joint batch with fixed and redrawn targets."""

from std.sys import argv
from std.testing import assert_equal, assert_true
from micromojo import AdamW, Device, RNG, update_ema
from micromojo.nn import smooth_l1_loss
from gradient_pair import GradientPair
from jepa import BlockMask, MaskedPrediction, PatchGrid
from ramp_common import F32


def replicas(left: F32, right: F32, reference: F32) raises:
    assert_equal(left.shape(), right.shape())
    assert_equal(left.shape(), reference.shape())
    var actual = left.values()
    assert_equal(actual, right.values())
    var expected = reference.values()
    for i in range(len(actual)):
        assert_true(
            abs(actual[i] - expected[i]) <= 2e-5 + 2e-4 * abs(expected[i]),
            String(t"{actual[i]} vs {expected[i]}"),
        )


def student(d: Device, grid: PatchGrid, first: Int, stop: Int, blocks: Int) raises -> MaskedPrediction:
    var rng = RNG(413)
    var hidden = [grid.quadrant(i) + grid.quadrant(3 - i) for i in range(first, stop)]
    var mask = BlockMask(d, grid.size(), hidden, blocks)
    return MaskedPrediction(grid, mask, 12, 32, 16, d, rng)


def check(a: Device, b: Device, method: String, blocks: Int) raises:
    var grid = PatchGrid(1, 6, 6)
    var left = student(a, grid, 0, 1, blocks)
    var right = student(b, grid, 1, 3, blocks)
    var full = student(a, grid, 0, 3, blocks)
    var ta = left.encoder.frozen()
    var tb = right.encoder.frozen()
    var ref_teacher = full.encoder.frozen()
    var oa = AdamW(left.parameters(), lr=1e-4)
    var ob = AdamW(right.parameters(), lr=1e-4)
    var opt = AdamW(full.parameters(), lr=1e-4)
    var pair = GradientPair(oa.params, ob.params, method=method)
    var rng = RNG(301)
    var draws = RNG(511)
    var joint = RNG(511)
    for step in range(4):
        if step >= 2:
            # Consuming one stream in shard order must draw the same
            # rectangles as a single call for all three images.
            var height = grid.rows // blocks
            left.mask.resample_tubes(grid, height, draws)
            right.mask.resample_tubes(grid, height, draws)
            full.mask.resample_tubes(grid, height, joint)
            assert_equal(draws.state, joint.state)
            var ids = left.mask.target_pos.values()
            ids.extend(right.mask.target_pos.values())
            assert_equal(ids, full.mask.target_pos.values())
        var x = rng.uniform([3, grid.size(), 12], -1, 1, a, requires_grad=False)
        var xa = x.narrow(0, 0, 1)
        var xb = x.narrow(0, 1, 2).to(b)
        oa.zero_grad()
        ob.zero_grad()
        opt.zero_grad()
        var la = smooth_l1_loss(left(xa), ta.targets(xa, left.mask))
        var lb = smooth_l1_loss(right(xb), tb.targets(xb, right.mask))
        la.backward()
        lb.backward()
        # Each image has the same number of targets. Weight local means
        # by the actual batch lengths, including the short shard.
        pair.average(1, 2)
        var loss = smooth_l1_loss(full.predict(x, full=True), ref_teacher.targets(x, full.mask, full=True))
        loss.backward()
        assert_true(abs((la.item() + 2 * lb.item()) / 3 - loss.item()) < 2e-6)
        for i in range(len(opt.params)):
            replicas(oa.params[i].grad(), ob.params[i].grad(), opt.params[i].grad())
        oa.step()
        ob.step()
        opt.step()
        update_ema(ta.parameters(), left.encoder.parameters(), 0.9)
        update_ema(tb.parameters(), right.encoder.parameters(), 0.9)
        update_ema(ref_teacher.parameters(), full.encoder.parameters(), 0.9)
        for i in range(len(opt.params)):
            replicas(oa.params[i], ob.params[i], opt.params[i])
            replicas(oa.m[i], ob.m[i], opt.m[i])
            replicas(oa.v[i], ob.v[i], opt.v[i])
        var frozen = ref_teacher.parameters()
        var u = ta.parameters()
        var v = tb.parameters()
        for i in range(len(frozen)):
            replicas(u[i], v[i], frozen[i])
    print("JEPA 1+2 samples PASS, blocks", blocks, "peer", pair.uses_peer(), "bytes per reduction", pair.transfer_bytes())


def main() raises:
    var args = argv()
    var method = String(args[1]) if len(args) > 1 else "auto"
    var a = Device.gpu(0, cache_bytes=16 << 20)
    var b = Device.gpu(1, cache_bytes=16 << 20)
    # Two quadrants, then one independent target per row of each
    # quadrant. The latter shares projections on both unequal shards.
    for blocks in [2, 6]:
        check(a, b, method, blocks)
