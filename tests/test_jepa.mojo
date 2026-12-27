"""Check patch order, masking, stop-gradient and final-layer query selection."""

from std.testing import assert_equal, assert_raises, assert_true
from micromojo import AdamW, Device, RNG, gpu_target_available, update_ema
from micromojo.nn import smooth_l1_loss
from jepa import BlockMask, MaskedPrediction, PatchGrid, patchify
from jepa_actions import ActionPredictor
from ramp_common import F32


def close(actual: F32, expected: F32, tol: Float32 = 3e-6) raises:
    assert_equal(actual.shape(), expected.shape())
    assert_true(actual.device() == expected.device())
    var a, b = actual.values(), expected.values()
    for i in range(len(a)):
        assert_true(abs(a[i] - b[i]) <= tol * (1 + abs(b[i])), String(t"{a[i]} vs {b[i]}"))


def patches_and_masks(d: Device) raises:
    var pixels = F32([Float32(i) for i in range(32)], [1, 4, 2, 4, 1], d, requires_grad=True)
    var x = patchify(pixels, 2, 2)
    assert_equal(x.shape(), [1, 4, 8])
    var order: List[Int] = [
        0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15,
        16, 17, 20, 21, 24, 25, 28, 29, 18, 19, 22, 23, 26, 27, 30, 31,
    ]
    assert_equal(x.values(), [Float32(i) for i in order])
    x.backward(F32([Float32(i) for i in range(32)], x.shape(), d))
    var gradient = pixels.grad().values()
    for i in range(len(order)):
        assert_equal(gradient[order[i]], Float32(i))
    close(patchify(pixels.select(1, 0), 2), x.narrow(1, 0, 2).narrow(2, 0, 4))
    with assert_raises():
        _ = patchify(pixels, 3)
    with assert_raises():
        _ = patchify(pixels, 1, 3)
    with assert_raises():
        _ = patchify(x, 2)

    var mask = BlockMask(d, 4, [[3, 0], [1, 2]], 2)
    var rows = pixels.reshape([2, 4, 4])
    assert_equal(mask.select(rows).select(2, 0).values(), [Float32(12), 0, 20, 24])
    assert_equal(mask.select(rows, visible=True).select(2, 0).values(), [Float32(4), 8, 16, 28])
    assert_equal(mask.target_pos.shape(), [4, 1])
    assert_equal(mask.target_pos.values(), [Int32(3), 0, 1, 2])
    with assert_raises():
        _ = mask.select(x)
    with assert_raises():
        _ = mask.split_targets(rows)
    with assert_raises():
        _ = BlockMask(d, 4, [])
    with assert_raises():
        _ = BlockMask(d, 4, [[2, 2]])
    with assert_raises():
        _ = BlockMask(d, 4, [[-1]])
    with assert_raises():
        _ = BlockMask(d, 4, [[4]])
    with assert_raises():
        _ = BlockMask(d, 4, [[0, 1], [1]])
    with assert_raises():
        _ = BlockMask(d, 4, [[0, 1, 2]], 2)
    with assert_raises():
        _ = BlockMask(d, 4, [[0, 1, 2, 3]])


def sampled(d: Device, grid: PatchGrid, k: Int, h: Int, w: Int, mut rng: RNG) raises -> BlockMask:
    """Draw on the host. Build the complement by enumeration in BlockMask."""
    var band = grid.rows // k
    var hidden = List[List[Int]]()
    for _ in range(3):
        var ids = List[Int]()
        for g in range(k):
            var top = g * band + Int(rng.next() % UInt64(band - h + 1))
            var left = Int(rng.next() % UInt64(grid.cols - w + 1))
            for t in range(grid.frames):
                for r in range(top, top + h):
                    for c in range(left, left + w):
                        ids.append((t * grid.rows + r) * grid.cols + c)
        hidden.append(ids^)
    return BlockMask(d, grid.size(), hidden, k)


def rectangles(d: Device) raises:
    var a = RNG(37)
    var b = RNG(37)
    for frames, rows, cols, k, h, w in [
        (1, 4, 4, 4, 1, 2), (3, 12, 7, 3, 2, 5), (2, 8, 5, 2, 2, 5), (2, 3, 3, 1, 1, 1),
    ]:
        var grid = PatchGrid(frames, rows, cols)
        var mask = sampled(d, grid, k, h, w, a)
        var alias = mask.copy()
        b.state = a.state
        for _ in range(7):
            mask.resample_tubes(grid, h, a)
            var ref_mask = sampled(d, grid, k, h, w, b)
            assert_equal(a.state, b.state)
            assert_equal(alias.target.values(), ref_mask.target.values())
            assert_equal(alias.target_pos.values(), ref_mask.target_pos.values())
            assert_equal(alias.context.values(), ref_mask.context.values())
            assert_equal(alias.context_pos.values(), ref_mask.context_pos.values())
    var mask = BlockMask(d, 24, [List(range(12))], 2)
    with assert_raises():
        mask.resample_tubes(PatchGrid(1, 3, 8), 1, a)
    with assert_raises():
        mask.resample_tubes(PatchGrid(1, 4, 5), 1, a)
    with assert_raises():
        mask.resample_tubes(PatchGrid(2, 4, 3), 2, a)
    with assert_raises():
        mask.resample_tubes(PatchGrid(1, 4, 6), 0, a)
    with assert_raises():
        mask.resample_tubes(PatchGrid(1, 6, 4), 1, a)
    assert_equal(a.state, b.state)


def masking(d: Device) raises:
    var rng = RNG(660)
    var x = rng.uniform([2, 12, 5], -1, 1, d)
    var grid = PatchGrid(1, 3, 4)
    var mask = BlockMask(d, grid.size(), [[3, 0, 1, 6], [7, 9, 11, 0]], 2)
    var model = MaskedPrediction(grid, mask, 5, 12, 8, d, rng)
    var teacher = model.encoder.frozen()
    var target = teacher.targets(x, mask)
    assert_true(not target.requires_grad())
    close(target, teacher.targets(x, mask, full=True))
    var pred = model(x)
    assert_equal(pred.shape(), [4, 2, 12])
    close(pred, model.predict(x, full=True))
    # Token 3 is hidden only in sample 0. The student cannot use its
    # value, while the teacher sees it even for a different target block.
    var changed = x.values()
    changed[3 * 5] += 5
    var perturbed = F32(changed, x.shape(), d)
    close(model(perturbed), pred, 0)
    var delta = teacher.targets(perturbed, mask) - target
    assert_true(delta.select(0, 1).square().sum().item() > 0)
    assert_equal(delta.narrow(0, 2, 2).square().sum().item(), Float32(0))
    changed[2 * 5] += 5
    assert_true((model(F32(changed, x.shape(), d)) - pred).square().sum().item() > 0)

    var seed = rng.uniform(pred.shape(), -1, 1, d, requires_grad=False)
    pred.backward(seed)
    var leaves = model.parameters()
    leaves.append(x.copy())
    var grads = [p.grad() for p in leaves]
    assert_equal(mask.select(x.grad()).square().sum().item(), Float32(0))
    assert_true(mask.select(x.grad(), visible=True).square().sum().item() > 0)
    for p in leaves:
        p.zero_grad()
    model.predict(x, full=True).backward(seed)
    for i in range(len(leaves)):
        close(leaves[i].grad(), grads[i], 4e-5)
    # Permuting the two target blocks must only permute predictions.
    model.mask = BlockMask(d, grid.size(), [[1, 6, 3, 0], [11, 0, 7, 9]], 2)
    var reordered = model(x)
    for i in range(4):
        close(reordered.select(0, i), pred.select(0, i ^ 1))
    with d.no_grad():
        var features = model.encoder(x)
        assert_equal(features.shape(), [2, 12, 12])
        assert_true(not features.requires_grad())


def shared_context(d: Device, hidden: Int) raises:
    # Three disjoint pairs, nine visible patches. Compare both the scalar
    # and four-lane projection copies with a fully repeated predictor.
    var rng = RNG(999)
    var grid = PatchGrid(1, 3, 5)
    var mask = BlockMask(d, 15, [[11, 0, 7, 4, 3, 10], [3, 13, 11, 7, 4, 5]], 3)
    var model = MaskedPrediction(grid, mask, 5, 12, hidden, d, rng)
    var x = rng.uniform([2, 15, 5], -1, 1, d)
    var y = model(x)
    assert_equal(y.shape(), [6, 2, 12])
    var seed = rng.uniform(y.shape(), -1, 1, d, requires_grad=False)
    y.backward(seed)
    var leaves = model.parameters()
    leaves.append(x.copy())
    var gradients = [p.grad() for p in leaves]
    assert_equal(mask.select(x.grad()).square().sum().item(), Float32(0))
    for p in leaves:
        p.zero_grad()
    var full = model.predict(x, full=True)
    close(y, full)
    full.backward(seed)
    for i in range(len(leaves)):
        close(gradients[i], leaves[i].grad(), 4e-5)
    # Exchange individual targets between the last two blocks of sample 0.
    # The first block and the entire second sample must remain unchanged.
    model.mask = BlockMask(d, 15, [[11, 0, 3, 4, 7, 10], [3, 13, 11, 7, 4, 5]], 3)
    with d.no_grad():
        var changed = model(x)
        close(changed.select(0, 0), y.select(0, 0), 0)
        close(changed.narrow(0, 3, 3), y.narrow(0, 3, 3), 0)
        assert_true((changed.select(0, 1) - y.select(0, 1)).square().sum().item() > 0)


def step_equivalence(d: Device) raises:
    var rng = RNG(32)
    var x = rng.uniform([2, 16, 12], -1, 1, d, requires_grad=False)
    var grid = PatchGrid(1, 4, 4)
    var mask = BlockMask(d, grid.size(), [grid.quadrant(0), grid.quadrant(3)])
    var a = RNG(234)
    var b = RNG(234)
    var fast = MaskedPrediction(grid, mask, 12, 12, 8, d, a)
    var full = MaskedPrediction(grid, mask, 12, 12, 8, d, b)
    var ta = fast.encoder.frozen()
    var tb = full.encoder.frozen()
    var pa = fast.parameters()
    var pb = full.parameters()
    var oa = AdamW(pa)
    var ob = AdamW(pb)
    for _ in range(2):
        oa.zero_grad()
        ob.zero_grad()
        var y = ta.targets(x, mask)
        var ref_y = tb.targets(x, mask, full=True)
        close(y, ref_y)
        var loss = smooth_l1_loss(fast(x), y)
        var ref_loss = smooth_l1_loss(full.predict(x, full=True), ref_y)
        close(loss, ref_loss)
        loss.backward()
        ref_loss.backward()
        for i in range(len(pa)):
            close(pa[i].grad(), pb[i].grad())
        oa.step()
        ob.step()
        close(ta.targets(x, mask), y, 0)
        update_ema(ta.parameters(), fast.encoder.parameters(), 0.95)
        update_ema(tb.parameters(), full.encoder.parameters(), 0.95)
        for i in range(len(pa)):
            close(pa[i], pb[i], 1e-5)
            close(oa.m[i], ob.m[i], 3e-7)
            close(oa.v[i], ob.v[i], 1e-8)
        close(ta(x), tb(x))
        assert_true((ta.targets(x, mask) - y).square().sum().item() > 0)


def replay_masks(d: Device) raises:
    var grid = PatchGrid(2, 6, 4)
    var data = RNG(17)
    var x = data.uniform([3, grid.size(), 12], -1, 1, d, requires_grad=False)
    var mask = sampled(d, grid, 3, 1, 3, data)
    var a = RNG(310)
    var b = RNG(310)
    var model = MaskedPrediction(grid, mask, 12, 12, 8, d, a)
    var eager = MaskedPrediction(grid, mask, 12, 12, 8, d, b)
    var teacher = model.encoder.frozen()
    var other = eager.encoder.frozen()
    var oa = AdamW(model.parameters())
    var ob = AdamW(eager.parameters())
    var value = F32.full([], 0, d)

    def compute() raises {imm}:
        var loss = smooth_l1_loss(model(x), teacher.targets(x, mask))
        value.assign(loss)
        loss.backward()

    var graph = d.capture(compute)
    for _ in range(3):
        mask.resample_tubes(grid, 1, a)
        graph.replay()
        # A fresh host mask and no captured work on the reference path.
        eager.mask = sampled(d, grid, 3, 1, 3, b)
        ob.zero_grad()
        var loss = smooth_l1_loss(eager(x), other.targets(x, eager.mask))
        assert_equal(loss.item(), value.item())
        loss.backward()
        oa.step()
        ob.step()
        update_ema(teacher.parameters(), model.encoder.parameters(), 0.99)
        update_ema(other.parameters(), eager.encoder.parameters(), 0.99)
        for i in range(len(oa.params)):
            assert_equal(oa.params[i].grad().values(), ob.params[i].grad().values())
            assert_equal(oa.params[i].values(), ob.params[i].values())
            assert_equal(oa.m[i].values(), ob.m[i].values())
            assert_equal(oa.v[i].values(), ob.v[i].values())
        var left = teacher.parameters()
        var right = other.parameters()
        for i in range(len(left)):
            assert_equal(left[i].values(), right[i].values())


def conditioning(d: Device) raises:
    var rng = RNG(55)
    var x = rng.uniform([2, 3, 4, 12], -1, 1, d)
    var actions = rng.uniform([2, 3, 7], -1, 1, d)
    var states = rng.uniform([2, 3, 5], -1, 1, d)
    var model = ActionPredictor(actions, states, 4, 12, 8, d, rng)
    var y = model(x)
    for stop in [1, 2]:
        y.narrow(1, 0, stop).sum().backward()
        for data in [x.copy(), actions.copy(), states.copy()]:
            var g = data.grad()
            assert_equal(g.narrow(1, stop, 3 - stop).square().sum().item(), Float32(0))
            assert_true(g.select(1, stop - 1).square().sum().item() > 0)
            data.zero_grad()

    # Replace the visual inputs after the first frame with the predictor's
    # own outputs. Teacher forcing on this sequence must recreate the rollout.
    model.rollout = True
    with assert_raises():
        _ = model(x)
    var first = x.narrow(1, 0, 1)
    var rolled = model(first)
    with d.no_grad():
        close(model(first), rolled)
        close(model(first), model._rollout(first, preallocate=False))
    close(rolled.select(1, 0), y.select(1, 0))
    model.rollout = False
    var history = F32.cat([first.copy(), rolled.narrow(1, 0, 2)], axis=1)
    close(rolled, model(history))
    rolled.select(1, 2).sum().backward()
    var last_grad = actions.grad()
    actions.zero_grad()
    model(history.detach()).select(1, 2).sum().backward()
    assert_true((last_grad - actions.grad()).square().sum().item() > 0, "detached rollout")
    close(last_grad.select(1, 2), actions.grad().select(1, 2))

    # Compare against a differentiable rollout recomputing every prefix
    # with a time-block causal mask, including all future feedback paths.
    var leaves = model.parameters() + [x.copy(), actions.copy(), states.copy()]
    for leaf in leaves:
        leaf.zero_grad()
    var seed = rng.uniform(rolled.shape(), -1, 1, d, requires_grad=False)
    rolled.backward(seed)
    var gradients = [leaf.grad() for leaf in leaves]
    for leaf in leaves:
        leaf.zero_grad()
    var prefix = first.copy()
    for t in range(3):
        var prediction = model._predict(prefix).narrow(1, t, 1)
        prefix = F32.cat([prefix.copy(), prediction^], 1)
    var dense = prefix.narrow(1, 1, 3)
    close(rolled, dense)
    dense.backward(seed)
    for i in range(len(leaves)):
        close(gradients[i], leaves[i].grad(), 2e-5)
    with assert_raises():
        _ = ActionPredictor(actions, states.narrow(1, 0, 2), 4, 12, 8, d, rng)


def check(d: Device) raises:
    patches_and_masks(d)
    rectangles(d)
    masking(d)
    shared_context(d, 10)
    shared_context(d, 12)
    step_equivalence(d)
    conditioning(d)
    print("JEPA patch order, masking, prediction gradients, AdamW and EMA PASS", d.name())


def main() raises:
    check(Device())
    comptime if gpu_target_available():
        var d = Device.gpu()
        check(d)
        if d.gpu_context().api() == "cuda" or d.gpu_context().api() == "hip":
            replay_masks(d)
