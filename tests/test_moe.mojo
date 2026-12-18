"""Packed expert execution on both Device targets."""

from micromojo import gpu_target_available
from std.testing import assert_equal, assert_true
from micromojo import AdamW, Device, RNG, Tensor
from micromojo.nn import ExpertRoutes
from ramp_models import Transformer

comptime F32 = Tensor[.float32]


def processed_rows(device: Device) raises:
    # Force multiple row and column tiles, a partial tile and an empty range.
    var scores = List[Float32]()
    for t in range(97):
        scores.extend([2, 0, 1, Float32(3) if t == 96 else Float32(0)])
    var routes = ExpertRoutes(F32(scores, [97, 4], device))
    # Distinct rows expose accidental reuse of the previous tile in either direction.
    var rows = F32([Float32(i // 35 + 1) for i in range(194 * 35)], [194, 35], device, requires_grad=True)
    var weights = [F32.full([35, 33], Float64(e + 1), device, requires_grad=True) for e in range(4)]
    var output = routes.matmul(rows, weights)
    output.backward(F32([Float32(i // 33 + 1) for i in range(194 * 33)], output.shape(), device))
    var values = output.values()
    var dx = rows.grad().values()
    var start = 0
    var counts = [97, 0, 96, 1]
    for e in range(4):
        var dw = 0
        for row in range(start, start + counts[e]):
            dw += (row + 1) * (row + 1)
        for value in weights[e].grad().values():
            assert_equal(value, Float32(dw))
        for row in range(start, start + counts[e]):
            for j in range(33):
                assert_equal(values[row * 33 + j], Float32(35 * (e + 1) * (row + 1)))
            for j in range(35):
                assert_equal(dx[row * 35 + j], Float32(33 * (e + 1) * (row + 1)))
        start += counts[e]
    assert_equal(start, output.shape()[0])


def close(actual: F32, expected: F32) raises:
    assert_equal(actual.shape(), expected.shape())
    var a = actual.values()
    var b = expected.values()
    for i in range(len(a)):
        assert_true(abs(a[i] - b[i]) < 2e-6 * (1 + abs(b[i])), String(t"{a[i]} vs {b[i]}"))


def parameters(model: Transformer) -> List[F32]:
    var params: List[F32] = [model.router.copy()]
    params.extend(model.expert_up.copy())
    params.extend(model.expert_gate.copy())
    params.extend(model.expert_down.copy())
    return params^


def directional(model: Transformer, x: F32, seed: F32, p: F32, mut rng: RNG) raises:
    var direction = rng.uniform(p.shape(), -1, 1, p.device(), requires_grad=False)
    var analytic = (p.grad() * direction).sum().item()
    var original = p.detach() + 0.0
    var eps: Float64 = 0.001
    p.assign(original + direction * eps)
    var plus = (model.feed_forward(x) * seed).sum().item()
    p.assign(original - direction * eps)
    var minus = (model.feed_forward(x) * seed).sum().item()
    p.assign(original)
    var numeric = (plus - minus) / Float32(2 * eps)
    assert_true(abs(analytic - numeric) < 0.0002 + 0.005 * abs(analytic), String(t"{analytic} vs {numeric}"))


def equivalence(device: Device) raises:
    var rng = RNG(74)
    var other = RNG(74)
    var packed = Transformer(device, rng, True, True)
    var dense = Transformer(device, other, True, True)
    # First four features are the logits. The first case tests ties only.
    var router = F32([Float32(1) if i < 16 and i % 5 == 0 else Float32(0) for i in range(32)], [8, 4], device)
    packed.router.assign(router)
    dense.router.assign(router)
    var params = parameters(packed)
    var reference = parameters(dense)
    var opt = AdamW(params, lr=0.001, eps=1e-5, weight_decay=0)
    var baseline = AdamW(reference, lr=0.001, eps=1e-5, weight_decay=0)
    for step in range(3):
        opt.zero_grad()
        baseline.zero_grad()
        var data: List[Float32]
        if step == 0:
            data = [1, 1, 1, 1, 1, -1, 0, 0, 0, 1, 1, 2, 0, 1, 0, -1]
        elif step == 1:
            # All experts active, with a unit margin at the routing boundary.
            data = [2, 1, 0, -1, 1, 0, -1, 0, -1, 0, 1, 2, 0, -1, 0, 1]
        else:
            # Expert 3 now gets zero rows but still has Adam moments.
            data = [2, 0, 1, -1, 0, 1, 0, -1, 1, 2, 0, -1, 1, 0, -1, 0]
        var x = F32(data, [2, 8], device, requires_grad=True)
        var y = F32(data, [2, 8], device, requires_grad=True)
        var seed = rng.uniform(x.shape(), -1, 1, device, requires_grad=False)
        var actual = packed.feed_forward(x)
        var expected = dense.dense_experts(y)
        close(actual, expected)
        (actual * seed).sum().backward()
        (expected * seed).sum().backward()
        close(x.grad(), y.grad())
        for i in range(len(params)):
            close(params[i].grad(), reference[i].grad())
        if step == 0:
            continue
        if step == 1:
            directional(packed, x, seed, x, rng)
            for p in params:
                directional(packed, x, seed, p, rng)

        # The last parameter is expert 3's down projection.
        var last = len(params) - 1
        var before = params[last].detach() + 0.0
        var old_m = opt.m[last] + 0.0
        var old_v = opt.v[last] + 0.0
        opt.step()
        baseline.step()
        for i in range(len(params)):
            close(params[i], reference[i])
            close(opt.m[i], baseline.m[i])
            close(opt.v[i], baseline.v[i])
        if step == 2:
            for i in range(4, len(params), 4):
                assert_equal(params[i].grad().square().sum().item(), Float32(0))
            assert_true(old_m.square().sum().item() > 0)
            close(opt.m[last], old_m * opt.b1)
            close(opt.v[last], old_v * opt.b2)
            assert_true((params[last] - before).square().sum().item() > 0)


def check(device: Device) raises:
    processed_rows(device)
    equivalence(device)
    print("MoE PASS", device.name())


def main() raises:
    check(Device())
    comptime if gpu_target_available():
        check(Device.gpu())
