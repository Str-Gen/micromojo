"""Two-stream tests. Use ordinal 1 for a distinct second GPU."""

from std.sys import argv
from std.testing import assert_equal, assert_raises, assert_true
from micromojo import Device, Tensor, SGD, AdamW, LAMB, LARS
from gradient_pair import GradientPair

comptime F = Tensor[.float32]


def parameter(d: Device, n: Int) raises -> F:
    return F.full([n], 0, d, requires_grad=True)


def check_buckets(a: Device, b: Device, method: StringSpan, pack: Bool) raises:
    var sizes = [1, 3, 7, 5, 0, 17, 8, 2]
    var x = [parameter(a, n) for n in sizes]
    var y = [parameter(b, n) for n in sizes]
    var link = GradientPair(x, y, bucket_bytes=29, method=method, pack=pack)
    assert_equal(link.exchanges(), 7 if pack else 10)
    assert_equal(link.transfer_bytes(), 43 * 8)
    assert_equal(link.device_bytes(), 7 * 8 * (2 if pack else 1))
    assert_equal(link.staged_bytes(), 0)
    with assert_raises():
        link.average()
    with assert_raises():
        link.average(0, 1)
    with assert_raises():
        link.average(1, -3)
    for i in range(len(x)):
        var n = sizes[i]
        x[i].backward(F([Float32(i + j) for j in range(n)], [n], a))
        if i != len(x) - 1:
            y[i].backward(F([Float32(8 + i + j) for j in range(n)], [n], b))
    with assert_raises():
        link.average()
    assert_equal(x[0].grad().item(), 0)
    assert_equal(y[0].grad().item(), 8)
    var last = len(x) - 1
    y[last].backward(
        F([Float32(8 + last + j) for j in range(sizes[last])], [sizes[last]], b)
    )
    var prior = x[0].grad()
    link.average(3, 5)
    assert_equal(prior.item(), 5)
    assert_equal(link.staged_bytes() > 0, not link.uses_peer())
    for i in range(len(x)):
        var expected = [Float32(i + j + 5) for j in range(sizes[i])]
        assert_equal(x[i].grad().values(), expected)
        assert_equal(y[i].grad().values(), expected)
        x[i].zero_grad()
        y[i].zero_grad()
        x[i].backward(F.full([sizes[i]], -3, a))
        y[i].backward(F.full([sizes[i]], 7, b))
    link.average(Int.max, Int.max)
    for i in range(len(x)):
        var expected = [Float32(2) for _ in range(sizes[i])]
        assert_equal(x[i].grad().values(), expected)
        assert_equal(y[i].grad().values(), expected)
    assert_equal(prior.item(), 5)


def check_window(a: Device, b: Device, method: StringSpan) raises:
    # One device bucket spans a full rotation and a partial final slot.
    var n = (2 << 20) + 3
    var x, y = parameter(a, n), parameter(b, n)
    var pair = GradientPair([x.copy()], [y.copy()], method=method)
    var seed = [Float32(i % 37) for i in range(n)]
    x.backward(F(seed, [n], a))
    y.backward(F.full([n], -4, b))
    pair.average(1, 3)
    assert_equal(pair.exchanges(), 1)
    assert_equal(pair.staged_bytes(), 0 if pair.uses_peer() else 12 << 20)
    var left, right = x.grad().values(), y.grad().values()
    for i in range(n):
        assert_equal(left[i], seed[i] * 0.25 - 3)
        assert_equal(left[i], right[i])


def check_many(a: Device, b: Device, method: StringSpan) raises:
    # One vectorized group, a ragged group and a split at an unaligned
    # offset in the last weight. Test the final partial group too.
    var sizes = [4 for _ in range(16)]
    sizes.extend([0, 1, 3, 5, 2, 4, 7, 9, 3, 1, 52])
    var x = [parameter(a, n) for n in sizes]
    var y = [parameter(b, n) for n in sizes]
    var link = GradientPair(x, y, method=method, bucket_bytes=101 * 4)
    assert_equal(link.exchanges(), 2)
    for i in range(len(x)):
        var n = sizes[i]
        x[i].backward(F([Float32(i + j) / 7 for j in range(n)], [n], a))
        y[i].backward(F([Float32(2 * i - j) / 3 for j in range(n)], [n], b))
    link.average(3, 5)
    for i in range(len(x)):
        var values = x[i].grad().values()
        assert_equal(values, y[i].grad().values())
        for j in range(sizes[i]):
            var expected = (Float32(i + j) / 7 * 3 + Float32(2 * i - j) / 3 * 5) / 8
            assert_true(abs(values[j] - expected) < 1e-6)


def check_errors(a: Device, b: Device, method: StringSpan) raises:
    var u = parameter(a, 2)
    var v = parameter(b, 2)
    var link = GradientPair([u.copy()], [v.copy()], method=method)
    u.backward(F.full([2], 4, a))
    v.backward(F.full([2], 8, b))
    # Simulate a custom VJP returning a detached alias of a parameter.
    v.node[].grad = v.detach().node.copy()
    with assert_raises():
        link.average()
    assert_equal(u.grad().values(), [Float32(4) for _ in range(2)])
    assert_equal(v.values(), [Float32(0) for _ in range(2)])
    with assert_raises():
        _ = GradientPair([], [], method=method)
    with assert_raises():
        _ = GradientPair([u.copy()], [], method=method)
    with assert_raises():
        _ = GradientPair([u.copy()], [v.copy()], method=method, bucket_bytes=3)
    with assert_raises():
        _ = GradientPair([u.copy()], [v.copy()], method="other")
    with assert_raises():
        _ = GradientPair([u.copy()], [parameter(a, 2)], method="staged")
    with assert_raises():
        _ = GradientPair([u.copy()], [parameter(b, 1)], method=method)
    with assert_raises():
        _ = GradientPair(
            [u.copy(), u.copy()], [v.copy(), parameter(b, 2)], method=method
        )
    with assert_raises():
        _ = GradientPair(
            [u.copy(), v.copy()], [v.copy(), parameter(b, 2)], method=method
        )
    with assert_raises():
        _ = GradientPair([u.copy()], [v.copy().square()], method=method)
    with assert_raises():
        _ = GradientPair([u.copy().detach()], [v.copy()], method=method)
    with assert_raises():
        _ = GradientPair([parameter(Device(), 2)], [v.copy()], method=method)


comptime _Opt[adam: Bool] = LAMB if adam else LARS


def optimizer[adam: Bool](params: List[F]) raises -> _Opt[adam]:
    comptime if adam:
        return AdamW(params, lr=0.1, weight_decay=0)
    else:
        return SGD(params, lr=0.1, weight_decay=0)


def train[adam: Bool](a: Device, b: Device, method: StringSpan) raises:
    var full: List[F] = [parameter(a, 1), parameter(a, 1)]
    var left: List[F] = [parameter(a, 1), parameter(a, 1)]
    var right: List[F] = [parameter(b, 1), parameter(b, 1)]
    var link = GradientPair(left, right, method=method)
    var ref_opt = optimizer[adam](full)
    var opt_a = optimizer[adam](left)
    var opt_b = optimizer[adam](right)
    var inputs = [Float32(i) * 0.5 - 1.75 for i in range(8)]
    var whole = F(inputs.copy(), [8], a)
    var small = F([v for v in inputs[:3]], [3], a)
    var large = F([v for v in inputs[3:]], [5], b)
    var y = whole * 2 + 1
    var y0 = small * 2 + 1
    var y1 = large * 2 + 1
    for _ in range(120 if adam else 50):
        ref_opt.zero_grad()
        opt_a.zero_grad()
        opt_b.zero_grad()
        (whole * full[0] + full[1] - y).square().mean().backward()
        (small * left[0] + left[1] - y0).square().mean().backward()
        (large * right[0] + right[1] - y1).square().mean().backward()
        link.average(3, 5)
        for i in range(2):
            assert_equal(left[i].grad().item(), right[i].grad().item())
            assert_true(
                abs(left[i].grad().item() - full[i].grad().item()) < 2e-5
            )
        ref_opt.step()
        opt_a.step()
        opt_b.step()
        for i in range(2):
            assert_equal(left[i].item(), right[i].item())
            assert_true(abs(left[i].item() - full[i].item()) < 2e-5)
    assert_true(abs(left[0].item() - 2) < 0.01)
    assert_true(abs(left[1].item() - 1) < 0.01)


def check_recording(a: Device, b: Device, method: StringSpan) raises:
    if a.gpu_context().api() not in ("cuda", "hip"):
        return
    var u = parameter(a, 7)
    var v = parameter(b, 7)

    def first() raises {imm}:
        u.square().sum().backward()

    def second() raises {imm}:
        v.square().sum().backward()

    var ga = a.capture(first)
    var gb = b.capture(second)
    var reducer = GradientPair([u.copy()], [v.copy()], method=method)
    for i in range(3):
        u.assign(F.full([7], Float64(i), a))
        v.assign(F.full([7], Float64(i + 3), b))
        ga.replay()
        gb.replay()
        reducer.average()
        var expected = [Float32(i + i + 3) for _ in range(7)]
        assert_equal(u.grad().values(), expected)
        assert_equal(v.grad().values(), expected)

    def forbidden() raises {imm}:
        _ = GradientPair([u.copy()], [v.copy()], method=method)

    with assert_raises():
        _ = a.capture(forbidden)


def check_empty(a: Device, b: Device, method: StringSpan) raises:
    var u = parameter(a, 0)
    var v = parameter(b, 0)
    var link = GradientPair([u.copy()], [v.copy()], method=method)
    u.backward(F.full([0], 1, a))
    v.backward(F.full([0], 1, b))
    link.average()
    assert_equal(link.transfer_bytes(), 0)
    assert_equal(link.exchanges(), 0)
    assert_equal(link.staged_bytes(), 0)


def main() raises:
    var args = argv()
    var other = Int(args[1]) if len(args) > 1 else 0
    var method = String(args[2]) if len(args) > 2 else String("staged")
    var a = Device.gpu()
    var b = Device.gpu(other)
    check_errors(a, b, method)
    check_empty(a, b, method)
    check_recording(a, b, method)
    check_buckets(a, b, method, False)
    check_buckets(a, b, method, True)
    check_window(a, b, method)
    check_many(a, b, method)
    train[False](a, b, method)
    train[True](a, b, method)
    print("Gradient and optimizer checks passed", 0, other, method)
