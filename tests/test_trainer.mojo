"""Checks for the fast GEMM paths, the fused optimizer and the training loop.

Run with `mojo run -I . tests/test_trainer.mojo [gpu]`.
"""

from std.math import cos, pi, sqrt
from std.sys import argv
from std.testing import assert_almost_equal, assert_equal, assert_true

from mojograd import (
    AdamW,
    ArrayDataset,
    DataLoader,
    GPU,
    LRSchedule,
    RNG,
    Tensor,
    clip_grad_norm,
    linear,
)


def _values(rng: RNG, n: Int) raises -> List[Float32]:
    var r = RNG(n)
    return r.uniform([n], -1, 1).values()


def _tensor(
    values: List[Float32], shape: List[Int], device: Optional[GPU], grad: Bool
) raises -> Tensor:
    if case .Some(gpu) = device:
        return Tensor.on_gpu(gpu, values, shape.copy(), requires_grad=grad)
    return Tensor(values.copy(), shape.copy(), requires_grad=grad)


def _close(
    actual: List[Float32], expected: List[Float32], tolerance: Float32, what: String
) raises:
    assert_equal(len(actual), len(expected), what)
    for i in range(len(actual)):
        var scale = max(Float32(1), abs(expected[i]))
        if abs(actual[i] - expected[i]) > tolerance * scale:
            raise Error(
                t"{what}[{i}]: got {actual[i]}, expected {expected[i]}"
            )


def _reference_matmul(
    a: List[Float32], b: List[Float32], m: Int, k: Int, n: Int
) -> List[Float32]:
    var c = List[Float32](length=m * n, fill=0)
    for i in range(m):
        for j in range(n):
            var total: Float64 = 0
            for p in range(k):
                total += Float64(a[i * k + p]) * Float64(b[p * n + j])
            c[i * n + j] = Float32(total)
    return c^


def test_matmul_paths(device: Optional[GPU]) raises:
    # Odd sizes cover tile edges; the second shape crosses the MAX CPU cutoff.
    var shapes: List[List[Int]] = [[37, 53, 29], [130, 70, 129]]
    var rng = RNG(0)
    for shape in shapes:
        var m = shape[0]
        var k = shape[1]
        var n = shape[2]
        var a = _values(rng, m * k)
        var b = _values(rng, k * n)
        var expected = _reference_matmul(a, b, m, k, n)
        var x = _tensor(a, [m, k], device, True)
        var w = _tensor(b, [k, n], device, True)
        var y = x @ w
        _close(y.values(), expected, 1e-5, "matmul")
        # Gradients of sum(x @ w): dx = 1 @ w.T, dw = x.T @ 1.
        y.sum().backward()
        var dx = x.grad()
        var dw = w.grad()
        for i in range(m):
            for p in range(k):
                var total: Float32 = 0
                for j in range(n):
                    total += b[p * n + j]
                assert_almost_equal(dx[i * k + p], total, atol=1e-4)
        for p in range(k):
            for j in range(n):
                var total: Float32 = 0
                for i in range(m):
                    total += a[i * k + p]
                assert_almost_equal(dw[p * n + j], total, atol=1e-4)


def test_linear_fast_path(device: Optional[GPU]) raises:
    """`linear` folds the weight transpose into the GEMM; match permute + matmul.
    """
    var rng = RNG(1)
    var a = _values(rng, 6 * 5 * 7)
    var wv = _values(rng, 4 * 7)
    var bv = _values(rng, 4)
    var seed = _values(rng, 6 * 5 * 4)
    var x1 = _tensor(a, [6, 5, 7], device, True)
    var w1 = _tensor(wv, [4, 7], device, True)
    var b1 = _tensor(bv, [4], device, True)
    var x2 = _tensor(a, [6, 5, 7], device, True)
    var w2 = _tensor(wv, [4, 7], device, True)
    var b2 = _tensor(bv, [4], device, True)
    var s = _tensor(seed, [6, 5, 4], device, False)
    var fast = linear(x1, w1, b1.copy())
    var slow = x2 @ w2.permute([1, 0]) + b2
    _close(fast.values(), slow.values(), 1e-6, "linear forward")
    (fast * s).sum().backward()
    (slow * s).sum().backward()
    _close(x1.grad(), x2.grad(), 1e-6, "linear dx")
    _close(w1.grad(), w2.grad(), 1e-6, "linear dw")
    _close(b1.grad(), b2.grad(), 1e-6, "linear db")


def test_fused_adamw(device: Optional[GPU]) raises:
    """Three fused AdamW steps against the closed-form FP64 recurrence."""
    var start: List[Float32] = [0.5, -1.25, 2.0, 0.0, 3.5]
    var grads: List[Float32] = [0.1, -0.2, 0.3, 0.0, -0.4]
    var p = _tensor(start, [5], device, True)
    var opt = AdamW([p.copy()], lr=0.01, b1=0.9, b2=0.999, eps=1e-8, weight_decay=0.1)
    var w = List[Float64]()
    var m = List[Float64](length=5, fill=0)
    var v = List[Float64](length=5, fill=0)
    for value in start:
        w.append(Float64(value))
    for t in range(1, 4):
        var g = _tensor(grads, [5], device, False)
        (p * g).sum().backward()
        opt.step()
        opt.zero_grad()
        for i in range(5):
            var gi = Float64(grads[i])
            m[i] = 0.9 * m[i] + 0.1 * gi
            v[i] = 0.999 * v[i] + 0.001 * gi * gi
            var mh = m[i] / (1 - 0.9**t)
            var vh = v[i] / (1 - 0.999**t)
            w[i] -= 0.01 * (mh / (sqrt(vh) + 1e-8) + 0.1 * w[i])
    var got = p.values()
    for i in range(5):
        assert_almost_equal(Float64(got[i]), w[i], atol=1e-5)


def test_schedule() raises:
    var cosine = LRSchedule("cosine", 10, 110, 0.1)
    assert_almost_equal(cosine(0), 0.1)
    assert_almost_equal(cosine(9), 1.0)
    assert_almost_equal(cosine(10), 1.0)
    assert_almost_equal(cosine(60), 0.1 + 0.9 * 0.5 * (1 + cos(pi * 0.5)))
    assert_almost_equal(cosine(110), 0.1)
    var linear_decay = LRSchedule("linear", 0, 100, 0.0)
    assert_almost_equal(linear_decay(25), 0.75)
    var constant = LRSchedule("constant", 5, 100, 0.0)
    assert_almost_equal(constant(50), 1.0)


def test_clip_grad_norm(device: Optional[GPU]) raises:
    var a = _tensor([3, 0], [2], device, True)
    var b = _tensor([0, 4], [2], device, True)
    var ga = _tensor([3, 0], [2], device, False)
    var gb = _tensor([0, 4], [2], device, False)
    (a * ga + b * gb).sum().backward()  # grads equal ga and gb
    var norm = clip_grad_norm([a.copy(), b.copy()], 1.0)
    assert_almost_equal(norm.item(), 5.0, atol=1e-6)
    _close(a.grad(), [0.6, 0], 1e-6, "clipped a")
    _close(b.grad(), [0, 0.8], 1e-6, "clipped b")
    # Below the threshold gradients are unchanged.
    var unchanged = clip_grad_norm([a.copy(), b.copy()], 10.0)
    assert_almost_equal(unchanged.item(), 1.0, atol=1e-6)
    _close(a.grad(), [0.6, 0], 1e-6, "unclipped a")


def test_loader(device: Optional[GPU]) raises:
    var features = List[Float32]()
    var labels = List[Int32]()
    for i in range(10):
        labels.append(Int32(i))
        for j in range(3):
            features.append(Float32(i * 10 + j))
    var data = ArrayDataset(features^, labels^, [3], device=device)
    var loader = DataLoader(data, 4, shuffle=True, seed=7)
    assert_equal(len(loader), 2)
    var again = DataLoader(data, 4, shuffle=True, seed=7)
    var seen = List[Int]()
    for epoch in range(2):
        for index in range(len(loader)):
            var batch = loader.batch(epoch, index)
            var twin = again.batch(epoch, index)
            assert_equal(batch[0].shape(), [4, 3])
            var x = batch[0].values()
            var y = batch[1].values()
            assert_true(x == twin[0].values() and y == twin[1].values())
            for r in range(4):
                var label = Int(y[r])
                for j in range(3):
                    assert_equal(x[r * 3 + j], Float32(label * 10 + j))
                if epoch == 0:
                    seen.append(label)
    # Epoch 0 draws 8 distinct samples.
    for i in range(len(seen)):
        for j in range(i + 1, len(seen)):
            assert_true(seen[i] != seen[j])


def main() raises:
    var device: Optional[GPU] = None
    if len(argv()) > 1 and argv()[1] == "gpu":
        device = GPU()
    test_matmul_paths(device)
    test_linear_fast_path(device)
    test_fused_adamw(device)
    test_schedule()
    test_clip_grad_norm(device)
    test_loader(device)
    print("Trainer checks passed on", "gpu" if device else "cpu")
