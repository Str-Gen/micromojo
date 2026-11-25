from std.math import inf, nan
from std.testing import assert_almost_equal, assert_equal, assert_raises
from mojograd import RNG, Slice, Tensor, TypedTensor


def neural_loss(x: Tensor, w: Tensor, b: Tensor) raises -> Tensor:
    var y = (x @ w + b).relu()
    return (y * y).mean()


def test_layer() raises:
    var x = Tensor([1, -2, 3, -2, 3, 1], [2, 3], requires_grad=True)
    var w = Tensor([1, 2, -1, 3, 1, -1], [3, 2], requires_grad=True)
    var b = Tensor([0.5, 0.25], [2], requires_grad=True)
    var loss = neural_loss(x, w, b)
    loss.backward()
    # FP32 reference values from tinygrad 0.14.0 on CPU.
    assert_equal(loss.item(), Float32(15.078125))
    assert_equal(x.grad(), [3.25, -3.25, 3.25, 4.25, 6.375, -2.125])
    assert_equal(w.grad(), [3.25, -4.25, -6.5, 6.375, 9.75, 2.125])
    assert_equal(b.grad(), [3.25, 2.125])
    var h: Float32 = 0.001
    var analytic = w.grad()
    for i in range(len(analytic)):
        var plus = w.values()
        var minus = w.values()
        plus[i] += h
        minus[i] -= h
        var upper = neural_loss(x, Tensor(plus^, w.shape()), b).item()
        var lower = neural_loss(x, Tensor(minus^, w.shape()), b).item()
        assert_almost_equal(analytic[i], (upper - lower) / (2 * h), atol=0.002)


def test_broadcast() raises:
    var a = Tensor([1, 2], [2, 1, 1], requires_grad=True)
    var b = Tensor([3, 4, 5], [3, 1], requires_grad=True)
    var c = Tensor(2, requires_grad=True)
    var y = (a * b - c).reshape([2, 3])
    assert_equal(y.shape(), [2, 3])
    assert_equal(y.values(), [1, 2, 3, 4, 6, 8])
    y.sum().backward()
    assert_equal(a.grad(), [12, 12])
    assert_equal(b.grad(), [3, 3, 3])
    assert_equal(c.grad(), [-6])


def test_graph_lifetime() raises:
    var x = Tensor(2, requires_grad=True)
    var alias_x = x.copy()
    var shared = x * alias_x
    var loss = shared * shared + shared
    loss.backward()
    assert_equal(alias_x.grad()[0], Float32(36))
    var updated = x.sgd(0.125)
    assert_equal(updated.item(), Float32(-2.5))
    loss.backward()
    assert_equal(x.grad()[0], Float32(72))
    alias_x.zero_grad()
    with assert_raises(contains="gradient is unavailable"):
        _ = x.grad()
    loss.backward()
    assert_equal(x.grad()[0], Float32(36))
    updated.backward()
    assert_equal(updated.grad()[0], Float32(1))
    var zero = Tensor(0, requires_grad=True)
    zero.relu().backward()
    assert_equal(zero.grad()[0], Float32(0))


def test_relu_special_values() raises:
    var x = Tensor([-0.0, nan[.float32](), inf[.float32]()], [3])
    var output = x.relu().as_typed().bitcast[.uint32]()
    assert_equal(output.values(), [0, 0, 0x7F800000])


def test_saved_unary_input() raises:
    var storage = Tensor(2).as_typed()
    var x = Tensor.from_typed(storage, requires_grad=True)
    var output = x.log() + x.sqrt() + x.reciprocal()
    storage.set_element(0, 4)
    output.backward()
    assert_almost_equal(x.grad()[0], Float32(0.6035534), atol=1e-6)


def test_saved_unary_output() raises:
    var x = Tensor(1, requires_grad=True)
    var exponential = x.exp()
    var positive = x.relu()
    var expected = exponential.item()
    exponential.detach().assign(Tensor(0))
    positive.detach().assign(Tensor(0))
    var loss = exponential + positive
    loss.backward()
    assert_almost_equal(x.grad()[0], expected + 1, atol=1e-6)
    var first = loss.gradient([x.copy()])[0].copy()
    assert_almost_equal(first.item(), expected + 1, atol=1e-6)
    assert_almost_equal(
        first.gradient([x.copy()])[0].item(), expected, atol=1e-6
    )


def test_strided_leaf_assignment() raises:
    var base = Tensor([1, 2, 3, 4], [2, 2])
    var leaf = Tensor.from_typed(
        base.permute([1, 0]).as_typed(), requires_grad=True
    )
    var rhs = Tensor([10, 20], [2], requires_grad=True)
    leaf.assign(rhs)
    assert_equal(base.values(), [10, 10, 20, 20])
    assert_equal(leaf.values(), [10, 20, 10, 20])
    leaf.sum().backward()
    assert_equal(leaf.grad(), [1, 1, 1, 1])
    with assert_raises(contains="gradient is unavailable"):
        _ = rhs.grad()


def test_seeded_backward() raises:
    var x = Tensor([1, 2, 3, 4], [2, 2], requires_grad=True)
    var sums = x.sum(1)
    with assert_raises(contains="seed shape must match"):
        sums.backward(Tensor([2, -3], [2, 1]))
    with assert_raises(contains="gradient is unavailable"):
        _ = x.grad()
    var seed = Tensor([-3, 2], [2]).slice([Slice(step=-1)])
    sums.backward(seed)
    sums.backward(seed)
    assert_equal(x.grad(), [4, 4, -6, -6])
    var repeated = x + x
    repeated.backward(x.grad_tensor())
    assert_equal(repeated.grad(), [4, 4, -6, -6])
    assert_equal(x.grad(), [12, 12, -18, -18])
    with assert_raises(contains="tracked output"):
        seed.backward(seed)
    var empty = Tensor([], [2, 0, 3], requires_grad=True)
    empty.mean(-1).backward(Tensor([], [2, 0]))
    assert_equal(len(empty.grad()), 0)


def test_saved_reduction_weights() raises:
    var storage = Tensor([1, 0, 3, 3], [4]).as_typed()
    var x = Tensor.from_typed(storage, requires_grad=True)
    var product = x.prod()
    var peak = x.max()
    storage.set_element(1, 7)
    storage.set_element(2, -6)
    product.backward()
    assert_equal(x.grad(), [0, 9, 0, 0])
    x.zero_grad()
    peak.backward()
    assert_equal(x.grad(), [0, 0, 0.5, 0.5])


def test_indexed_saved_positions() raises:
    var x = Tensor([10, 20], [2], requires_grad=True)
    var view = x.expand([2, 2])
    var indices = TypedTensor[.uint64]([1, 3, 1, UInt64.MAX], [2, 2])
    var result = view.gather(1, indices)
    assert_equal(result.values(), [20, 0, 20, 0])
    indices.set_element(0, 0)
    result.backward(Tensor([2, 3, 5, 7], [2, 2]))
    assert_equal(x.grad(), [0, 7])


def test_indexed_write_validation() raises:
    var x = Tensor([1, 2], [2])
    var padded = x.pad([(0, 1)])
    with assert_raises(contains="cannot write to padding"):
        padded.assign(Tensor(9))
    assert_equal(x.values(), [1, 2])
    var index = TypedTensor[.int32]([0, 2], [2])
    with assert_raises(contains="cannot write to padding"):
        padded.set_index([0], [index.copy()], Tensor(8))
    assert_equal(x.values(), [1, 2])
    var tracked = Tensor([1, 2], [2], requires_grad=True)
    with assert_raises(contains="untracked"):
        tracked.set_index([0], [index.copy()], Tensor(8))
    assert_equal(tracked.values(), [1, 2])


def test_matmul_saved_inputs() raises:
    var storage = Tensor([1, 2, 3, 4], [2, 2]).as_typed()
    var left = Tensor.from_typed(storage, requires_grad=True)
    var right = Tensor([1, 0, 0, 1, 2, 0, 0, -1], [2, 2, 2], requires_grad=True)
    var product = left @ right
    storage.set_element(0, 20)
    product.sum().backward()
    assert_equal(left.grad(), [3, 0, 3, 0])
    assert_equal(right.grad(), [4, 4, 6, 6, 4, 4, 6, 6])

    var empty = left @ Tensor([], [Int.MAX, 2, 0])
    var empty_shape: List[Int] = [Int.MAX, 2, 0]
    assert_equal(empty.shape(), empty_shape)
    empty.backward(Tensor([], empty_shape^))
    assert_equal(left.grad(), [3, 0, 3, 0])

    var scalar = Tensor(2, requires_grad=True)
    var dot = Tensor.einsum(",->", [scalar.copy(), scalar.copy()])
    dot.backward()
    assert_equal(dot.shape(), [])
    assert_equal(dot.item(), Float32(4))
    assert_equal(scalar.grad(), [4])


def test_decomposition_edges() raises:
    var a = Tensor([1, 1, 2, 2, 0, 0], [3, 2])
    var factors = a.svd(full_matrices=False)
    assert_equal(factors[0].shape(), [3, 2])
    assert_almost_equal(factors[1].values()[0], Float32(3.16227766), atol=1e-6)
    assert_equal(factors[1].values()[1], Float32(0))
    var u = factors[0].copy()
    var gram = (u.permute([1, 0]) @ u).values()
    var identity: List[Float32] = [1, 0, 0, 1]
    for i in range(len(gram)):
        assert_almost_equal(gram[i], identity[i], atol=1e-6)
    var reconstructed = ((u * factors[1]) @ factors[2]).values()
    var expected = a.values()
    for i in range(len(expected)):
        assert_almost_equal(reconstructed[i], expected[i], atol=1e-6)

    var empty = Tensor([], [2, 0])
    var qr = empty.qr()
    assert_equal(qr[0].values(), identity)
    assert_equal(qr[1].shape(), [2, 0])
    var svd = empty.svd()
    assert_equal(svd[0].values(), identity)
    assert_equal(svd[1].shape(), [0])
    assert_equal(svd[2].shape(), [0, 0])
    with assert_raises(contains="finite"):
        _ = Tensor([inf[.float32]()], [1, 1]).svd()
    with assert_raises(contains="untracked"):
        _ = Tensor([1], [1, 1], requires_grad=True).qr()


def test_random_errors_and_dropout() raises:
    var rng = RNG(1337)
    var x = Tensor([nan[.float32](), inf[.float32]()], [2], requires_grad=True)
    with assert_raises(contains="nonnegative"):
        _ = rng.rand([0, -1])
    with assert_raises(contains="low < high"):
        _ = rng.uniform([2], 1, 1)
    with assert_raises(contains="low < high"):
        _ = rng.randint([2], 1, 0)
    with assert_raises(contains="nonnegative"):
        _ = rng.normal([2], std=-1)
    with assert_raises(contains="positive fan-in"):
        _ = rng.kaiming_normal([2, 0])
    with assert_raises(contains="sample count exceeds"):
        _ = rng.multinomial(TypedTensor[.float32]([1, 2], [2]), 3)
    with assert_raises(contains="positive row sum"):
        _ = rng.multinomial(TypedTensor[.float32]([0, 0], [2]))
    with assert_raises(contains="dropout probability"):
        _ = x.dropout(rng, -0.1)

    # Seed 1337 gives a retained first position and a dropped second one.
    # A dropped nonfinite value and its nonfinite seed must become zero.
    var y = x.dropout(rng, training=True)
    assert_equal(y.detach().as_typed().isnan().values(), [True, False])
    assert_equal(y.values()[1], Float32(0))
    y.backward(Tensor([4, inf[.float32]()], [2]))
    assert_equal(x.grad(), [8, 0])

    var control = RNG(1337)
    _ = control.rand([2])
    assert_equal(rng.rand([5]).values(), control.rand([5]).values())


def test_errors() raises:
    with assert_raises(contains="data length"):
        _ = Tensor([1, 2], [1])
    with assert_raises(contains="nonnegative"):
        _ = Tensor([], [0, -1])
    with assert_raises(contains="shape size exceeds Int"):
        _ = Tensor([], [Int.MAX, 2])
    var a = Tensor([1, 2], [2], requires_grad=True)
    with assert_raises(contains="untracked"):
        _ = a.as_strided([2], [1])
    with assert_raises(contains="incompatible broadcast"):
        _ = a + Tensor([1, 2, 3], [3])
    with assert_raises(contains="matmul"):
        _ = a @ Tensor([1, 2, 3], [3])
    with assert_raises(contains="tracked scalar"):
        a.backward()
    with assert_raises(contains="tracked scalar"):
        Tensor(1).backward()
    with assert_raises(contains="leaf with a gradient"):
        _ = a.sgd(1)
    with assert_raises(contains="data length"):
        _ = a.reshape([3])


def main() raises:
    test_layer()
    test_broadcast()
    test_graph_lifetime()
    test_relu_special_values()
    test_saved_unary_input()
    test_saved_unary_output()
    test_strided_leaf_assignment()
    test_seeded_backward()
    test_saved_reduction_weights()
    test_indexed_saved_positions()
    test_indexed_write_validation()
    test_matmul_saved_inputs()
    test_decomposition_edges()
    test_errors()
    test_random_errors_and_dropout()
    print("All tensor tests passed.")
