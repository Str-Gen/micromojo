from std.math import isnan
from std.sys import argv
from std.testing import assert_almost_equal, assert_equal, assert_raises
from mojograd import AdamW, GPU, Muon, Tensor
from mojograd.storage import _Buffer


@fieldwise_init
struct Factory:
    var device: Optional[GPU]

    def tensor(
        self,
        var data: List[Float32],
        var shape: List[Int],
        *,
        tracked: Bool = False,
    ) raises -> Tensor:
        if case .Some(device) = self.device:
            return Tensor.on_gpu(device, data, shape^, requires_grad=tracked)
        return Tensor(data^, shape^, requires_grad=tracked)


def check_optimizers(
    factory: Factory, shape: List[Int], expected: List[Float32]
) raises:
    var weights = Muon(
        factory.tensor([1, -2, 0.5, 3, -0.25, 0], shape.copy(), tracked=True),
        lr=0.02,
    )
    var biases = AdamW(factory.tensor([0.5, -1, 2], [3], tracked=True), lr=0.02)
    with assert_raises(contains="backward"):
        weights.step()
    with assert_raises(contains="backward"):
        biases.step()
    var grads: List[List[Float32]] = [
        [0, 0, 0, 0, 0, 0],
        [1, 2, 3, -4, 0, 2],
        [-1, 2, 0.25, 3, 7, -5],
    ]
    for g in grads:
        var w = weights.parameter()
        var b = biases.parameter()
        var loss = (w * factory.tensor(g.copy(), shape.copy())).sum() + (
            b * factory.tensor([g[0], g[1], g[2]], [3])
        ).sum()
        loss.backward()
        weights.step()
        biases.step()
    # Independent tinygrad 0.14.0 reference after three updates.
    var actual = weights.parameter().values()
    for i in range(len(actual)):
        assert_almost_equal(actual[i], expected[i], atol=2e-6)
    var bias = biases.parameter().values()
    var expected_bias: List[Float32] = [0.48572409, -1.03144872, 1.97139466]
    for i in range(3):
        assert_almost_equal(bias[i], expected_bias[i], atol=2e-6)


def test_broadcast(factory: Factory) raises:
    var x = factory.tensor(
        List[Float32](length=257, fill=2), [257, 1], tracked=True
    )
    var b = factory.tensor([1, 2, -1], [3], tracked=True)
    var y = (x * b).reshape([257, 1, 3]).relu()
    var loss = (y * y).sum()
    assert_equal(loss.item(), Float32(5140))
    loss.backward()
    assert_equal(b.grad(), [2056, 4112, 0])
    assert_equal(x.grad(), List[Float32](length=257, fill=20))
    loss.backward()
    assert_equal(b.grad(), [4112, 8224, 0])
    with assert_raises(contains="matrix"):
        _ = Muon(b)


def test_matmul(factory: Factory) raises:
    var x = factory.tensor([1, -2, 3, -2, 3, 1], [2, 3], tracked=True)
    var w = factory.tensor([1, 2, -1, 3, 1, -1], [3, 2], tracked=True)
    var bias = factory.tensor([0.5, 0.25], [2], tracked=True)
    var y = (x @ w + bias).relu()
    (y * y).mean().backward()
    assert_equal(x.grad(), [3.25, -3.25, 3.25, 4.25, 6.375, -2.125])
    assert_equal(w.grad(), [3.25, -4.25, -6.5, 6.375, 9.75, 2.125])
    assert_equal(bias.grad(), [3.25, 2.125])


def test_typed_buffer(factory: Factory) raises:
    var values: List[Int32] = [-2147483648, 16777217, 2147483647]
    var buffer: _Buffer[.int32]
    var empty: _Buffer[.int32]
    if case .Some(device) = factory.device:
        buffer = _Buffer[.int32].upload(device, values)
        empty = _Buffer[.int32].upload(device, [])
    else:
        buffer = _Buffer[.int32](values.copy())
        empty = _Buffer[.int32]([])
    assert_equal(buffer.dtype, DType.int32)
    assert_equal(Bool(empty.device), Bool(factory.device))
    assert_equal(empty.read(), [])
    assert_equal(buffer.read(), values)
    var alias = buffer.copy()
    alias.write_element(1, -16777217)
    assert_equal(buffer.read(), [-2147483648, -16777217, 2147483647])
    with assert_raises(contains="outside storage"):
        empty.write_element(0, 1)


def test_storage_views(factory: Factory) raises:
    var x = factory.tensor([1, 2, 3, 4, 5, 6], [2, 3])
    var view = x.as_strided([2, 2], [1, 3], offset=1)
    assert_equal(view.shares_storage(x), True)
    assert_equal(view.values(), [2, 5, 3, 6])
    assert_equal(view.sum().item(), Float32(16))

    var singleton = view.as_strided([1, 2], [Int.MAX, 1], offset=3)
    var flat = singleton.reshape([2])
    assert_equal(flat.shares_storage(x), True)
    assert_equal(flat.values(), [5, 6])
    assert_equal(flat.as_strided([], [], offset=1).item(), Float32(6))

    var dense = view.reshape([4])
    assert_equal(dense.shares_storage(x), False)
    assert_equal(dense.values(), [2, 5, 3, 6])
    assert_equal(x.as_strided([0], [1], offset=6).values(), [])
    with assert_raises(contains="view exceeds storage"):
        _ = x.as_strided([2, 2], [Int.MAX, 3], offset=1)
    with assert_raises(contains="outside storage"):
        _ = x.as_strided([], [], offset=6)
    with assert_raises(contains="one stride"):
        _ = x.as_strided([2], [])
    with assert_raises(contains="nonnegative"):
        _ = x.as_strided([2], [-1])


def test_empty_tensors(factory: Factory) raises:
    var x = factory.tensor([], [2, 0, 3], tracked=True)
    var bias = factory.tensor([1, 2, 3], [3], tracked=True)
    var y = (x + bias).relu()
    assert_equal(y.shape(), [2, 0, 3])
    assert_equal(y.values(), [])
    assert_equal(y.is_gpu(), Bool(factory.device))
    assert_equal(x.shares_storage(x.reshape([0, 6])), True)
    assert_equal(isnan(y.mean().item()), True)
    var sum = y.sum()
    assert_equal(sum.item(), Float32(0))
    sum.backward()
    assert_equal(x.grad(), [])
    assert_equal(bias.grad(), [0, 0, 0])
    x.zero_grad()
    with assert_raises(contains="gradient is unavailable"):
        _ = x.grad()
    sum.backward()
    assert_equal(x.grad(), [])

    var a = factory.tensor([], [2, 0], tracked=True)
    var b = factory.tensor([], [0, 3], tracked=True)
    var product = a @ b
    assert_equal(product.shape(), [2, 3])
    assert_equal(product.values(), [0, 0, 0, 0, 0, 0])
    product.sum().backward()
    assert_equal(a.grad(), [])
    assert_equal(b.grad(), [])


def main() raises:
    var factory = Factory(None)
    if len(argv()) > 1 and argv()[1] == "gpu":
        factory = Factory(GPU())
        var x = factory.tensor([1], [])
        with assert_raises(contains="same device"):
            _ = x + Tensor(1)
        with assert_raises(contains="same GPU context"):
            _ = x + Tensor.on_gpu(GPU(), [1], [])
    test_typed_buffer(factory)
    test_storage_views(factory)
    test_empty_tensors(factory)
    test_matmul(factory)
    test_broadcast(factory)
    check_optimizers(
        factory,
        [2, 3],
        [
            0.99452132,
            -2.01043057,
            0.46535283,
            2.99796534,
            -0.25934154,
            0.001140056,
        ],
    )
    check_optimizers(
        factory,
        [3, 2],
        [
            0.97414184,
            -2.01543808,
            0.47494572,
            2.97870088,
            -0.26792377,
            -0.002887417,
        ],
    )
    print("Training checks passed.")
