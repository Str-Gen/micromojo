from std.math import isnan
from std.sys import argv
from std.testing import assert_almost_equal, assert_equal, assert_raises
from mojograd import (
    AdamW,
    CustomKernel,
    DeferredTensor,
    Dimension,
    GPU,
    Muon,
    RNG,
    SGD,
    Slice,
    Tensor,
    TinyJit,
    TypedTensor,
    cross_entropy,
    linear,
)
from mojograd.layout import _Layout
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
    var w = factory.tensor(
        [1, -2, 0.5, 3, -0.25, 0], shape.copy(), tracked=True
    )
    var b = factory.tensor([0.5, -1, 2], [3], tracked=True)
    var weights = Muon(w, lr=0.02)
    var biases = AdamW(b, lr=0.02)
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
        var loss = (w * factory.tensor(g.copy(), shape.copy())).sum() + (
            b * factory.tensor([g[0], g[1], g[2]], [3])
        ).sum()
        loss.backward()
        weights.step()
        biases.step()
        weights.zero_grad()
        biases.zero_grad()
    assert_equal(w.is_same(weights.parameter()), True)
    assert_equal(b.is_same(biases.parameter()), True)
    # Independent tinygrad 0.14.0 reference after three updates.
    var actual = w.values()
    for i in range(len(actual)):
        assert_almost_equal(actual[i], expected[i], atol=2e-6)
    var bias = b.values()
    var expected_bias: List[Float32] = [0.48572409, -1.03144872, 1.97139466]
    for i in range(3):
        assert_almost_equal(bias[i], expected_bias[i], atol=2e-6)


def test_optimizer_edges(factory: Factory) raises:
    var scalar = factory.tensor([2], [], tracked=True)
    var empty = factory.tensor([], [0], tracked=True)
    var weight = factory.tensor([1, 2], [2], tracked=True)
    var adam = AdamW([weight.copy(), scalar.copy()], lr=0.25, weight_decay=0.5)
    var powers = adam.optimizer.beta_powers()
    weight.sum().backward()
    with assert_raises(contains="before backward"):
        adam.step()
    assert_equal(weight.values(), [1, 2])
    assert_equal(adam.optimizer.first_moments()[0].values(), [0, 0])
    assert_equal(powers[0].item(), Float32(1))
    assert_equal(powers[1].item(), Float32(1))

    # Scalar AdamW was supported before the multi-parameter interface.
    scalar._scaled(0).backward()
    adam.step()
    assert_equal(scalar.shape(), [])
    assert_equal(scalar.item(), Float32(1.75))
    assert_equal(powers[0].item(), Float32(0.9))

    var packed = SGD([empty.copy()], momentum=0.5, fused=True)
    empty.sum().backward()
    packed.step()
    assert_equal(empty.shape(), [0])
    assert_equal(packed.momentum_buffers()[0].shape(), [0])
    assert_equal(packed.momentum_buffers()[0].values(), [])

    with assert_raises(contains="nonempty first axis"):
        _ = Muon(empty)
    with assert_raises(contains="tracked leaf"):
        _ = SGD([weight.sum()])
    with assert_raises(contains="tracked leaf"):
        _ = SGD([weight.detach()])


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


def test_tan_gradient(factory: Factory) raises:
    # Near pi/2, the reciprocal square amplifies small cosine errors.
    var x = factory.tensor([1.5], [], tracked=True)
    x.tan().backward()
    assert_almost_equal(x.grad()[0], Float32(199.8500445), rtol=1e-6, atol=0)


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

    var flat_view = view.reshape([4])
    assert_equal(flat_view.shares_storage(x), True)
    var dense = flat_view.contiguous()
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


def test_movement_edges(factory: Factory) raises:
    var x = factory.tensor([1, 2, 3, 4, 5, 6], [2, 3], tracked=True)
    var row = x.select(-2, -1).unsqueeze(-1)
    assert_equal(row.shape(), [3, 1])
    assert_equal(row.values(), [4, 5, 6])
    row.sum().backward()
    assert_equal(x.grad(), [0, 0, 0, 1, 1, 1])
    x.zero_grad()
    var empty = x.slice([Slice(1, 0)]).pad([(2, 1), (0, 0)])
    assert_equal(empty.shape(), [3, 3])
    assert_equal(empty.values(), [0, 0, 0, 0, 0, 0, 0, 0, 0])
    empty.sum().backward()
    assert_equal(x.grad(), [0, 0, 0, 0, 0, 0])
    var cropped = x.pad([(-1, 0), (0, 0)], -7)
    assert_equal(cropped.values(), [4, 5, 6])
    assert_equal(cropped.shares_storage(x), True)
    cropped.sum().backward()
    assert_equal(x.grad(), [0, 0, 0, 1, 1, 1])
    assert_equal(x.slice([Slice(step=Int.MIN)]).values(), [4, 5, 6])
    assert_equal(x.reshape([-1, 2]).shape(), [3, 2])
    var undone = x.permute([1, 0]).permute([1, 0]).contiguous()
    assert_equal(undone.shares_storage(x), True)
    assert_equal(undone.values(), x.values())
    assert_equal(x.slice([Slice(1)]).contiguous().shares_storage(x), True)
    with assert_raises(contains="slice step"):
        _ = x.slice([Slice(step=0)])
    with assert_raises(contains="too many slices"):
        _ = x.slice([Slice(), Slice(), Slice()])
    with assert_raises(contains="outside tensor shape"):
        _ = x.select(1, -4)
    with assert_raises(contains="repeats an axis"):
        _ = x.permute([0, 0])
    with assert_raises(contains="incompatible expand"):
        _ = x.expand([3])
    with assert_raises(contains="only one reshape"):
        _ = x.reshape([-1, -1])
    with assert_raises(contains="data length"):
        _ = empty.reshape([0, -1])
    with assert_raises(contains="shrink bounds"):
        _ = x.pad([(-3, 0), (0, 0)])

    var typed = TypedTensor[.int32](
        [1, 16777217, -9, 4], [2, 2], device=factory.device.copy()
    )
    var typed_view = (
        typed.permute([1, 0]).reshape([4]).slice([Slice(1, None, 2)])
    )
    assert_equal(typed_view.values(), [-9, 4])
    assert_equal(typed_view.pad([(1, 1)], -7).values(), [-7, -9, 4, -7])
    assert_equal((typed_view + typed_view).values(), [-18, 8])
    typed_view.set_element(1, 16777219)
    assert_equal(typed.values(), [1, 16777217, -9, 16777219])
    var padded = typed_view.pad([(1, 0)])
    assert_equal(padded.shares_storage(typed), True)
    with assert_raises(contains="cannot write to padding"):
        padded.set_element(0, 5)
    padded.set_element(1, 7)
    assert_equal(typed.values(), [1, 16777217, 7, 16777219])
    var bool_view = TypedTensor[.bool](
        [True, False], [2], device=factory.device.copy()
    )
    assert_equal(bool_view.slice([Slice(step=-1)]).values(), [False, True])
    assert_equal(bool_view.pad([(1, 0)]).values(), [False, True, False])
    var empty_bool = TypedTensor[.bool]([], [0], device=factory.device.copy())
    assert_equal(empty_bool.pad([(1, 1)], True).values(), [True, True])

    var untracked = factory.tensor([2, 3, 4], [3])
    var strided = untracked.slice([Slice(step=-1)])
    var bridged = strided.as_typed()
    var leaf = Tensor.from_typed(bridged, requires_grad=True)
    assert_equal(leaf.shares_storage(untracked), True)
    var loss = (leaf * leaf).sum()
    bridged.set_element(0, 10)
    assert_equal(leaf.values(), [10, 3, 2])
    loss.backward()
    assert_equal(leaf.grad(), [8, 6, 4])
    assert_equal(leaf.sgd(1).values(), [2, -3, -2])


# A full AdamW step captured once and replayed at several batch sizes.
comptime _B1: Float32 = 0.9
comptime _B2: Float32 = 0.999
comptime _EPS: Float32 = 1e-8
comptime _LR: Float32 = 0.01
comptime _WD: Float32 = 0.01


def _leaf(value: Tensor) raises -> Tensor:
    return Tensor.from_typed(value.detach().as_typed(), requires_grad=True)


def _linear_forward(inputs: List[Tensor]) raises -> Tensor:
    return linear(inputs[0], inputs[1])


def _linear_backward(
    index: Int, grad: Tensor, inputs: List[Tensor]
) raises -> Tensor:
    var x = _leaf(inputs[0])
    var w = _leaf(inputs[1])
    var targets: List[Tensor] = [x.copy(), w.copy()]
    return linear(x, w).gradient(targets, grad)[index].copy()


def _labels(value: Tensor) raises -> TypedTensor[.int32]:
    return value.detach().as_typed().cast[.int32]()


def _xent_forward(inputs: List[Tensor]) raises -> Tensor:
    return cross_entropy(inputs[0], _labels(inputs[1]))


def _xent_backward(
    index: Int, grad: Tensor, inputs: List[Tensor]
) raises -> Tensor:
    var logits = _leaf(inputs[0])
    var targets: List[Tensor] = [logits.copy()]
    return cross_entropy(logits, _labels(inputs[1])).gradient(targets, grad)[
        0
    ].copy()


def _scalar(like: DeferredTensor, value: Float32) raises -> DeferredTensor:
    return like._filled(_Layout([], 1), value)


def _captured_adamw_step(
    inputs: List[DeferredTensor], state: List[DeferredTensor]
) raises -> List[DeferredTensor]:
    """state: w1, b1, w2, b2, then their first and second moments, then the
    two beta powers."""
    var lin = CustomKernel("linear", _linear_forward, _linear_backward)
    var xent = CustomKernel("cross_entropy", _xent_forward, _xent_backward)
    ref x = inputs[0]
    var batch = x.shape()[0]
    var h = DeferredTensor.custom_kernel(lin, [x.copy(), state[0].copy()], [batch, 8])
    h = (h + state[1]).relu()
    var logits = DeferredTensor.custom_kernel(
        lin, [h.copy(), state[2].copy()], [batch, 3]
    ) + state[3]
    var loss = DeferredTensor.custom_kernel(
        xent, [logits.copy(), inputs[1].copy()], []
    )
    var params: List[DeferredTensor] = [
        state[0].copy(), state[1].copy(), state[2].copy(), state[3].copy()
    ]
    var grads = loss.gradient(params)
    ref one = state[12]
    var power1 = state[12] * _scalar(one, _B1)
    var power2 = state[13] * _scalar(one, _B2)
    var c1 = (_scalar(one, 1) - power1).reciprocal()
    var c2 = (_scalar(one, 1) - power2).reciprocal()
    for i in range(4):
        ref g = grads[i]
        var first = state[4 + i] * _scalar(one, _B1) + g * _scalar(one, 1 - _B1)
        var second = state[8 + i] * _scalar(one, _B2) + (g * g) * _scalar(
            one, 1 - _B2
        )
        var direction = (first * c1) / ((second * c2).sqrt() + _scalar(
            one, _EPS
        )) + state[i] * _scalar(one, _WD)
        state[i].assign(state[i] - direction * _scalar(one, _LR))
        state[4 + i].assign(first)
        state[8 + i].assign(second)
    state[12].assign(power1)
    state[13].assign(power2)
    return [loss^]


def _batch_mean(
    inputs: List[DeferredTensor], state: List[DeferredTensor]
) raises -> List[DeferredTensor]:
    var rows = inputs[0].shape()[0]
    return [inputs[0].sum() * _scalar(inputs[0], 1 / Float32(rows))]


def test_captured_fallback(factory: Factory) raises:
    # 1/batch is not affine in the batch, so each extent gets its own plan.
    var jit = TinyJit[_batch_mean]([[Dimension("batch", 1, 8)]])
    for rows in [2, 4, 2]:
        var data = List[Float32](length=rows, fill=3)
        var mean = jit([DeferredTensor(factory.tensor(data^, [rows]))])
        assert_equal(mean[0].item(), 3)
    assert_equal(jit.compilation_count(), 2)


def test_captured_adamw(factory: Factory) raises:
    var rng = RNG(7)
    var w1 = Tensor.from_typed(rng.uniform([8, 6], -0.5, 0.5, device=factory.device), requires_grad=True)
    var b1 = Tensor.from_typed(rng.uniform([8], -0.5, 0.5, device=factory.device), requires_grad=True)
    var w2 = Tensor.from_typed(rng.uniform([3, 8], -0.5, 0.5, device=factory.device), requires_grad=True)
    var b2 = Tensor.from_typed(rng.uniform([3], -0.5, 0.5, device=factory.device), requires_grad=True)
    var params: List[Tensor] = [w1.copy(), b1.copy(), w2.copy(), b2.copy()]
    var state = List[DeferredTensor]()
    for p in params:
        state.append(DeferredTensor(p, requires_grad=True))
    for _ in range(2):
        for p in params:
            state.append(DeferredTensor(factory.tensor(List[Float32](length=p.numel(), fill=0), p.shape())))
    state.append(DeferredTensor(factory.tensor([1], [1])))
    state.append(DeferredTensor(factory.tensor([1], [1])))
    var optimizer = AdamW(params, lr=_LR, weight_decay=_WD, b1=_B1, b2=_B2, eps=_EPS)
    var batch = Dimension("batch", 1, 8)
    var jit = TinyJit[_captured_adamw_step](
        [[batch.copy(), Dimension(6)], [batch.copy()]]
    )
    for step, rows in enumerate([5, 3, 7, 4]):
        var x = Tensor.from_typed(rng.uniform([rows, 6], -1, 1, device=factory.device))
        var labels = List[Float32](capacity=rows)
        for r in range(rows):
            labels.append(Float32((r + step) % 3))
        var y = factory.tensor(labels.copy(), [rows])
        var eager_loss = cross_entropy(linear(linear(x, w1, b1.copy()).relu(), w2, b2.copy()), y.as_typed().cast[.int32]())
        eager_loss.backward()
        optimizer.optimizer.step()
        optimizer.optimizer.zero_grad()
        var captured = jit([DeferredTensor(x), DeferredTensor(y)], state)
        assert_almost_equal(captured[0].item(), eager_loss.item(), atol=2e-6)
        for i in range(4):
            var expected = params[i].values()
            var actual = state[i].values()
            for j in range(len(expected)):
                assert_almost_equal(actual[j], expected[j], atol=2e-6)
    # The batch changed three times within its bounds; one plan served all.
    assert_equal(jit.compilation_count(), 1)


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
    test_movement_edges(factory)
    test_tan_gradient(factory)
    test_matmul(factory)
    test_broadcast(factory)
    test_optimizer_edges(factory)
    test_captured_adamw(factory)
    test_captured_fallback(factory)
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
