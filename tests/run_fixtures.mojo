"""Run named differential fixtures through native Mojo."""

from std.sys import argv
from std.math import inf, isnan, nan
from std.testing import assert_equal, assert_false, assert_raises, assert_true
from replay_support import supports_float64

from mojograd import Adam, AdamW, GPU, LAMB, LARS, Muon, OptimizerGroup, RNG
from mojograd import (
    CustomKernel,
    DeferredTensor,
    Dimension,
    GPUExecutionStats,
    inspect_schedule,
    profile_realize,
    realize_all,
    SGD,
    Slice,
    ShardedTensor,
    Tensor,
    TinyJit,
    TypedTensor,
    Variable,
    all_reduce_sum,
)
from mojograd import (
    BatchNorm,
    Conv2d,
    Embedding,
    GroupNorm,
    LayerNorm,
    Linear,
    LSTMCell,
    RMSNorm,
)
from mojograd import ConvTranspose2d, InstanceNorm, LayerNorm2d
from mojograd import (
    binary_crossentropy,
    binary_crossentropy_logits,
    cross_entropy,
    decode_cifar,
    decode_idx,
    nll_loss,
)
from mojograd import (
    scaled_dot_product_attention,
    sparse_categorical_crossentropy,
)


@fieldwise_init
struct TensorInput(Copyable):
    var shape: List[Int]
    var values: List[Float32]


def read_inputs(path: String) raises -> Dict[String, TensorInput]:
    var inputs = Dict[String, TensorInput]()
    with open(path, "r") as file:
        var contents = file.read()
        for line in contents.split("\n"):
            if line.byte_length() == 0:
                continue
            var fields = line.split("\t")
            if len(fields) != 3:
                raise Error(
                    t"expected fixture name, shape and values in {line}"
                )
            var name = String(fields[0])
            if name in inputs:
                raise Error(t"duplicate fixture input {name}")
            var shape = List[Int]()
            var values = List[Float32]()
            if String(fields[1]) != "-":
                for dim in fields[1].split(","):
                    shape.append(Int(String(dim)))
            if String(fields[2]) != "-":
                for value in fields[2].split(","):
                    match String(value):
                        case "inf":
                            values.append(inf[DType.float32]())
                        case "-inf":
                            values.append(-inf[DType.float32]())
                        case "nan":
                            values.append(nan[DType.float32]())
                        case _:
                            values.append(Float32(Float64(String(value))))
            inputs[name] = TensorInput(shape^, values^)
    return inputs^


@fieldwise_init
struct Fixture:
    var name: String
    var inputs: Dict[String, TensorInput]
    var device: Optional[GPU]
    var peer: Optional[GPU]

    def tensor(self, name: String, *, tracked: Bool = False) raises -> Tensor:
        ref input = self.inputs[self.name + "." + name]
        if case .Some(device) = self.device:
            return Tensor.on_gpu(
                device, input.values, input.shape.copy(), requires_grad=tracked
            )
        return Tensor(
            input.values.copy(), input.shape.copy(), requires_grad=tracked
        )

    def emit_tensor[
        dtype: DType, //
    ](
        self,
        name: String,
        shape: List[Int],
        values: List[Scalar[dtype]],
        on_gpu: Bool,
    ):
        var tokens = List[String](capacity=len(values))
        for value in values:
            comptime if dtype == DType.bool:
                tokens.append("true" if Bool(value) else "false")
            elif dtype.is_floating_point():
                var number = value.cast[DType.float64]()
                if isnan(number):
                    tokens.append('"nan"')
                elif number == inf[DType.float64]():
                    tokens.append('"inf"')
                elif number == -inf[DType.float64]():
                    tokens.append('"-inf"')
                else:
                    tokens.append(String(number))
            else:
                tokens.append(String(value))
        var device = "GPU" if on_gpu else "CPU"
        print(
            t'{self.name}.{name}\t{{"shape": {shape}, "dtype": "{dtype}", '
            t'"device": "{device}", "values": [{",".join(tokens)}]}}'
        )

    def emit(self, name: String, tensor: Tensor) raises:
        self.emit_tensor(name, tensor.shape(), tensor.values(), tensor.is_gpu())

    def emit[
        dtype: DType, //
    ](self, name: String, tensor: TypedTensor[dtype]) raises:
        self.emit_tensor(name, tensor.shape(), tensor.values(), tensor.is_gpu())

    def emit_string(self, name: String, value: String):
        print(t'{self.name}.{name}\t"{value}"')

    def emit_gradient(self, name: String, tensor: Tensor) raises:
        var grad = tensor._node[].gradient()
        self.emit_tensor(
            name,
            tensor.shape(),
            grad.read(),
            Bool(grad.buffer.device),
        )

    def emit_bool(self, name: String, value: Bool):
        var encoded = "true" if value else "false"
        print(t"{self.name}.{name}\t{encoded}")


def layer_relu_backward(fixture: Fixture) raises:
    var x = fixture.tensor("x", tracked=True)
    var weight = fixture.tensor("weight", tracked=True)
    var bias = fixture.tensor("bias", tracked=True)
    var y = (x @ weight + bias).relu()
    var loss = (y * y).mean()
    loss.backward()
    fixture.emit("loss", loss)
    fixture.emit_gradient("dx", x)
    fixture.emit_gradient("dw", weight)
    fixture.emit_gradient("db", bias)


def train_sgd(fixture: Fixture) raises:
    var x = fixture.tensor("x")
    var target = fixture.tensor("target")
    var weight = fixture.tensor("weight", tracked=True)
    var bias = fixture.tensor("bias", tracked=True)
    for epoch in range(101):
        var error = (x @ weight + bias).relu() - target
        var loss = (error * error).mean()
        if epoch % 25 == 0:
            fixture.emit(String(t"loss_{epoch}"), loss)
        loss.backward()
        weight = weight.sgd(0.1)
        bias = bias.sgd(0.1)
    fixture.emit("weight", weight)
    fixture.emit("bias", bias)


def train_muon_adamw(fixture: Fixture) raises:
    var x = fixture.tensor("x")
    var target = fixture.tensor("target")
    var weight = fixture.tensor("weight", tracked=True)
    var bias = fixture.tensor("bias", tracked=True)
    var weights = Muon(weight, lr=0.04, weight_decay=0.01)
    var biases = AdamW(bias, lr=0.02)
    var optimizer = OptimizerGroup(
        [
            weights.optimizer.copy(),
            biases.optimizer.copy(),
        ]
    )
    for epoch in range(51):
        var error = (x @ weight + bias).relu() - target
        var loss = (error * error).mean()
        if epoch % 10 == 0:
            fixture.emit(String(t"loss_{epoch}"), loss)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
    fixture.emit("weight", weight)
    fixture.emit("bias", bias)


def optimizer_groups(fixture: Fixture) raises:
    var names = ["classic", "popular", "lars", "lamb", "adam", "adamw"]
    var params = List[Tensor]()
    for _ in range(len(names)):
        params.append(fixture.tensor("initial", tracked=True))
    var other = fixture.tensor("auxiliary", tracked=True)
    var buffer = fixture.tensor("initial")
    var adamw = AdamW(
        [
            params[5].copy(),
            other.copy(),
            buffer.copy(),
            params[5].copy(),
            buffer.copy(),
        ],
        lr=0.125,
        b1=0.5,
        b2=0.75,
        weight_decay=0.2,
    )
    var optimizer = OptimizerGroup(
        [
            SGD(
                [params[0].copy(), other.copy()],
                lr=0.125,
                momentum=0.5,
                weight_decay=0.2,
                nesterov=True,
                classic=True,
            ),
            SGD(
                [params[1].copy()],
                lr=0.125,
                momentum=0.5,
                weight_decay=0.2,
                nesterov=True,
            ),
            LARS(
                [params[2].copy()],
                lr=0.125,
                momentum=0.5,
                weight_decay=0.2,
                tcoef=0.4,
            ),
            LAMB(
                [params[3].copy()], lr=0.125, b1=0.5, b2=0.75, weight_decay=0.2
            ),
            Adam([params[4].copy()], lr=0.125, b1=0.5, b2=0.75),
            adamw.optimizer.copy(),
        ]
    )
    var registered = optimizer.parameters()
    fixture.emit_bool(
        "membership",
        len(registered) == 8
        and registered[0].is_same(params[0])
        and registered[1].is_same(other)
        and registered[2].is_same(params[1])
        and registered[3].is_same(params[2])
        and registered[4].is_same(params[3])
        and registered[5].is_same(params[4])
        and registered[6].is_same(params[5])
        and registered[7].is_same(other),
    )
    var buffers = optimizer.buffers()
    fixture.emit_bool(
        "buffer_membership", len(buffers) == 1 and buffers[0].is_same(buffer)
    )
    # Populate only the first leaf in a multi-parameter optimizer.
    params[0].sum().backward()
    with assert_raises(contains="before backward"):
        optimizer.step()
    fixture.emit_string("missing_gradient", "missing_gradient")
    fixture.emit("after_missing_parameter", params[0])
    fixture.emit("after_missing_velocity", optimizer[0].momentum_buffers()[0])
    var first_moment = optimizer[5].first_moments()[0].copy()
    for step in range(3):
        optimizer.zero_grad()
        with assert_raises(contains="after zero_grad"):
            _ = params[0].grad_tensor()
        if step == 2:
            optimizer[0].set_learning_rate(0.25)
            optimizer[1].set_learning_rate(0.25)
        var seed = fixture.tensor("grad" + String(step))
        for p in params:
            (p * seed).sum().backward()
        var auxiliary_grad: Float32 = 0 if step == 1 else -0.5
        other._scaled(auxiliary_grad).sum().backward()
        if step == 0:
            with assert_raises(contains="training must be enabled"):
                optimizer.step(training=False)
            fixture.emit_string("eval_step", "training_required")
        optimizer.step()
        var suffix = "_" + String(step)
        for i in range(len(names)):
            var name = names[i] + suffix
            fixture.emit(name, params[i])
            if i < 3:
                fixture.emit(
                    "velocity_" + name, optimizer[i].momentum_buffers()[0]
                )
            else:
                fixture.emit("first_" + name, optimizer[i].first_moments()[0])
                fixture.emit("second_" + name, optimizer[i].second_moments()[0])
        fixture.emit("auxiliary" + suffix, other)
        fixture.emit(
            "auxiliary_velocity" + suffix, optimizer[0].momentum_buffers()[1]
        )
        fixture.emit(
            "auxiliary_first" + suffix, optimizer[5].first_moments()[1]
        )
        fixture.emit(
            "auxiliary_second" + suffix, optimizer[5].second_moments()[1]
        )
        fixture.emit_gradient("retained_gradient" + suffix, params[0])
        var powers = optimizer[5].beta_powers()
        fixture.emit("beta1" + suffix, powers[0])
        fixture.emit("beta2" + suffix, powers[1])
    fixture.emit_bool(
        "stable_state_handle",
        first_moment.is_same(optimizer[5].first_moments()[0]),
    )
    fixture.emit("buffer", buffer)


def optimizer_fused(fixture: Fixture) raises:
    var a = fixture.tensor("a", tracked=True)
    var b = fixture.tensor("b", tracked=True)
    var c = fixture.tensor("a", tracked=True)
    var d = fixture.tensor("b", tracked=True)
    var lars = LARS(
        [a.copy(), b.copy()],
        lr=0.125,
        momentum=0.5,
        classic=False,
        weight_decay=0.25,
        tcoef=0.5,
        fused=True,
    )
    var lamb = LAMB(
        [c.copy(), d.copy()],
        lr=0.125,
        b1=0.5,
        b2=0.75,
        weight_decay=0.25,
        fused=True,
    )
    var optimizer = OptimizerGroup([lars.copy(), lamb.copy()])
    for step in range(3):
        optimizer.zero_grad()
        var seed = fixture.tensor("grad" + String(step))
        ((a * seed.sum()).sum() + (b * seed).sum()).backward()
        ((c * seed.sum()).sum() + (d * seed).sum()).backward()
        optimizer.step()
        var suffix = "_" + String(step)
        fixture.emit("lars_a" + suffix, a)
        fixture.emit("lars_b" + suffix, b)
        fixture.emit("lamb_a" + suffix, c)
        fixture.emit("lamb_b" + suffix, d)
        fixture.emit("velocity" + suffix, lars.momentum_buffers()[0])
        fixture.emit("first" + suffix, lamb.first_moments()[0])
        fixture.emit("second" + suffix, lamb.second_moments()[0])
    fixture.emit_bool(
        "one_buffer_per_state",
        len(lars.momentum_buffers()) == 1
        and len(lamb.first_moments()) == 1
        and len(lamb.second_moments()) == 1,
    )
    fixture.emit_bool(
        "original_params",
        lars.parameter(0).is_same(a) and lars.parameter(1).is_same(b),
    )


def optimizer_muon(fixture: Fixture) raises:
    var vector = fixture.tensor("vector", tracked=True)
    var kernel = fixture.tensor("kernel", tracked=True)
    var empty = fixture.tensor("empty", tracked=True)
    var scalar = fixture.tensor("scalar", tracked=True)
    var unprojected = fixture.tensor("unprojected", tracked=True)
    var zero_steps_weight = fixture.tensor("kernel", tracked=True)
    var weights = Muon(
        [vector.copy(), kernel.copy(), empty.copy()],
        lr=0.125,
        weight_decay=0.2,
        momentum=0.5,
        ns_steps=2,
        nesterov=False,
        ns_coefficients=[1.75, -1.25, 0.75, -0.25],
    )
    var no_orthogonalization = Muon(
        unprojected, lr=0.125, weight_decay=0.2, momentum=0, ns_coefficients=[]
    )
    var zero_steps = Muon(
        zero_steps_weight, lr=0.125, weight_decay=0, momentum=0, ns_steps=0
    )
    with assert_raises(contains="nonempty first axis"):
        _ = Muon(scalar)
    fixture.emit_string("scalar_with_polynomial", "invalid_shape")
    with assert_raises(contains="does not support fused"):
        _ = Muon(vector, fused=True)
    fixture.emit_string("fused_muon", "fused_unsupported")
    for step in range(3):
        weights.zero_grad()
        no_orthogonalization.zero_grad()
        zero_steps.zero_grad()
        var seed = fixture.tensor("grad" + String(step))
        (vector * seed.reshape([6])).sum().backward()
        (kernel * seed).sum().backward()
        empty.sum().backward()
        unprojected._scaled(-0.25).sum().backward()
        (zero_steps_weight * seed).sum().backward()
        weights.step()
        no_orthogonalization.step()
        zero_steps.step()
        var suffix = "_" + String(step)
        fixture.emit("vector" + suffix, vector)
        fixture.emit("kernel" + suffix, kernel)
        fixture.emit("empty" + suffix, empty)
        fixture.emit("unprojected" + suffix, unprojected)
        fixture.emit("zero_steps" + suffix, zero_steps_weight)
        var velocity = weights.optimizer.momentum_buffers()
        fixture.emit("vector_velocity" + suffix, velocity[0])
        fixture.emit("kernel_velocity" + suffix, velocity[1])
        fixture.emit("empty_velocity" + suffix, velocity[2])
    fixture.emit_bool(
        "momentum_disabled",
        len(no_orthogonalization.optimizer.momentum_buffers()) == 0,
    )


def empty_view(fixture: Fixture) raises:
    var x = fixture.tensor("x")
    fixture.emit("input", x)
    var view = x.reshape([7, 0])
    fixture.emit("output", view)
    fixture.emit("restored", view.reshape(x.shape()))
    try:
        _ = x.reshape([])
    except error:
        if String(error) != "data length does not match shape":
            raise error
        print('empty_view.invalid_reshape\t"size_mismatch"')
        return
    raise Error("empty reshape to scalar unexpectedly succeeded")


def scalar_roundtrip(fixture: Fixture) raises:
    var scalar = fixture.tensor("x")
    var singleton = scalar.reshape([1, 1])
    var restored = singleton.reshape([])
    fixture.emit("input", scalar)
    fixture.emit("singleton", singleton)
    fixture.emit("output", restored)
    fixture.emit_bool("shared_storage", scalar.shares_storage(restored))


def tensor_metadata(fixture: Fixture) raises:
    var scalar = fixture.tensor("x")
    var empty = scalar.unsqueeze(0).expand([2, 0, 1])
    var view = scalar.expand([2, 1, 3]).permute([2, 1, 0])
    var typed = (
        scalar.as_typed().cast[.int16]().expand([2, 1, 3]).permute([2, 1, 0])
    )
    print(
        t"{fixture.name}.scalar\t{[scalar.ndim(), scalar.numel(), scalar.nbytes()]}"
    )
    print(
        t"{fixture.name}.empty\t{[empty.ndim(), empty.numel(), empty.nbytes()]}"
    )
    print(t"{fixture.name}.shape\t{view.shape()}")
    print(
        t"{fixture.name}.view\t{[view.ndim(), view.numel(), view.nbytes(), view.size(0), view.size(-1)]}"
    )
    print(
        t"{fixture.name}.typed\t{[typed.ndim(), typed.numel(), typed.nbytes(), typed.size(0), typed.size(-1)]}"
    )
    with assert_raises():
        _ = scalar.size(0)
    with assert_raises():
        _ = view.size(-4)
    with assert_raises():
        _ = typed.size(3)
    with assert_raises():
        _ = scalar.expand([Int.MAX]).nbytes()
    fixture.emit_string("bad_scalar_axis", "error")
    fixture.emit_string("bad_negative_axis", "error")
    fixture.emit_string("bad_positive_axis", "error")


def tensor_creation(fixture: Fixture) raises:
    ref device = fixture.device
    fixture.emit(
        "ascending", TypedTensor[.float32].linspace(5, 10, 30, device=device)
    )
    fixture.emit(
        "descending",
        TypedTensor[.float32].linspace(5.5, -5.5, 10, device=device),
    )
    fixture.emit(
        "integer", TypedTensor[.int32].linspace(5, -5, 20, device=device)
    )
    fixture.emit(
        "half", TypedTensor[.float16].linspace(-2, 2, 5, device=device)
    )
    fixture.emit(
        "empty", TypedTensor[.float32].linspace(1, 9, 0, device=device)
    )
    if supports_float64(device):
        fixture.emit(
            "singleton",
            TypedTensor[.float64].linspace(1.0000000001, 9, 1, device=device),
        )
    fixture.emit("square_eye", TypedTensor[.float32].eye(3, device=device))
    fixture.emit("wide_eye", TypedTensor[.bool].eye(2, 5, device=device))
    fixture.emit("tall_eye", TypedTensor[.int16].eye(3, 2, device=device))
    fixture.emit("empty_eye", TypedTensor[.int32].eye(3, 0, device=device))
    with assert_raises():
        _ = TypedTensor[.float32].linspace(0, 1, -1, device=device)
    with assert_raises():
        _ = TypedTensor[.bool].linspace(0, 1, 0, device=device)
    with assert_raises():
        _ = TypedTensor[.float32].eye(0, -1, device=device)
    fixture.emit_string("bad_steps", "error")
    fixture.emit_string("bad_dtype", "error")
    fixture.emit_string("bad_eye", "error")


def tensor_hashing(fixture: Fixture) raises:
    ref device = fixture.device
    var abc = TypedTensor[.uint8]([97, 98, 99], [3], device=device)
    fixture.emit("abc", abc.keccak())
    fixture.emit("custom", abc.keccak(136, 1))
    for preset in [
        (String("sha3_224"), 144),
        (String("sha3_256"), 136),
        (String("shake_128"), 168),
    ]:
        var mode = preset[0]
        var rate = preset[1]
        for width in [rate - 1, rate, rate + 1]:
            var bytes = List[UInt8](capacity=2 * width)
            for i in range(2 * width):
                bytes.append(UInt8(i * 13 + i // width))
            var rows = TypedTensor[.uint8](bytes^, [2, width], device=device)
            var reversed = rows.slice([Slice(), Slice(step=-1)])
            fixture.emit(String(t"{mode}_{width}"), reversed.keccak(mode))
    var empty = TypedTensor[.uint8].zeros([2, 0], device=device)
    fixture.emit("empty", empty.keccak())
    fixture.emit(
        "empty_batch", TypedTensor[.uint8].zeros([0, 3], device=device).keccak()
    )
    fixture.emit("tree_empty", empty.hash())
    var words = TypedTensor[.int32]([0x11223344, -1], [2], device=device)
    fixture.emit("tree_words", words.slice([Slice(step=-1)]).hash())
    var size = (1 << 20) + 17
    var pattern = List[UInt8](capacity=size)
    for i in range(size):
        pattern.append(UInt8(i))
    fixture.emit(
        "tree_two_chunks",
        TypedTensor[.uint8](pattern^, [size], device=device).hash(),
    )
    with assert_raises():
        _ = abc.keccak("unknown")
    with assert_raises():
        _ = abc.keccak(0, 6)
    with assert_raises():
        _ = words.keccak()
    with assert_raises():
        _ = abc.select(0, 0).keccak()
    fixture.emit_string("bad_arguments", "error")


def transposed_offset_view(fixture: Fixture) raises:
    var x = fixture.tensor("x")
    var view = x.as_strided([2, 2], [1, 3], offset=1)
    fixture.emit("input", x)
    fixture.emit("view", view)
    fixture.emit_bool("shared_storage", x.shares_storage(view))

    view.set_element(2, 13)
    fixture.emit("base_after_view_write", x)
    x.set_element(4, -7)
    fixture.emit("view_after_base_write", view)


def chain(x: Tensor) raises -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    var cut = x.slice([Slice(), Slice(1, 3)])
    var permuted = cut.permute([-1, -2])
    var expanded = permuted.expand([2, -1, -1])
    var shaped = expanded.reshape([4, -1]).realize()
    return (cut^, permuted^, expanded^, shaped^)


def movement_chain(fixture: Fixture) raises:
    var x = fixture.tensor("x").realize()
    var views = chain(x)
    ref shaped = views[3]
    var reordered = x.permute([1, 0]).permute([1, 0]).contiguous().realize()
    var dense = shaped.contiguous().realize()
    fixture.emit("slice", views[0])
    fixture.emit("permuted", views[1])
    fixture.emit("expanded", views[2])
    fixture.emit("reshaped", shaped)
    fixture.emit("contiguous", dense)

    var tracked = fixture.tensor("x", tracked=True)
    var tracked_views = chain(tracked)
    (tracked_views[3].contiguous() * fixture.tensor("weights")).sum().backward()
    fixture.emit_gradient("gradient", tracked)

    shaped.set_element(7, 19)
    fixture.emit("base_after_view_write", x)
    fixture.emit("view_after_view_write", shaped)
    fixture.emit("dense_after_view_write", dense)
    x.set_element(10, -5)
    fixture.emit("view_after_base_write", shaped)
    fixture.emit("reordered_after_base_write", reordered)
    dense.set_element(0, 23)
    fixture.emit("base_after_dense_write", x)
    fixture.emit("view_after_dense_write", shaped)
    fixture.emit("dense_after_dense_write", dense)


def padding(x: Tensor) raises -> Tuple[Tensor, Tensor, Tensor]:
    var stepped = x.slice([Slice(), Slice(step=-2)])
    var padded = stepped.pad([(1, 0), (2, 0)]).realize()
    var shifted = stepped.pad([(-1, 2), (1, 1)], -3).realize()
    return (stepped^, padded^, shifted^)


def movement_padding(fixture: Fixture) raises:
    var x = fixture.tensor("x").realize()
    var views = padding(x)
    fixture.emit("stepped", views[0])
    fixture.emit("zero", views[1])
    fixture.emit("constant", views[2])

    var tracked = fixture.tensor("x", tracked=True)
    var tracked_views = padding(tracked)
    (
        (tracked_views[1].contiguous() + tracked_views[2])
        * fixture.tensor("weights")
    ).sum().backward()
    fixture.emit_gradient("gradient", tracked)
    x.set_element(7, 21)
    fixture.emit("zero_after_base_write", views[1])
    fixture.emit("constant_after_base_write", views[2])


def elementwise_backward(fixture: Fixture) raises:
    var x = fixture.tensor("x", tracked=True)
    var y = fixture.tensor("y", tracked=True)
    var weights = fixture.tensor("weights")
    var view = x.slice([Slice(), Slice(step=-1)]).permute([1, 0])
    var numerator = (
        view.sin()
        + view.cos()
        + view.exp()
        + view.exp2()
        + view.log()
        + view.log2()
        + view.sqrt()
        + view.tan()
        + view.rsqrt()
        + (-view).square()
    )
    var output = numerator / y
    var loss = (output * weights).sum()
    loss.backward()
    fixture.emit("output", output)
    fixture.emit("loss", loss)
    fixture.emit_gradient("dx", x)
    fixture.emit_gradient("dy", y)


def axis_sum(fixture: Fixture) raises:
    var x = fixture.tensor("x", tracked=True)
    var output = x.sum(-1, keepdim=True)
    output.backward(fixture.tensor("seed"))
    fixture.emit("output", output)
    fixture.emit_gradient("dx", x)
    fixture.emit("other_axis", x.sum(0, keepdim=True))
    with assert_raises(contains="axis is outside tensor rank"):
        _ = x.sum(2)
    fixture.emit_string("invalid_axis", "axis_out_of_range")


def axis_reductions(fixture: Fixture) raises:
    var x = fixture.tensor("x", tracked=True)
    var view = x.slice([Slice(), Slice(step=-1)]).permute([1, 0, 2])
    var axes: List[Int] = [-1, 0]
    var peak = view.max(axes).unsqueeze(-1)
    peak.backward(fixture.tensor("seed"))
    var empty = fixture.tensor("empty")
    fixture.emit("sum", view.sum(axes, keepdim=True))
    fixture.emit("none", view.sum(axes=[]))
    fixture.emit("mean", view.mean(axes))
    fixture.emit("min", view.min(axes))
    fixture.emit("variance", view.variance(axes, correction=1))
    fixture.emit("std", view.std(axes, keepdim=True, correction=0))
    fixture.emit("max", peak)
    fixture.emit_gradient("dx", x)
    x.zero_grad()
    view.variance(axes, correction=1).unsqueeze(-1).backward(
        fixture.tensor("seed")
    )
    fixture.emit_gradient("dvariance", x)
    fixture.emit("empty_sum", empty.sum(1))
    fixture.emit("empty_mean", empty.mean(1))
    fixture.emit("empty_min", empty.min(1))
    fixture.emit("empty_max", empty.max(1))
    fixture.emit("empty_output", empty.sum(0, keepdim=True))
    fixture.emit("empty_variance", empty.variance(1))
    fixture.emit(
        "singleton_variance", view.slice([Slice(), Slice(stop=1)]).variance(1)
    )
    var scalar = Tensor.from_typed(
        TypedTensor[DType.float32].scalar(7, device=fixture.device)
    )
    fixture.emit("scalar_sum", scalar.sum(-1))
    with assert_raises(contains="duplicate reduction axis"):
        _ = view.sum(axes=[0, -3])
    fixture.emit_string("duplicate_axis", "duplicate_axis")


def reduction_backward(fixture: Fixture) raises:
    var x = fixture.tensor("x", tracked=True)
    var product = x.prod(-1)
    product.backward(fixture.tensor("seed"))
    fixture.emit("prod", product)
    fixture.emit_gradient("dprod", x)
    x.zero_grad()
    var scan = x.slice([Slice(), Slice(step=-1)]).permute([1, 0]).cumsum(0)
    scan.backward(fixture.tensor("scan_seed"))
    fixture.emit("scan", scan)
    fixture.emit_gradient("dscan", x)
    fixture.emit("empty_prod", x.slice([Slice(), Slice(stop=0)]).prod(-1))


def stable_normalization(fixture: Fixture) raises:
    var x = fixture.tensor("x", tracked=True)
    var special = fixture.tensor("special")
    var empty = fixture.tensor("empty")
    var probabilities = x.softmax(-1)
    probabilities.backward(fixture.tensor("seed"))
    fixture.emit("softmax", probabilities)
    fixture.emit("log_softmax", x.log_softmax(-1))
    fixture.emit("logsumexp", x.logsumexp(axes=[-1, 0], keepdim=True))
    fixture.emit_gradient("dx", x)
    fixture.emit("special_softmax", special.softmax(-1))
    fixture.emit("special_log_softmax", special.log_softmax(-1))
    fixture.emit("special_logsumexp", special.logsumexp(-1))
    fixture.emit("empty_softmax", empty.softmax(1))
    fixture.emit("empty_logsumexp", empty.logsumexp(1))


def typed_reductions(fixture: Fixture) raises:
    var x = fixture.tensor("x").as_typed()
    var signed = x.cast[DType.int8]()
    var unsigned = x.abs().cast[DType.uint8]()
    var flags = signed.gt(
        TypedTensor[DType.int8].scalar(0, device=fixture.device)
    )
    var empty = fixture.tensor("empty").as_typed().cast[DType.bool]()
    var half = fixture.tensor("half").as_typed().cast[DType.float16]()
    fixture.emit("signed_sum", signed.sum(-1, keepdim=True))
    fixture.emit("unsigned_sum", unsigned.sum(-1))
    fixture.emit("signed_prod", signed.prod(-1))
    fixture.emit("wide_prod", signed.prod_as[DType.int32]([-1]))
    fixture.emit("explicit_sum", signed.sum_as[DType.int16]([-1]))
    fixture.emit("bool_sum", flags.sum(0))
    fixture.emit("bool_prod", flags.prod(0))
    fixture.emit("any", signed.any(0))
    fixture.emit("all", flags.all(-1, keepdim=True))
    fixture.emit("empty_any", empty.any(-1))
    fixture.emit("empty_all", empty.all(-1))
    fixture.emit("empty_prod", empty.prod(-1))
    fixture.emit("half_sum", half.sum(-1))
    fixture.emit("half_mean", half.mean(-1))
    fixture.emit("integer_mean", signed.mean(-1))


def scans_ordering(fixture: Fixture) raises:
    var x = fixture.tensor("x").as_typed().cast[DType.int8]().permute([1, 0])
    var empty = fixture.tensor("empty").as_typed()
    var low = x.cummin(0)
    var high = x.cummax(-2)
    var ascending = x.sort(0)
    var top = x.topk(3, 0)
    var bottom = x.topk(3, 0, largest=False)
    var zero = x.topk(0, 0)
    fixture.emit("cumsum", x.cumsum(-2))
    fixture.emit("cumprod", x.cumprod(-2))
    fixture.emit("low", low[0])
    fixture.emit("low_idx", low[1])
    fixture.emit("high", high[0])
    fixture.emit("high_idx", high[1])
    fixture.emit("ascending", ascending[0])
    fixture.emit("ascending_idx", ascending[1])
    fixture.emit("descending_idx", x.argsort(0, descending=True))
    fixture.emit("top", top[0])
    fixture.emit("top_idx", top[1])
    fixture.emit("bottom", bottom[0])
    fixture.emit("bottom_idx", bottom[1])
    fixture.emit("zero", zero[0])
    fixture.emit("zero_idx", zero[1])
    fixture.emit("argmax", x.argmax(0, keepdim=True))
    fixture.emit("argmin", x.argmin(0))
    fixture.emit("flat_argmin", x.argmin())
    fixture.emit("empty_argmax", empty.argmax(1))
    fixture.emit("empty_scan", empty.cumsum(1))
    with assert_raises(contains="outside axis length"):
        _ = x.topk(6, 0)
    with assert_raises(contains="not supported"):
        _ = x.topk(1, sorted_=False)
    fixture.emit_string("invalid_count", "out_of_range")
    fixture.emit_string("unsorted", "unsupported")


def indexed_reads(fixture: Fixture) raises:
    var x = fixture.tensor("x", tracked=True)
    var view = x.slice([Slice(), Slice(), Slice(step=-1)]).permute([1, 0, 2])
    var rows = fixture.tensor("rows").as_typed().cast[.int32]()
    var cols = fixture.tensor("cols").as_typed().cast[.int32]()
    var output = view.index([0, -1], [rows.copy(), cols.copy()])
    output.backward(fixture.tensor("seed"))
    fixture.emit("separated", output)
    fixture.emit_gradient("dx", x)
    fixture.emit_gradient("dview", view)
    fixture.emit("adjacent", view.index([1, -1], [rows.copy(), cols.copy()]))
    fixture.emit(
        "separated_after_prefix",
        view.unsqueeze(0).index([1, -1], [rows.copy(), cols.copy()]),
    )
    var empty = rows.slice([Slice(0, 0)])
    fixture.emit("empty", view.index([0], [empty^]))


def gather_mask(fixture: Fixture) raises:
    var x = fixture.tensor("x", tracked=True)
    var view = x.slice([Slice(), Slice(step=-1)])
    var index = fixture.tensor("index").as_typed().cast[.int64]()
    var mask = fixture.tensor("mask").as_typed().cast[.bool]()
    var gather = view.gather(-1, index)
    gather.backward(fixture.tensor("seed"))
    fixture.emit("gather", gather)
    fixture.emit_gradient("dgather", x)
    x.zero_grad()
    var masked = view.masked_select(mask, 6, -9)
    var seed = fixture.tensor("seed").reshape([8]).slice([Slice(0, 6)])
    masked.backward(seed)
    fixture.emit("masked_fixed", masked)
    fixture.emit_gradient("dmask", x)
    fixture.emit("masked", view.masked_select(mask))
    fixture.emit("masked_truncated", view.masked_select(mask, 2))
    fixture.emit("masked_zero_length", view.masked_select(mask, 0))
    fixture.emit(
        "masked_none_true",
        view.masked_select(mask.logical_not().bitwise_and(mask)),
    )

    with assert_raises(contains="integer dtype"):
        _ = view.gather(-1, fixture.tensor("index").as_typed())
    fixture.emit_string("invalid_index_dtype", "non_integer_index")
    with assert_raises(contains="bool mask"):
        _ = view.masked_select(index)
    fixture.emit_string("invalid_mask_dtype", "non_bool_mask")


def indexed_writes(fixture: Fixture) raises:
    var x = fixture.tensor("x")
    var snapshot = x.index(
        [0],
        [
            fixture.tensor("index").as_typed().cast[.int32](),
        ],
    )
    x.slice([Slice(), Slice(1)]).assign(x.slice([Slice(), Slice(0, -1)]))
    fixture.emit("after_overlap", x)
    var alias = x.permute([1, 0])
    var indices = fixture.tensor("index").as_typed().cast[.int32]()
    alias.set_index([-1], [indices^], fixture.tensor("values"))
    fixture.emit("after_duplicates", x)
    fixture.emit("view_after_duplicates", alias)
    fixture.emit("read_snapshot", snapshot)
    with assert_raises(contains="expand"):
        x.assign(fixture.tensor("values").reshape([4, 1]))
    fixture.emit_string("invalid_write", "incompatible_shape")
    fixture.emit("after_invalid", x)


def scatter_updates(fixture: Fixture) raises:
    var base = fixture.tensor("base", tracked=True)
    var source = fixture.tensor("source", tracked=True)
    var index = fixture.tensor("index").as_typed().cast[.int32]()
    var seed = fixture.tensor("seed")
    var overwrite = base.scatter(-1, index, source)
    overwrite.backward(seed)
    fixture.emit("overwrite", overwrite)
    fixture.emit_gradient("dbase_overwrite", base)
    fixture.emit_gradient("dsource_overwrite", source)
    base.zero_grad()
    source.zero_grad()
    var sum = base.scatter_sum(-1, index, source, include_self=False)
    sum.backward(seed)
    fixture.emit("sum", sum)
    fixture.emit_gradient("dbase_sum", base)
    fixture.emit_gradient("dsource_sum", source)
    fixture.emit("sum_with_base", base.scatter_sum(-1, index, source))
    var ints = fixture.tensor("base").as_typed().cast[.int8]()
    var narrowed = fixture.tensor("source").as_typed().cast[.int8]()
    var scaled = narrowed * TypedTensor[.int8].scalar(
        10, device=fixture.device.copy()
    )
    fixture.emit("typed_sum", ints.scatter_sum(-1, index, scaled.cast[.int8]()))


def concat_split(fixture: Fixture) raises:
    var left = fixture.tensor("left", tracked=True)
    var right = fixture.tensor("right", tracked=True)
    var reversed_left = left.slice([Slice(), Slice(step=-1)])
    var output = reversed_left.cat(right, -1)
    var sizes: List[Int] = [2, 0, 3]
    var parts = output.split(sizes, -1)
    var joined = parts[2].cat(parts[0], -1)
    joined.backward(fixture.tensor("seed"))
    fixture.emit("cat", output)
    fixture.emit("empty", parts[1])
    fixture.emit("rejoined", joined)
    fixture.emit_gradient("dleft", left)
    fixture.emit_gradient("dright", right)
    var alias = fixture.tensor("left").as_typed().cast[.int32]()
    var typed = alias.cat(fixture.tensor("right").as_typed().cast[.int16](), -1)
    var slices = typed.split(2, -1)
    fixture.emit("typed_cat", typed)
    fixture.emit("remainder", slices[2])
    slices[0].set_element(0, 31)
    fixture.emit("after_view_write", typed)
    fixture.emit("cat_source_after", alias)


def stored_parameter(fixture: Fixture) raises:
    var stored = fixture.tensor("weight", tracked=True)
    var optimizer = AdamW(stored, lr=0.02)
    fixture.emit("before", stored)
    (stored * fixture.tensor("gradient")).sum().backward()
    optimizer.step()
    var registered = optimizer.parameter()
    fixture.emit("stored", stored)
    fixture.emit("registered", registered)
    fixture.emit_bool("same_handle", stored.is_same(registered))


def gradient_seeds(fixture: Fixture) raises:
    var x = fixture.tensor("x", tracked=True)
    var unused = fixture.tensor("unused", tracked=True)
    var square = x.square()
    with assert_raises(contains="explicit gradient seed"):
        _ = square.gradient([x.copy()])
    var gradients = square.gradient(
        [x.copy(), unused.copy(), x.copy()], fixture.tensor("seed")
    )
    fixture.emit("seeded", gradients[0])
    fixture.emit("unused", gradients[1])
    fixture.emit("duplicate", gradients[2])
    fixture.emit(
        "scalar_seeded",
        square.sum().gradient([x.copy()], fixture.tensor("scalar_seed"))[0],
    )
    fixture.emit_string("seed_error", "scalar_seed_required")
    with assert_raises(contains="gradient is unavailable"):
        _ = x.grad()
    fixture.emit_bool("functional_is_pure", True)


def gradient_repeated(fixture: Fixture) raises:
    var x = fixture.tensor("x", tracked=True)
    var shared = x.square()
    var loss = (shared.square() + shared).sum()
    loss.backward()
    var first = x.grad_tensor()
    var first_shared = shared.grad_tensor()
    fixture.emit("first_leaf", first)
    fixture.emit("first_shared", first_shared)
    loss.backward()
    fixture.emit("second_leaf", first)
    fixture.emit("second_shared", first_shared)
    fixture.emit("second_output", loss.grad_tensor())
    fixture.emit_bool("same_leaf_grad", first.is_same(x.grad_tensor()))
    fixture.emit_bool(
        "same_shared_grad", first_shared.is_same(shared.grad_tensor())
    )
    x.zero_grad()
    loss.backward()
    fixture.emit("reset_leaf", x.grad_tensor())
    fixture.emit("old_grad", first)
    fixture.emit("third_shared", first_shared)
    fixture.emit_bool("reset_identity", not first.is_same(x.grad_tensor()))


def gradient_higher(fixture: Fixture) raises:
    var scalar = fixture.tensor("scalar", tracked=True)
    var cubic = (
        (scalar.square() * scalar).sum().gradient([scalar.copy()])[0].copy()
    )
    fixture.emit("cubic", cubic)
    fixture.emit("cubic_second", cubic.sum().gradient([scalar.copy()])[0])
    var x = fixture.tensor("matrix", tracked=True)
    var seed = fixture.tensor("seed", tracked=True)
    var first = (x @ x).square().gradient([x.copy()], seed)[0].copy()
    var second = first.sum().gradient([x.copy(), seed.copy()])
    fixture.emit("first", first)
    fixture.emit("second", second[0])
    fixture.emit("seed_grad", second[1])

    var values = fixture.tensor("product", tracked=True)
    var dproduct = (
        values.prod(1)
        .gradient([values.copy()], fixture.tensor("product_seed"))[0]
        .copy()
    )
    fixture.emit("dproduct", dproduct)
    fixture.emit("ddproduct", dproduct.sum().gradient([values.copy()])[0])

    var signal = fixture.tensor("signal", tracked=True)
    var view = signal.slice([Slice(step=-1)]).pad([(1, 0)]).cumsum()
    var indices = fixture.tensor("indices").as_typed().cast[.int32]()
    var indexed = view.index([0], [indices^])
    var dsignal = indexed.square().sum().gradient([signal.copy()])[0].copy()
    fixture.emit("dsignal", dsignal)
    fixture.emit("ddsignal", dsignal.sum().gradient([signal.copy()])[0])


def detach_assign(fixture: Fixture) raises:
    var x = fixture.tensor("x", tracked=True)
    var detached = x.detach()
    var cloned = x.clone()
    var loss = (x * detached + cloned).sum()
    fixture.emit_bool("distinct_handle", not detached.is_same(x))
    fixture.emit_bool("shared_storage", detached.shares_storage(x))
    detached.slice([Slice(), Slice(1)]).assign(fixture.tensor("update"))
    var gradients = loss.gradient([x.copy(), cloned.copy()])
    fixture.emit("dx", gradients[0])
    fixture.emit("dclone", gradients[1])
    fixture.emit("view_write", x)
    fixture.emit("clone_after_write", cloned)
    x.assign(x)
    fixture.emit_bool("self_assign", x.is_same(x.copy()))
    x.assign(fixture.tensor("row"))
    fixture.emit("broadcast_write", x)
    fixture.emit("detached_after_write", detached)


def tied_parameter(fixture: Fixture) raises:
    var x = fixture.tensor("x", tracked=True)
    var weight = fixture.tensor("weight", tracked=True)
    var target = fixture.tensor("target")
    var optimizer = AdamW(weight, lr=0.02)
    fixture.emit_bool("same_handle", weight.is_same(optimizer.parameter()))
    for step in range(3):
        optimizer.zero_grad()
        x.zero_grad()
        var output = x @ weight + weight @ x
        var loss = (output - target).square().sum()
        loss.backward()
        var stored_grad = weight.grad_tensor()
        var input_grad = x.grad_tensor()
        optimizer.step()
        fixture.emit(String(t"output_{step}"), output)
        fixture.emit(String(t"loss_{step}"), loss)
        fixture.emit(String(t"dx_{step}"), x.grad_tensor())
        fixture.emit(String(t"dw_{step}"), weight.grad_tensor())
        fixture.emit(String(t"weight_{step}"), weight)
        fixture.emit_bool(
            String(t"retained_grad_{step}"),
            stored_grad.is_same(weight.grad_tensor()),
        )
        fixture.emit_bool(
            String(t"retained_weight_{step}"),
            weight.is_same(optimizer.parameter()),
        )
        optimizer.zero_grad()
        x.zero_grad()
        loss.backward()
        assert_equal(weight.grad(), stored_grad.values())
        assert_equal(x.grad(), input_grad.values())
        fixture.emit(String(t"replay_dw_{step}"), weight.grad_tensor())
        fixture.emit(String(t"replay_dx_{step}"), x.grad_tensor())


def matmul_vectors(fixture: Fixture) raises:
    var a = fixture.tensor("a", tracked=True)
    var b = fixture.tensor("b", tracked=True)
    var dot = a.dot(b)
    dot.backward()
    fixture.emit("dot", dot)
    fixture.emit_gradient("da", a)
    fixture.emit_gradient("db", b)

    var matrix = fixture.tensor("batch", tracked=True)
    var vector = fixture.tensor("b", tracked=True)
    var rows = matrix @ vector
    rows.backward(fixture.tensor("seed"))
    fixture.emit("rows", rows)
    fixture.emit_gradient("drows_matrix", matrix)
    fixture.emit_gradient("drows_vector", vector)

    matrix = fixture.tensor("batch", tracked=True)
    vector = fixture.tensor("a", tracked=True)
    var columns = vector @ matrix
    columns.backward(fixture.tensor("seed"))
    fixture.emit("columns", columns)
    fixture.emit_gradient("dcolumns_matrix", matrix)
    fixture.emit_gradient("dcolumns_vector", vector)
    with assert_raises(contains="matmul"):
        _ = dot @ a
    fixture.emit_string("scalar_error", "invalid_rank")


def matmul_broadcast(fixture: Fixture) raises:
    var a = fixture.tensor("a", tracked=True)
    var b = fixture.tensor("b", tracked=True)
    var left = a.slice([Slice(), Slice(), Slice(step=-1)]).permute([0, 1, 3, 2])
    var output = left @ b
    output.backward(fixture.tensor("seed"))
    fixture.emit("output", output)
    fixture.emit_gradient("da", a)
    fixture.emit_gradient("db", b)
    var invalid = b.reshape([3, 1, 5, 3])
    with assert_raises(contains="incompatible broadcast"):
        _ = left @ invalid
    fixture.emit_string("batch_error", "incompatible_batch")
    with assert_raises(contains="inner dimensions"):
        _ = b @ b
    fixture.emit_string("inner_error", "incompatible_inner")


def matmul_empty(fixture: Fixture) raises:
    var a = fixture.tensor("a", tracked=True)
    var b = fixture.tensor("b", tracked=True)
    var output = a @ b
    output.sum().backward()
    fixture.emit("zero_inner", output)
    fixture.emit_gradient("da", a)
    fixture.emit_gradient("db", b)

    var empty = fixture.tensor("no_batches", tracked=True)
    var singleton = fixture.tensor("singleton", tracked=True)
    var empty_batches = empty @ singleton
    empty_batches.sum().backward()
    fixture.emit("empty_batches", empty_batches)
    fixture.emit_gradient("dempty", empty)
    fixture.emit_gradient("dsingleton", singleton)

    var matrix = fixture.tensor("matrix", tracked=True)
    var zero_cols = matrix @ fixture.tensor("zero_cols")
    zero_cols.sum().backward()
    fixture.emit("empty_columns", zero_cols)
    fixture.emit_gradient("dmatrix", matrix)


def einsum(fixture: Fixture) raises:
    var a = fixture.tensor("a", tracked=True)
    var b = fixture.tensor("b", tracked=True)
    var output = Tensor.einsum(
        "...ik,kj,...lj->...il", [a.copy(), b.copy(), a.copy()]
    )
    output.backward(fixture.tensor("seed"))
    fixture.emit("output", output)
    fixture.emit_gradient("da", a)
    fixture.emit_gradient("db", b)

    var square = fixture.tensor("square", tracked=True)
    var scale = fixture.tensor("scale", tracked=True)
    var trace = Tensor.einsum(" ...ii , -> ", [square.copy(), scale.copy()])
    trace.backward()
    fixture.emit("trace", trace)
    fixture.emit_gradient("dsquare", square)
    fixture.emit_gradient("dscale", scale)
    fixture.emit("implicit", Tensor.einsum("...ji", [square.copy()]))
    fixture.emit("diagonal", Tensor.einsum("...ii->i...", [square.copy()]))
    with assert_raises(contains="dimensions"):
        _ = Tensor.einsum("...ij,ij", [a.copy(), b.copy()])
    fixture.emit_string("label_error", "incompatible_label")


def qr(fixture: Fixture) raises:
    var a = fixture.tensor("a").slice([Slice(), Slice(step=-1)])
    var factors = a.qr()
    fixture.emit("input", a)
    fixture.emit("q", factors[0])
    fixture.emit("r", factors[1])


def svd(fixture: Fixture) raises:
    var a = fixture.tensor("a").permute([0, 2, 1])
    var full = a.svd()
    fixture.emit("input", a)
    fixture.emit("u", full[0])
    fixture.emit("s", full[1])
    fixture.emit("vt", full[2])
    var thin = a.svd(full_matrices=False)
    fixture.emit("thin_u", thin[0])
    fixture.emit("thin_s", thin[1])
    fixture.emit("thin_vt", thin[2])


def random_streams(fixture: Fixture) raises:
    var rng = RNG(1337)
    var device = fixture.device.copy()
    fixture.emit("first", rng.rand([20], device=device))
    fixture.emit("second", rng.rand([20], device=device))
    rng.manual_seed(1337)
    fixture.emit("reseeded", rng.rand([20], device=device))
    fixture.emit("empty", rng.rand([2, 0, 3], device=device))
    fixture.emit("scalar", rng.rand([], device=device))
    fixture.emit("float16", rng.rand[.float16]([3], device=device))
    fixture.emit("bfloat16", rng.rand[.bfloat16]([3], device=device))
    if supports_float64(device):
        fixture.emit("float64", rng.rand[.float64]([3], device=device))
    var base = TypedTensor[.float32].ones([3, 2], device=device).permute([1, 0])
    fixture.emit("like", rng.rand_like(base))

    # Exercise the independent GPU counter without requiring a GPU for
    # this part of the replay. All other draws use the requested device.
    rng.manual_seed(-1)
    fixture.emit("negative_seed", rng.rand([5], device=device))
    rng.manual_seed(-1)
    fixture.emit(
        "first_device",
        TypedTensor[.float32](
            rng._uniform_values[.float32](3, Bool(device)), [3], device=device
        ),
    )
    fixture.emit(
        "second_device",
        TypedTensor[.float32](
            rng._uniform_values[.float32](3, not Bool(device)),
            [3],
            device=device,
        ),
    )
    fixture.emit("other_next", rng.rand([3], device=device))
    fixture.emit(
        "primary_next",
        TypedTensor[.float32](
            rng._uniform_values[.float32](3, not Bool(device)),
            [3],
            device=device,
        ),
    )

    rng.manual_seed(1337)
    _ = rng.rand([0], device=device)
    var offset = (UInt64(7) << 32) | UInt64(0xFFFFFFFE)
    if device:
        rng._gpu.offset = offset
    else:
        rng._cpu.offset = offset
    fixture.emit("before_carry", rng.rand([3], device=device))
    fixture.emit("after_carry", rng.rand([2], device=device))


def random_initializers(fixture: Fixture) raises:
    var device = fixture.device.copy()
    var rng = RNG(42)
    fixture.emit("uniform", rng.uniform([2, 3], -2.5, 7, device=device))
    fixture.emit("scaled", rng.scaled_uniform([2, 3], device=device))
    fixture.emit("glorot", rng.glorot_uniform([2, 3, 2], device=device))
    fixture.emit(
        "kaiming_uniform", rng.kaiming_uniform([3, 2, 2], 0.25, device=device)
    )
    fixture.emit(
        "kaiming_normal", rng.kaiming_normal([3, 2, 2], 0.25, device=device)
    )
    fixture.emit("normal", rng.normal([3, 4], 2.5, 1.25, device=device))
    fixture.emit("half_normal", rng.randn[.float16]([5], device=device))
    var base = TypedTensor[.float32].ones([3, 2], device=device).permute([1, 0])
    fixture.emit("normal_like", rng.randn_like(base))
    fixture.emit("constant_normal", rng.normal([2], 3, 0, device=device))
    fixture.emit("int32", rng.randint([3, 5], -3, 4, device=device))
    fixture.emit("singleton", rng.randint([3], -7, -6, device=device))
    fixture.emit("permutation", rng.randperm(21, device=device))
    fixture.emit("empty_permutation", rng.randperm(0, device=device))
    fixture.emit("after", rng.rand([5], device=device))


def random_sampling(fixture: Fixture) raises:
    var device = fixture.device.copy()
    var rng = RNG(95, default_device=device)
    var weights = fixture.tensor("weights").permute([1, 0]).as_typed()
    var row = weights.select(0, 0)
    fixture.emit("replacement", rng.multinomial(weights, 11, replacement=True))
    fixture.emit("unique", rng.multinomial(weights, 3))
    fixture.emit("single", rng.multinomial(row))
    fixture.emit("all", rng.multinomial(row, 4))
    fixture.emit("after", rng.rand([7], device=device))


def random_dropout(fixture: Fixture) raises:
    var rng = RNG(1337)
    var x = fixture.tensor("x", tracked=True)
    var view = x.permute([1, 0])
    var seed = fixture.tensor("seed")
    fixture.emit_bool("eval_identity", x.dropout(rng, 1).is_same(x))
    fixture.emit_bool(
        "zero_prob_identity", x.dropout(rng, 0, training=True).is_same(x)
    )
    fixture.emit("all_dropped", x.dropout(rng, 1, training=True))
    var first = view.dropout(rng, 0.25, training=True)
    var second = view.dropout(rng, training=True)
    with assert_raises(contains="dropout probability"):
        _ = x.dropout(rng, nan[.float64](), training=True)
    fixture.emit_string("invalid", "dropout probability")
    first.backward(seed)
    fixture.emit("dfirst", x.grad_tensor())
    x.zero_grad()
    second.backward(seed)
    fixture.emit("dsecond", x.grad_tensor())
    fixture.emit("first", first)
    fixture.emit("second", second)
    var ones = Tensor.from_typed(
        TypedTensor[.float32].ones([1000], device=fixture.device)
    )
    fixture.emit("high_rate", ones.dropout(rng, 0.97, training=True))
    fixture.emit("after", rng.rand([5], device=fixture.device))


def random_distributions(fixture: Fixture) raises:
    var device = fixture.device.copy()
    var rng = RNG(2026, default_device=device)
    var ones = Tensor.from_typed(
        TypedTensor[.float32].ones([16384], device=device)
    )
    var weights = TypedTensor[.float32]([1, 0, 3], [3], device=device)
    fixture.emit("dropout", ones.dropout(rng, 0.25, training=True))
    fixture.emit("uniform", rng.rand([16384], device=device))
    fixture.emit("normal", rng.normal([16384], 3, 2, device=device))
    fixture.emit("integers", rng.randint([16384], -2, 3, device=device))
    fixture.emit(
        "categorical", rng.multinomial(weights, 16384, replacement=True)
    )


def spatial_convolution(fixture: Fixture) raises:
    var x = fixture.tensor("x", tracked=True)
    var w = fixture.tensor("weight", tracked=True)
    var bias = fixture.tensor("bias", tracked=True)
    var view = x.slice([Slice(), Slice(), Slice(), Slice(step=-1)])
    var output = view.conv2d(
        w,
        bias.copy(),
        groups=2,
        stride=[2, 1],
        dilation=[2, 2],
        padding=[2, -1, 1, 0],
    )
    var seed = fixture.tensor("seed")
    output.backward(seed)
    fixture.emit("output", output)
    fixture.emit_gradient("dx", x)
    fixture.emit_gradient("dw", w)
    fixture.emit_gradient("db", bias)
    var before = output.gradient([x.copy(), w.copy()], seed)
    x.detach().set_element(2, 29)
    w.detach().set_element(0, -31)
    var after = output.gradient([x.copy(), w.copy()], seed)
    assert_equal(after[0].values(), before[0].values())
    assert_equal(after[1].values(), before[1].values())
    with assert_raises():
        _ = x.conv2d(w, groups=3)
    fixture.emit_string("bad_groups", "error")


def spatial_transposed(fixture: Fixture) raises:
    var x = fixture.tensor("x", tracked=True)
    var w = fixture.tensor("weight", tracked=True)
    var bias = fixture.tensor("bias", tracked=True)
    var output = x.conv_transpose2d(
        w,
        bias.copy(),
        groups=2,
        stride=[2, 3],
        dilation=[2, 1],
        padding=[1, 2, 0, 1],
        output_padding=[1, 2],
    )
    output.backward(fixture.tensor("seed"))
    fixture.emit("output", output)
    fixture.emit_gradient("dx", x)
    fixture.emit_gradient("dw", w)
    fixture.emit_gradient("db", bias)


def spatial_rank(fixture: Fixture) raises:
    var x = fixture.tensor("x", tracked=True)
    var w = fixture.tensor("weight", tracked=True)
    var volume = x.conv2d(w, padding=[0, 1, 0])
    volume.backward(fixture.tensor("seed"))
    fixture.emit("volume", volume)
    fixture.emit_gradient("dx", x)
    fixture.emit_gradient("dw", w)
    var line = fixture.tensor("line", tracked=True)
    var filter = fixture.tensor("filter", tracked=True)
    var one_d = line.conv2d(filter, stride=[2], padding=[1, 0])
    var first = one_d.sum().gradient([filter.copy()])
    var mixed = first[0].sum().gradient([line.copy()])
    fixture.emit("line", one_d)
    fixture.emit("mixed", mixed[0])


def spatial_pooling(fixture: Fixture) raises:
    var x = fixture.tensor("x", tracked=True)
    var seed = fixture.tensor("seed")
    var pooled = x.max_pool2d_with_indices(
        [2, 3], stride=[2], padding=[1, 0, 0, 0], ceil_mode=True
    )
    ref maximum = pooled[0]
    ref indices = pooled[1]
    fixture.emit("maximum", maximum)
    fixture.emit("indices", indices)
    fixture.emit("dmaximum", maximum.gradient([x.copy()], seed)[0])
    for include in [True, False]:
        var name = String("include" if include else "exclude")
        var mean = x.avg_pool2d(
            [2, 3],
            stride=[2],
            padding=[1, 0, 0, 0],
            ceil_mode=True,
            count_include_pad=include,
        )
        fixture.emit(name, mean)
        fixture.emit("d" + name, mean.gradient([x.copy()], seed)[0])
    var unpool = maximum.max_unpool2d(indices, output_size=x.shape())
    fixture.emit("unpool", unpool)
    fixture.emit("dunpool", unpool.gradient([maximum.copy()], x.detach())[0])
    fixture.emit("unpool_inferred", maximum.max_unpool2d(indices))
    fixture.emit(
        "dilated",
        x.max_pool2d(
            [2, 2],
            stride=[2],
            dilation=[2],
            padding=[0, 3, 0, 1],
            ceil_mode=True,
        ),
    )
    var edge = fixture.tensor("edge")
    var all_pad = edge.max_pool2d_with_indices([1], padding=[2])
    fixture.emit("all_pad", all_pad[0])
    fixture.emit("all_pad_idx", all_pad[1])
    fixture.emit(
        "empty_count",
        edge.avg_pool2d([1], padding=[2], count_include_pad=False),
    )
    fixture.emit("partial", edge.avg_pool2d([3], stride=[2], ceil_mode=True))
    with assert_raises():
        _ = edge.max_pool2d([3])
    fixture.emit_string("oversize", "error")


def spatial_interpolation(fixture: Fixture) raises:
    var x = fixture.tensor("x", tracked=True)
    var view = x.permute([0, 2, 1])
    var seed = fixture.tensor("seed")
    for mode in ["linear", "nearest", "nearest-exact"]:
        var value = view.interpolate([3, 5], mode)
        fixture.emit(mode, value)
        fixture.emit("d" + mode, value.gradient([x.copy()], seed)[0])
    var corners = view.interpolate([3, 5], align_corners=True)
    fixture.emit("corners", corners)
    fixture.emit("dcorners", corners.gradient([x.copy()], seed)[0])
    fixture.emit("single", view.interpolate([1]))
    fixture.emit("singleton_corner", view.interpolate([1], align_corners=True))
    fixture.emit("empty", view.interpolate([0]))
    with assert_raises():
        _ = x.interpolate([2], "cubic")
    with assert_raises():
        _ = x.interpolate([2], "nearest", align_corners=True)
    fixture.emit_string("bad_mode", "error")
    fixture.emit_string("bad_align", "error")


def offline_classifier(fixture: Fixture) raises:
    var rng = RNG(349)
    var conv = Conv2d(rng, 1, 2, [2, 2], device=fixture.device)
    var norm = BatchNorm(2, momentum=0.3, device=fixture.device)
    var head = Linear(rng, 2, 3, device=fixture.device)
    var images: List[UInt8] = [0, 0, 8, 3, 0, 0, 0, 3, 0, 0, 0, 4, 0, 0, 0, 4]
    for pixel in fixture.tensor("pixels").values():
        images.append(UInt8(pixel))
    var labels: List[UInt8] = [0, 0, 8, 1, 0, 0, 0, 3]
    for label in fixture.tensor("labels").values():
        labels.append(UInt8(label))
    var batch = decode_idx(images, labels, device=fixture.device)
    var x = Tensor.from_typed(batch[0].cast[.float32]())._scaled(1.0 / 16)
    fixture.emit("images", batch[0])
    fixture.emit("labels", batch[1])
    var parameters: List[Tensor] = [conv.weight.copy(), head.weight.copy()]
    if case .Some(bias) = conv.bias:
        parameters.append(bias.copy())
    if case .Some(weight) = norm.weight:
        parameters.append(weight.copy())
    if case .Some(bias) = norm.bias:
        parameters.append(bias.copy())
    if case .Some(bias) = head.bias:
        parameters.append(bias.copy())
    var names = [
        "conv_weight",
        "head_weight",
        "conv_bias",
        "norm_weight",
        "norm_bias",
        "head_bias",
    ]
    var optimizer = SGD(parameters, lr=0.125)
    var stored_mean = norm.running_mean()
    var stored_var = norm.running_var()
    for step in range(2):
        var suffix = "_" + String(step)
        var features = norm(conv(x), training=True).relu().avg_pool2d([3, 3])
        var logits = head(features.reshape([3, 2]))
        var loss = cross_entropy(logits, batch[1])
        loss.backward()
        fixture.emit("logits" + suffix, logits)
        fixture.emit("loss" + suffix, loss)
        if case .Some(mean) = stored_mean:
            fixture.emit("running_mean" + suffix, mean)
        if case .Some(variance) = stored_var:
            fixture.emit("running_var" + suffix, variance)
        for i in range(len(parameters)):
            ref parameter = parameters[i]
            fixture.emit_gradient("d_" + names[i] + suffix, parameter)
        optimizer.step()
        optimizer.zero_grad()
    for i in range(len(parameters)):
        fixture.emit("final_" + names[i], parameters[i])
    var features = norm(conv(x)).relu().avg_pool2d([3, 3])
    var logits = head(features.reshape([3, 2]))
    fixture.emit("eval_logits", logits)
    fixture.emit("eval_loss", cross_entropy(logits, batch[1]))
    if case .Some(mean) = stored_mean:
        fixture.emit("eval_running_mean", mean)
    if case .Some(variance) = stored_var:
        fixture.emit("eval_running_var", variance)
    fixture.emit(
        "batches",
        TypedTensor[.int64].scalar(
            Int64(norm.num_batches_tracked()), device=fixture.device
        ),
    )


def normalization_layers(fixture: Fixture) raises:
    var x = fixture.tensor("x", tracked=True)
    var seed = fixture.tensor("seed")
    var layer = LayerNorm([2, 3], device=fixture.device)
    var group = GroupNorm(2, 2, device=fixture.device)
    var rms = RMSNorm(3, device=fixture.device)
    var batch = BatchNorm(
        2, affine=False, track_running_stats=False, device=fixture.device
    )
    var outputs: List[Tensor] = [layer(x), group(x), rms(x), batch(x)]
    var names = ["layer", "group", "rms", "batch"]
    for i in range(len(outputs)):
        fixture.emit(names[i], outputs[i])
        fixture.emit("d_" + names[i], outputs[i].gradient([x.copy()], seed)[0])
    with assert_raises():
        _ = LayerNorm([3, 2], device=fixture.device)(x)
    fixture.emit_string("bad_shape", "error")


def spatial_layers(fixture: Fixture) raises:
    var rng = RNG(341)
    var x = fixture.tensor("x", tracked=True)
    var forward = Conv2d(
        rng,
        2,
        4,
        [2, 2],
        dilation=[1, 2],
        groups=2,
        same_padding=True,
        bias=False,
        device=fixture.device,
    )
    var transpose = ConvTranspose2d(
        rng,
        4,
        2,
        [2, 2],
        stride=[2, 1],
        groups=2,
        output_padding=[1, 0],
        device=fixture.device,
    )
    var latent = forward(x)
    var upsampled = transpose(latent)
    var layers = LayerNorm2d([2], device=fixture.device)
    var instance = InstanceNorm(2, affine=False, device=fixture.device)
    var output = layers(upsampled) + instance(upsampled)
    var grads = (
        (output * fixture.tensor("seed"))
        .sum()
        .gradient([x.copy(), forward.weight.copy(), transpose.weight.copy()])
    )
    fixture.emit("latent", latent)
    fixture.emit("upsampled", upsampled)
    fixture.emit("output", output)
    fixture.emit("dx", grads[0])
    fixture.emit("d_forward", grads[1])
    fixture.emit("d_transpose", grads[2])
    with assert_raises():
        _ = Conv2d(
            rng,
            2,
            4,
            [2, 2],
            same_padding=True,
            stride=[2],
            device=fixture.device,
        )
    fixture.emit_string("bad_stride", "error")


def sequence_layers(fixture: Fixture) raises:
    var rng = RNG(117)
    var embed = Embedding(rng, 4, 3, device=fixture.device)
    var cell = LSTMCell(rng, 3, 2, device=fixture.device)
    var lookup = embed(fixture.tensor("indices").as_typed().cast[.int32]())
    var state = cell(lookup.select(1, 0))
    var final_state = cell(
        lookup.select(1, 1), (state[0].copy(), state[1].copy())
    )
    var loss = (final_state[0] * fixture.tensor("seed")).sum() + final_state[
        1
    ].sum()
    loss.backward()
    fixture.emit("embedding", lookup)
    fixture.emit("initial_hidden", state[0])
    fixture.emit("hidden", final_state[0])
    fixture.emit("cell", final_state[1])
    fixture.emit_gradient("d_embedding", embed.weight)
    fixture.emit_gradient("d_weight_ih", cell.weight_ih)
    fixture.emit_gradient("d_weight_hh", cell.weight_hh)
    if case .Some(bias) = cell.bias_ih:
        fixture.emit_gradient("d_bias_ih", bias)
    if case .Some(bias) = cell.bias_hh:
        fixture.emit_gradient("d_bias_hh", bias)


def attention_layer(fixture: Fixture) raises:
    var rng = RNG(913)
    var q = fixture.tensor("q", tracked=True)
    var k = fixture.tensor("k", tracked=True)
    var v = fixture.tensor("v", tracked=True)
    var mask = fixture.tensor("mask").as_typed().cast[.bool]()
    var causal = scaled_dot_product_attention(
        q, k, v, rng, is_causal=True, enable_gqa=True
    )
    var masked = scaled_dot_product_attention(
        q,
        k,
        v,
        rng,
        mask,
        enable_gqa=True,
        training=True,
        dropout_p=0.25,
    )
    var additive = scaled_dot_product_attention(
        q,
        k,
        v,
        rng,
        attn_mask=fixture.tensor("additive"),
        enable_gqa=True,
    )
    fixture.emit("causal", causal)
    fixture.emit("masked", masked)
    fixture.emit("additive", additive)
    var gradients = (causal + masked + additive).gradient(
        [q.copy(), k.copy(), v.copy()], fixture.tensor("seed")
    )
    fixture.emit("dq", gradients[0])
    fixture.emit("dk", gradients[1])
    fixture.emit("dv", gradients[2])
    with assert_raises():
        _ = scaled_dot_product_attention(
            q,
            k,
            v,
            rng,
            attn_mask=fixture.tensor("additive"),
            is_causal=True,
            enable_gqa=True,
        )
    fixture.emit_string("two_masks", "error")


def categorical_losses(fixture: Fixture) raises:
    var x = fixture.tensor("logits", tracked=True)
    var labels = fixture.tensor("labels").as_typed().cast[.int32]()
    var dense = fixture.tensor("dense", tracked=True)
    var integer = cross_entropy(
        x, labels, reduction="none", label_smoothing=0.2
    )
    var soft = cross_entropy(x, dense, reduction="sum", label_smoothing=0.1)
    var sparse = sparse_categorical_crossentropy(
        x.permute([0, 2, 1]),
        labels,
        label_smoothing=0.25,
        ignore_index=2,
    )
    var loss = integer.mean() + soft + sparse
    loss.backward()
    fixture.emit("integer", integer)
    fixture.emit("dense", soft)
    fixture.emit("sparse", sparse)
    fixture.emit_gradient("dx", x)
    fixture.emit_gradient("dtarget", dense)
    var probabilities = fixture.tensor("probabilities", tracked=True)
    var binary = binary_crossentropy(probabilities, fixture.tensor("binary"))
    binary.backward()
    fixture.emit("binary", binary)
    fixture.emit_gradient("d_binary", probabilities)
    var raw_logits = fixture.tensor("binary_logits", tracked=True)
    var weighted = binary_crossentropy_logits(
        raw_logits,
        fixture.tensor("binary"),
        pos_weight=fixture.tensor("positive_weight"),
    )
    weighted.backward()
    fixture.emit("weighted_binary", weighted)
    fixture.emit_gradient("d_weighted_binary", raw_logits)
    var weights = fixture.tensor("class_weight", tracked=True)
    var nll = nll_loss(
        x.log_softmax(1), labels, weight=weights.copy(), ignore_index=2
    )
    var gradients = nll.gradient([x.copy(), weights.copy()])
    fixture.emit("nll", nll)
    fixture.emit("d_nll", gradients[0])
    fixture.emit("d_class_weight", gradients[1])
    with assert_raises():
        _ = cross_entropy(x, labels, label_smoothing=1.5)
    fixture.emit_string("bad_smoothing", "error")


def offline_records(fixture: Fixture) raises:
    var data = List[UInt8](capacity=2 * 3073)
    for record in range(2):
        data.append(UInt8(8 - record))
        for i in range(3072):
            data.append(UInt8((i + 11 * record + (i // 1024) * 3) % 256))
    var batch = decode_cifar(data, device=fixture.device)
    fixture.emit("cifar_images", batch[0])
    fixture.emit("cifar_labels", batch[1])
    data.append(0)
    with assert_raises():
        _ = decode_cifar(data, device=fixture.device)
    fixture.emit_string("truncated_cifar", "error")
    with assert_raises():
        _ = decode_idx([0, 0, 8, 3], [0, 0, 8, 1], device=fixture.device)
    fixture.emit_string("truncated_idx", "error")


def deferred_branches(
    fixture: Fixture,
) raises -> Tuple[DeferredTensor, DeferredTensor, DeferredTensor, Tensor]:
    var x = fixture.tensor("x")
    var weight = fixture.tensor("weight")
    var bias = fixture.tensor("bias")
    var reverse: List[Slice] = [Slice(), Slice(step=-1)]
    var eager = ((x.slice(reverse) @ weight) + bias).relu()
    var input = DeferredTensor(x)
    var shared = (
        (input.slice(reverse) @ DeferredTensor(weight)) + DeferredTensor(bias)
    ).relu()
    x.assign(bias.slice([Slice(0, 1)]))
    return (
        shared.copy(),
        (shared + shared).sum(axis=-1),
        (shared * shared).sum(axes=[0], keepdim=True),
        eager^,
    )


def deferred_realization(fixture: Fixture) raises:
    var branches = deferred_branches(fixture)
    ref shared = branches[0]
    ref left = branches[1]
    ref right = branches[2]
    ref eager = branches[3]
    assert_equal(shared.shape(), [2, 2])
    assert_equal(shared.dtype(), DType.float32)
    assert_equal(shared.is_gpu(), Bool(fixture.device))
    assert_equal(left.shape(), [2])
    assert_equal(right.shape(), [1, 2])
    assert_false(shared.is_realized())
    assert_false(left.is_realized())
    assert_false(right.is_realized())

    var left_result = left.realize()
    assert_true(shared.is_realized())
    assert_true(left_result.is_realized())
    assert_false(right.is_realized())
    var cached = shared._binding[].current[].value.value().copy()
    assert_equal(len(shared._binding[].current[].inputs), 0)
    assert_equal(left_result.values(), (eager + eager).sum(axis=-1).values())
    assert_equal(
        right.values(), (eager * eager).sum(axes=[0], keepdim=True).values()
    )
    _ = shared.realize()
    assert_true(cached.is_same(shared._binding[].current[].value.value()))

    var exported = shared.to_tensor()
    assert_equal(exported.values(), eager.values())
    exported.set_element(0, -100)
    assert_equal(shared.values(), eager.values())

    fixture.emit("left", left.to_tensor())
    fixture.emit("right", right.to_tensor())
    fixture.emit("shared", shared.to_tensor())
    fixture.emit("repeated", shared.realize().to_tensor())
    var divided = shared / (shared - shared + DeferredTensor(eager.sum()))
    assert_equal(divided.values(), (eager / eager.sum()).values())

    with assert_raises():
        _ = shared.matmul(left.reshape([1, 2]))
    with assert_raises():
        _ = shared + left.reshape([2, 1, 1]).expand([2, 3, 1])
    with assert_raises():
        _ = shared.sum(axis=2)
    with assert_raises():
        _ = shared.item()


def deferred_assignment(fixture: Fixture) raises:
    var x = DeferredTensor(fixture.tensor("x"))
    var y = DeferredTensor(fixture.tensor("y"))
    var one = DeferredTensor(fixture.tensor("one"))
    var two = DeferredTensor(fixture.tensor("two"))
    var alias = x.copy()
    var before = x + one
    x.assign(x * two)
    var intermediate = alias + one
    x.assign(alias + two)
    assert_false(x.is_realized())
    assert_false(before.is_realized())
    assert_false(intermediate.is_realized())
    alias.assign(x)
    with assert_raises():
        x.assign(y.reshape([1, 3]))
    assert_false(x.is_realized())

    # Realize the newest version first, then read the older versions.
    assert_equal(alias.values(), [4.0, 6.0, 8.0])
    assert_equal(before.values(), [2.0, 3.0, 4.0])
    assert_equal(intermediate.values(), [3.0, 5.0, 7.0])
    fixture.emit("after", x.to_tensor())
    fixture.emit("before", before.to_tensor())
    fixture.emit("intermediate", intermediate.to_tensor())

    var a_new = x + y
    var b_new = x * y
    x.assign(a_new)
    y.assign(b_new)
    assert_equal(y.values(), [16.0, 30.0, 48.0])
    assert_equal(x.values(), [8.0, 11.0, 14.0])
    fixture.emit("cross_y", y.to_tensor())
    fixture.emit("cross_x", x.to_tensor())
    fixture.emit("repeat_x", x.realize().to_tensor())


def deferred_views(fixture: Fixture) raises:
    var eager = fixture.tensor("x")
    var update = fixture.tensor("update")
    var x = DeferredTensor(eager)
    var target_slices: List[Slice] = [Slice(), Slice(1, 3)]
    var source_slices: List[Slice] = [Slice(), Slice(2, 4)]
    var target = x.slice(target_slices).permute([1, 0])
    var source = x.slice(source_slices).permute([1, 0])
    var old_target = target.contiguous()
    var cloned = target.clone()
    target.assign(source)
    assert_false(x.is_realized())
    eager.slice(target_slices).permute([1, 0]).assign(
        eager.slice(source_slices).permute([1, 0])
    )
    assert_equal(x.values(), eager.values())
    fixture.emit("overlap", x.to_tensor())
    assert_equal(cloned.values(), old_target.values())
    fixture.emit("old_view", old_target.to_tensor())

    var column = x.slice([Slice(), Slice(0, 1)])
    column.assign(DeferredTensor(update).reshape([2, 1]))
    eager.slice([Slice(), Slice(0, 1)]).assign(update.reshape([2, 1]))
    assert_equal(column.values(), [10.0, 20.0])
    assert_equal(x.values(), eager.values())
    fixture.emit("base", x.to_tensor())
    fixture.emit("view", target.to_tensor())
    fixture.emit("expanded", column.expand([2, 3]).to_tensor())

    var difference = x - x
    var empty = difference.slice([Slice(0, 0)])
    var scalar = empty.sum()
    assert_false(scalar.is_realized())
    assert_equal(scalar.item(), 0.0)
    fixture.emit("empty", empty.to_tensor())
    fixture.emit("scalar", scalar.to_tensor())


def pointwise_chain(
    x: DeferredTensor, y: DeferredTensor
) raises -> DeferredTensor:
    return (y - x * y).relu()


def deferred_fusion(fixture: Fixture) raises:
    var x = DeferredTensor(fixture.tensor("x"))
    var y = DeferredTensor(fixture.tensor("y"))
    var product = x * y
    var output = (y - product).relu()
    var unfused = pointwise_chain(x, y)
    if case .Some(device) = fixture.device:
        device.reset_execution_stats()
    var stats = realize_all([output.copy()])
    assert_equal(stats.expressions, 1)
    assert_equal(stats.fused_regions, 1)
    assert_equal(stats.fused_operations, 3)
    assert_false(product.is_realized())
    assert_equal(realize_all([output.copy()]).expressions, 0)
    if case .Some(device) = fixture.device:
        var fused = device.execution_stats()
        assert_equal(fused.kernel_launches, 1)
        assert_equal(fused.host_to_device, 0)
        assert_equal(fused.device_to_host, 0)
        assert_equal(fused.device_to_device, 0)
        assert_equal(fused.peak_live_bytes, fused.live_bytes)
        report_gpu_stats("pointwise fused", fused)
        device.reset_execution_stats()
    var separate = realize_all([unfused.copy()], fuse=False)
    assert_equal(separate.expressions, 3)
    assert_equal(separate.fused_regions, 0)
    if case .Some(device) = fixture.device:
        var stats = device.execution_stats()
        assert_equal(stats.kernel_launches, 3)
        assert_equal(stats.host_to_device, 0)
        assert_equal(stats.device_to_host, 0)
        assert_true(stats.peak_live_bytes > stats.live_bytes)
        report_gpu_stats("pointwise unfused", stats)
    print(
        t"# pointwise expressions"
        t" fused={stats.expressions} unfused={separate.expressions}"
    )
    assert_equal(
        product.values(), (fixture.tensor("x") * fixture.tensor("y")).values()
    )
    assert_equal(output.values(), unfused.values())
    fixture.emit("output", output.to_tensor())

    # Multiple roots keep a shared producer available to both consumers.
    var shared = x * y
    var left = (x - shared).relu()
    var right = (shared - y).relu()
    var joint = realize_all([left.copy(), right.copy()])
    assert_true(shared.is_realized())
    assert_equal(joint.expressions, 3)
    assert_equal(joint.fused_regions, 2)
    fixture.emit("left", left.to_tensor())
    fixture.emit("right", right.to_tensor())


def report_gpu_stats(label: String, stats: GPUExecutionStats):
    print(
        t"# {label} launches={stats.kernel_launches} "
        t"uploads={stats.host_to_device} downloads={stats.device_to_host} "
        t"device_copies={stats.device_to_device} fills={stats.fills} "
        t"live_bytes={stats.live_bytes} peak_live_bytes={stats.peak_live_bytes}"
    )


def deferred_training(fixture: Fixture) raises:
    var input = fixture.tensor("input")
    var weight = fixture.tensor("weight", tracked=True)
    var bias = fixture.tensor("bias", tracked=True)
    var target = fixture.tensor("target")
    var eager_logits = (input @ weight + bias).relu()
    var residual = eager_logits - target
    var eager_loss = (residual * residual).sum()
    eager_loss.backward()
    var optimizer = SGD([weight.copy(), bias.copy()], lr=0.0625)

    var x = DeferredTensor(input)
    var w = DeferredTensor(weight, requires_grad=True)
    var b = DeferredTensor(bias, requires_grad=True)
    var answer = DeferredTensor(target)
    var weight_alias = w.copy()
    var logits = (x @ w + b).relu()
    var error = logits - answer
    var loss = (error * error).sum()
    var before = w.clone()
    if case .Some(device) = fixture.device:
        device.reset_execution_stats()
    var gradients = loss.gradient([w.copy(), b.copy()])
    with assert_raises():
        w.sgd_step(gradients[1], 0.0625)
    w.sgd_step(gradients[0], 0.0625)
    b.sgd_step(gradients[1], 0.0625)
    assert_false(loss.is_realized())
    assert_false(gradients[0].is_realized())
    assert_false(weight_alias.is_realized())
    if case .Some(device) = fixture.device:
        assert_equal(device.execution_stats().kernel_launches, 0)
        assert_equal(device.execution_stats().host_to_device, 0)
    var outputs: List[DeferredTensor] = [
        weight_alias.copy(),
        b.copy(),
        loss.copy(),
        logits.copy(),
        gradients[0].copy(),
        gradients[1].copy(),
        before.copy(),
    ]
    var stats = realize_all(outputs)
    assert_true(stats.fused_regions >= 2)
    assert_equal(realize_all(outputs).expressions, 0)
    if case .Some(device) = fixture.device:
        assert_equal(device.execution_stats().device_to_host, 0)
        report_gpu_stats("training step", device.execution_stats())
    print(
        t"# training"
        t" expressions={stats.expressions} fused_regions={stats.fused_regions} fused_operations={stats.fused_operations}"
    )
    assert_equal(before.values(), weight.values())
    assert_equal(logits.values(), eager_logits.values())
    assert_equal(loss.item(), eager_loss.item())
    assert_equal(gradients[0].values(), weight.grad_tensor().values())
    assert_equal(gradients[1].values(), bias.grad_tensor().values())
    optimizer.step()
    assert_equal(weight_alias.values(), weight.values())
    assert_equal(b.values(), bias.values())
    fixture.emit("logits", logits.to_tensor())
    fixture.emit("loss", loss.to_tensor())
    fixture.emit("dw", gradients[0].to_tensor())
    fixture.emit("db", gradients[1].to_tensor())
    fixture.emit("weight", weight_alias.to_tensor())
    fixture.emit("bias", b.to_tensor())


def deferred_adjoint(fixture: Fixture) raises:
    var vector = fixture.tensor("vector", tracked=True)
    var matrices = fixture.tensor("matrices", tracked=True)
    var seed = fixture.tensor("seed")
    var x = DeferredTensor(vector, requires_grad=True)
    var m = DeferredTensor(matrices, requires_grad=True)
    var unused = DeferredTensor(vector, requires_grad=True)
    var reverse: List[Slice] = [Slice(step=-1)]
    var output = (x.slice(reverse) @ m).reciprocal()
    var reference = (vector.slice(reverse) @ matrices).reciprocal()
    assert_equal(output.values(), reference.values())
    # Watched edges are available even when the forward result is cached.
    var gradients = output.gradient(
        [x.copy(), m.copy(), unused.copy()], DeferredTensor(seed)
    )
    var expected = reference.gradient([vector.copy(), matrices.copy()], seed)
    for i in range(2):
        assert_equal(gradients[i].values(), expected[i].values())
    assert_equal(gradients[2].values(), [0.0, 0.0])
    fixture.emit("output", output.to_tensor())
    fixture.emit("dx", gradients[0].to_tensor())
    fixture.emit("dm", gradients[1].to_tensor())
    fixture.emit("unused", gradients[2].to_tensor())


def _captured_pointwise(
    inputs: List[DeferredTensor], state: List[DeferredTensor]
) raises -> List[DeferredTensor]:
    return [(inputs[0] * inputs[1] - inputs[0]).relu()]


def jit_replay(fixture: Fixture) raises:
    var four = Dimension(4)
    var jit = TinyJit[_captured_pointwise]([[four.copy()], [four.copy()]])
    var first = DeferredTensor(fixture.tensor("first"))
    var second = DeferredTensor(fixture.tensor("second"))
    var scale = DeferredTensor(fixture.tensor("scale"))
    if case .Some(device) = fixture.device:
        device.reset_execution_stats()
    var original = jit([first.copy(), scale.copy()])[0].copy()
    var replayed = jit([second.copy(), scale.copy()])[0].copy()
    assert_equal(jit.compilation_count(), 1)
    if case .Some(device) = fixture.device:
        var stats = device.execution_stats()
        assert_equal(stats.kernel_launches, 2)
        assert_equal(stats.host_to_device, 0)
        assert_equal(stats.device_to_host, 0)
        assert_equal(stats.device_to_device, 0)
    var reversed = second.slice([Slice(step=-1)])
    var from_view = jit([reversed.copy(), scale.copy()])[0].copy()
    assert_equal(jit.compilation_count(), 1)
    jit.reset()
    assert_equal(jit.compilation_count(), 1)
    var after_reset = jit([first.copy(), scale.copy()])[0].copy()
    assert_equal(jit.compilation_count(), 2)
    assert_equal(original.values(), after_reset.values())
    fixture.emit("first", original.to_tensor())
    fixture.emit("fresh", replayed.to_tensor())
    fixture.emit("view", from_view.to_tensor())
    fixture.emit("reset", after_reset.to_tensor())


def _captured_matmul(
    inputs: List[DeferredTensor], state: List[DeferredTensor]
) raises -> List[DeferredTensor]:
    return [inputs[0] @ inputs[1]]


def jit_symbolic(fixture: Fixture) raises:
    var inner = Dimension("inner", 1, 4)
    var two = Dimension(2)
    var jit = TinyJit[_captured_matmul](
        [[two.copy(), inner.copy()], [inner.copy(), two.copy()]]
    )
    with assert_raises():
        _ = Dimension("inner", 3, 2)
    with assert_raises():
        _ = TinyJit[_captured_matmul](
            [[inner.copy(), Dimension("inner", 0, 4)]]
        )
    var left = DeferredTensor(fixture.tensor("left"))
    var right = DeferredTensor(fixture.tensor("right"))
    var small = left.slice([Slice(), Slice(stop=2)])
    var bad = right.slice([Slice(stop=3)])
    with assert_raises():
        _ = jit([small.copy(), bad.copy()])
    with assert_raises():
        _ = jit([left.reshape([8]), right.copy()])
    with assert_raises():
        _ = jit([left.permute([1, 0]), right.copy()])
    with assert_raises():
        _ = jit(
            [left.slice([Slice(), Slice(stop=0)]), right.slice([Slice(stop=0)])]
        )
    assert_equal(jit.compilation_count(), 0)
    var extents = [2, 4, 3, 2]
    var labels = ["size_2", "size_4", "size_3", "size_2_again"]
    var compilations = [1, 2, 3, 3]
    for i in range(len(extents)):
        var a = left.slice([Slice(), Slice(stop=extents[i])])
        var b = right.slice([Slice(stop=extents[i])])
        var result = jit([a^, b^])[0].copy()
        assert_equal(jit.compilation_count(), compilations[i])
        fixture.emit(labels[i], result.to_tensor())
    with assert_raises():
        _ = jit([small.copy(), bad.copy()])
    assert_equal(jit.compilation_count(), 3)


def _captured_train_step(
    inputs: List[DeferredTensor], state: List[DeferredTensor]
) raises -> List[DeferredTensor]:
    var prediction = inputs[0] @ state[0]
    var error = prediction - inputs[1]
    var loss = (error * error).sum()
    var gradient = loss.gradient(state)[0].copy()
    state[0].sgd_step(gradient, 0.125)
    return [loss^, gradient^, state[0].copy()]


def _assign_read_only_input(
    inputs: List[DeferredTensor], state: List[DeferredTensor]
) raises -> List[DeferredTensor]:
    state[0].assign(state[0] + state[0])
    inputs[0].assign(inputs[0] + inputs[0])
    return []


def _read_capture_argument(
    inputs: List[DeferredTensor], state: List[DeferredTensor]
) raises -> List[DeferredTensor]:
    _ = inputs[0].values()
    return []


def jit_training(fixture: Fixture) raises:
    var two = Dimension(2)
    var one = Dimension(1)
    var jit = TinyJit[_captured_train_step](
        [[two.copy(), two.copy()], [two.copy(), one^]]
    )
    var weight = DeferredTensor(fixture.tensor("weight"), requires_grad=True)
    var state: List[DeferredTensor] = [weight.copy()]
    var target = DeferredTensor(fixture.tensor("target"))
    var read_before = weight.clone()
    var first = jit(
        [DeferredTensor(fixture.tensor("first")), target.copy()], state
    )
    assert_equal(jit.compilation_count(), 1)
    assert_equal(first[2].values(), weight.values())
    var second = DeferredTensor(fixture.tensor("second"))
    var repeated = jit([second.copy(), target.copy()], state)
    assert_equal(jit.compilation_count(), 1)
    assert_equal(repeated[2].values(), weight.values())
    fixture.emit("initial", read_before.to_tensor())
    # Read the first result after replay has updated the original state again.
    fixture.emit("first_loss", first[0].to_tensor())
    fixture.emit("first_grad", first[1].to_tensor())
    fixture.emit("first_weight", first[2].to_tensor())
    fixture.emit("second_loss", repeated[0].to_tensor())
    fixture.emit("second_grad", repeated[1].to_tensor())
    fixture.emit("second_weight", repeated[2].to_tensor())

    with assert_raises():
        _ = jit([second.copy(), target.copy()], [weight.copy(), weight.copy()])
    with assert_raises():
        _ = jit([second.copy(), target.copy()], [weight.slice([Slice(stop=1)])])
    var invalid_write = TinyJit[_assign_read_only_input](
        [[two.copy(), two.copy()]]
    )
    with assert_raises():
        _ = invalid_write([second.copy()], state)
    assert_equal(invalid_write.compilation_count(), 0)
    assert_equal(weight.values(), repeated[2].values())
    assert_equal(second.values(), fixture.tensor("second").values())
    var invalid_read = TinyJit[_read_capture_argument](
        [[two.copy(), two.copy()]]
    )
    var pending = second.clone()
    with assert_raises():
        _ = invalid_read([pending.copy()])
    assert_false(pending.is_realized())
    assert_equal(invalid_read.compilation_count(), 0)

    jit.reset()
    var third = jit(
        [DeferredTensor(fixture.tensor("third")), target.copy()], state
    )
    assert_equal(jit.compilation_count(), 2)
    assert_equal(third[2].values(), weight.values())
    fixture.emit("third_loss", third[0].to_tensor())
    fixture.emit("third_grad", third[1].to_tensor())
    fixture.emit("third_weight", third[2].to_tensor())

    var fresh = DeferredTensor(fixture.tensor("weight"), requires_grad=True)
    var new_state = jit(
        [DeferredTensor(fixture.tensor("first")), target.copy()], [fresh.copy()]
    )
    assert_equal(jit.compilation_count(), 2)
    assert_equal(new_state[2].values(), first[2].values())
    assert_equal(fresh.values(), new_state[2].values())
    assert_equal(weight.values(), third[2].values())
    fixture.emit("fresh_weight", fresh.to_tensor())


comptime _Input = ImmPointer[Float32, ImmUntrackedOrigin]


def _gemm_element(
    index: Int, lhs: _Input, rhs: _Input, inner: Int, columns: Int
) -> Float32:
    var row, column = divmod(index, columns)
    var accum: Float32 = 0
    for k in range(inner):
        accum += (
            lhs[unsafe_offset=row * inner + k]
            * rhs[unsafe_offset=k * columns + column]
        )
    return accum


def _gemm_forward(inputs: List[Tensor]) raises -> Tensor:
    var left = inputs[0].shape()
    var right = inputs[1].shape()
    if len(left) != 2 or len(right) != 2 or left[1] != right[0]:
        raise Error("custom GEMM requires compatible matrices")
    if left[1] == 0:
        return inputs[0] @ inputs[1]
    return Tensor.unsafe_launch_binary_kernel[_gemm_element](
        inputs[0], inputs[1], [left[0], right[1]], (left[1], right[1])
    )


def _gemm_backward(
    index: Int, seed: Tensor, inputs: List[Tensor]
) raises -> Tensor:
    if index == 0:
        return seed @ inputs[1].permute([1, 0])
    return inputs[0].permute([1, 0]) @ seed


def _captured_custom_gemm(
    inputs: List[DeferredTensor], state: List[DeferredTensor]
) raises -> List[DeferredTensor]:
    var kernel = CustomKernel("custom_gemm", _gemm_forward, _gemm_backward)
    var output = DeferredTensor.custom_kernel(
        kernel,
        [inputs[0].copy(), inputs[1].copy()],
        [inputs[0].shape()[0], inputs[1].shape()[1]],
    )
    var result: List[DeferredTensor] = [output.copy()]
    result.extend(
        output.gradient([inputs[0].copy(), inputs[1].copy()], inputs[2])
    )
    return result^


def _wrong_gemm_backward(
    index: Int, seed: Tensor, inputs: List[Tensor]
) raises -> Tensor:
    return seed.copy()


def custom_gemm(fixture: Fixture) raises:
    var x = fixture.tensor("left", tracked=True)
    var w = fixture.tensor("right", tracked=True)
    var seed = fixture.tensor("seed")
    var kernel = CustomKernel("custom_gemm", _gemm_forward, _gemm_backward)
    var eager = Tensor.custom_kernel(kernel, [x.copy(), w.copy()], [2, 2])
    var expected = x @ w
    assert_equal(eager.values(), expected.values())
    var eager_gradients = eager.gradient([x.copy(), w.copy()], seed)
    var expected_gradients = expected.gradient([x.copy(), w.copy()], seed)
    for i in range(2):
        assert_equal(
            eager_gradients[i].values(), expected_gradients[i].values()
        )
    var original = DeferredTensor(x, requires_grad=True)
    var weight = DeferredTensor(w, requires_grad=True)
    var upstream = DeferredTensor(seed)
    # Mutate the eager input after forward. Its saved values still determine dw.
    x.assign(fixture.tensor("fresh"))
    eager.backward(seed)
    assert_equal(x.grad(), expected_gradients[0].values())
    assert_equal(w.grad(), expected_gradients[1].values())
    fixture.emit("eager", eager)
    fixture.emit_gradient("eager_dx", x)
    fixture.emit_gradient("eager_dw", w)

    with assert_raises():
        _ = Tensor.custom_kernel(kernel, [], [2, 2])
    with assert_raises():
        _ = Tensor.custom_kernel(kernel, [x.copy(), w.copy()], [4])
    var invalid = Tensor.custom_kernel(
        CustomKernel("invalid_gradient", _gemm_forward, _wrong_gemm_backward),
        [x.copy(), w.copy()],
        [2, 2],
    )
    with assert_raises():
        invalid.backward(seed)
    assert_equal(w.grad(), expected_gradients[1].values())

    var two = Dimension(2)
    var three = Dimension(3)
    var jit = TinyJit[_captured_custom_gemm](
        [
            [two.copy(), three.copy()],
            [three.copy(), two.copy()],
            [two.copy(), two.copy()],
        ]
    )
    var first = jit([original.copy(), weight.copy(), upstream.copy()])
    var fresh = DeferredTensor(x, requires_grad=True)
    var second = jit([fresh.copy(), weight.copy(), upstream.copy()])
    var flipped = fresh.slice([Slice(step=-1), Slice()])
    var from_view = jit([flipped.copy(), weight.copy(), upstream.copy()])
    assert_equal(jit.compilation_count(), 1)
    assert_equal(first[0].values(), eager.values())
    assert_equal(first[2].values(), w.grad())
    fixture.emit("captured", first[0].to_tensor())
    fixture.emit("captured_dx", first[1].to_tensor())
    fixture.emit("captured_dw", first[2].to_tensor())
    fixture.emit("fresh", second[0].to_tensor())
    fixture.emit("fresh_dw", second[2].to_tensor())
    fixture.emit("view", from_view[0].to_tensor())
    fixture.emit("view_dw", from_view[2].to_tensor())
    var invalid_graph = DeferredTensor.custom_kernel(
        kernel, [fresh.copy(), weight.copy()], [4]
    )
    with assert_raises():
        _ = invalid_graph.realize()
    assert_false(invalid_graph.is_realized())


def _add_one_element(
    index: Int, lhs: _Input, rhs: _Input, first: Int, second: Int
) -> Float32:
    return lhs[unsafe_offset=index] + 1


def _add_one(inputs: List[Tensor]) raises -> Tensor:
    return Tensor.unsafe_launch_binary_kernel[_add_one_element](
        inputs[0], inputs[0], inputs[0].shape()
    )


def custom_inspection(fixture: Fixture) raises:
    var x = DeferredTensor(fixture.tensor("x"))
    var first = DeferredTensor.custom_kernel(
        CustomKernel("add_one_first", _add_one), [x.copy()], x.shape()
    )
    var reshaped = first.reshape([2, 6])
    var second = DeferredTensor.custom_kernel(
        CustomKernel("add_one_second", _add_one),
        [reshaped.copy()],
        reshaped.shape(),
    )
    var output = second.reshape([3, 4])
    var roots: List[DeferredTensor] = [output.copy()]
    var schedule = inspect_schedule(roots)
    assert_false(first.is_realized())
    assert_false(second.is_realized())
    assert_equal(len(schedule.nodes), 3)
    assert_equal(len(schedule.groups), 2)
    assert_equal(schedule.groups[0], [1])
    assert_equal(schedule.groups[1], [2])
    assert_equal(schedule.nodes[1].inputs[0].node, 0)
    assert_equal(schedule.nodes[2].operation, "custom")
    assert_equal(schedule.nodes[2].inputs[0].node, 1)
    assert_equal(schedule.nodes[2].inputs[0].shape(), [2, 6])
    assert_equal(schedule.outputs[0].shape(), [3, 4])
    assert_equal(schedule.outputs[0].backing_position(7), 7)
    with assert_raises():
        _ = schedule.outputs[0].backing_position(12)
    var reversed_view = output.slice([Slice(step=-1), Slice()])
    assert_equal(
        inspect_schedule([reversed_view.copy()]).outputs[0].backing_position(0),
        8,
    )
    var profile = profile_realize(roots)
    assert_equal(profile.schedule.expressions, 2)
    assert_equal(profile.schedule.fused_regions, 0)
    assert_equal(len(profile.steps), 2)
    for i in range(len(profile.steps)):
        assert_equal(
            profile.steps[i].name, schedule.nodes[schedule.groups[i][0]].name
        )
        assert_equal(profile.steps[i].expressions, 1)
        assert_true(profile.steps[i].elapsed_ns >= 0)
    if case .Some(before) = profile.gpu_before:
        ref after = profile.gpu_after.value()
        assert_equal(after.kernel_launches - before.kernel_launches, 2)
        assert_equal(after.host_to_device, before.host_to_device)
        assert_equal(after.device_to_host, before.device_to_host)
        assert_equal(after.device_to_device, before.device_to_device)
    else:
        assert_false(Bool(profile.gpu_after))
        assert_false(Bool(fixture.device))
    assert_true(second.is_realized())
    assert_equal(len(inspect_schedule(roots).groups), 0)
    assert_equal(len(profile_realize(roots).steps), 0)
    assert_equal(len(schedule.groups), 2)
    fixture.emit_bool("pending", True)
    print(t"{fixture.name}.scheduled\t{len(schedule.groups)}")
    print(t"{fixture.name}.executed\t{profile.schedule.expressions}")
    print(
        t'{fixture.name}.ranges\t["{profile.steps[0].name}","{profile.steps[1].name}"]'
    )
    fixture.emit("output", output.to_tensor())
    print(
        t"{fixture.name}.reused\t{profile_realize(roots).schedule.expressions}"
    )
    var empty = fixture.tensor("empty")
    assert_equal(_add_one([empty.copy()]).shape(), [0])
    with assert_raises():
        _ = Tensor.unsafe_launch_binary_kernel[_add_one_element](
            empty, empty, [1]
        )
    var fused = (x + x).relu()
    assert_equal(len(inspect_schedule([fused.copy()]).groups), 1)
    assert_equal(len(inspect_schedule([fused.copy()], fuse=False).groups), 2)
    var fused_profile = profile_realize([fused.copy()])
    assert_equal(fused_profile.steps[0].name, "fused_pointwise")
    assert_equal(fused_profile.steps[0].expressions, 2)


def _captured_variable(
    inputs: List[DeferredTensor], state: List[DeferredTensor]
) raises -> List[DeferredTensor]:
    return [inputs[0] * inputs[1]]


def variable_binding(fixture: Fixture) raises:
    var variable = Variable("scale", -4, 10, multiple_of=2)
    var positive = variable.bind(2)
    var negative = variable.bind(-4)
    var unbound = positive.unbind()
    assert_equal(unbound[0].bounds(), (-4, 10))
    assert_equal(unbound[0].multiple_of(), 2)
    assert_equal(unbound[1], positive.value())
    fixture.emit_string("name", unbound[0].name())
    with assert_raises():
        _ = variable.bind(12)
    with assert_raises():
        _ = variable.bind(3)
    fixture.emit_string("invalid_bounds", "rejected")
    fixture.emit_string("invalid_multiple", "rejected")
    var wide = Variable("wide", 0, 1 << 40).bind(1 << 35)
    fixture.emit("wide", wide.tensor[.int64](device=fixture.device))
    fixture.emit("scalar", positive.tensor[.float32](device=fixture.device))
    var x = DeferredTensor(fixture.tensor("x"))
    var jit = TinyJit[_captured_variable]([[Dimension(3)], []])
    for i in range(3):
        var binding = negative.copy() if i == 1 else positive.copy()
        var scalar = DeferredTensor(
            Tensor.from_typed(binding.tensor[.float32](device=fixture.device))
        )
        var result = jit([x.copy(), scalar^])
        var label = "negative" if i == 1 else (
            "positive" if i == 0 else "positive_again"
        )
        fixture.emit(label, result[0].to_tensor())
    assert_equal(jit.compilation_count(), 1)


def _assert_placement(actual: Optional[GPU], expected: Optional[GPU]) raises:
    assert_equal(Bool(actual), Bool(expected))
    if case .Some(gpu) = expected:
        assert_true(actual.value().is_same_stream(gpu))


def device_transfer(fixture: Fixture) raises:
    var x = fixture.tensor("x", tracked=True)
    var pending = x + x
    var same = x.to(fixture.device)
    var view = pending.permute([1, 0]).slice([Slice(step=-1)])
    var moved = view.to(fixture.peer)
    var host = moved.to()
    var restored = host.to(fixture.device)
    _assert_placement(moved.device(), fixture.peer)
    _assert_placement(host.device(), None)
    _assert_placement(restored.device(), fixture.device)
    _ = restored.square().sum().backward()
    fixture.emit("roundtrip", restored)
    fixture.emit_gradient("dx", x)
    fixture.emit_bool("same_placement", same.is_same(x))

    var wide = TypedTensor[.int64](
        [Int64(1) << 40, -(Int64(1) << 42), Int64(1) << 50],
        [3],
        device=fixture.device,
    ).slice([Slice(step=-1)])
    fixture.emit("wide", wide.to(fixture.peer).to().to(fixture.device))
    for name in ["empty", "scalar"]:
        fixture.emit(
            name, fixture.tensor(name).to(fixture.peer).to().to(fixture.device)
        )

    with assert_raises(contains="GPU ordinal must be nonnegative"):
        _ = GPU(-1)
    if Bool(fixture.device) and Bool(fixture.peer):
        ref first = fixture.device.value()
        ref second = fixture.peer.value()
        var source = fixture.tensor("x")
        var before_first = first.execution_stats()
        var before_second = second.execution_stats()
        var snapshot = source.to(second.copy())
        assert_equal(
            first.execution_stats().device_to_host,
            before_first.device_to_host + 1,
        )
        assert_equal(
            second.execution_stats().host_to_device,
            before_second.host_to_device + 1,
        )
        assert_false(snapshot.shares_storage(source))
        assert_equal(snapshot.values(), source.values())
        source.assign(source + source)
        assert_false(snapshot.values() == source.values())
        with assert_raises(contains="same GPU context"):
            _ = snapshot + source
        first.synchronize()
        second.synchronize()


def deferred_multi_device(fixture: Fixture) raises:
    var x = DeferredTensor(fixture.tensor("x"), requires_grad=True)
    var remote = (x + x).to(fixture.peer)
    var bias = DeferredTensor(
        fixture.tensor("bias").to(fixture.peer), requires_grad=True
    )
    var unused = DeferredTensor(fixture.tensor("x").to(), requires_grad=True)
    var output = (remote + bias) * remote
    var loss = output.to(fixture.device).sum()
    var derivatives = loss.gradient([x.copy(), bias.copy(), unused.copy()])
    _assert_placement(derivatives[0].device(), fixture.device)
    _assert_placement(derivatives[1].device(), fixture.peer)
    _assert_placement(derivatives[2].device(), None)
    var roots: List[DeferredTensor] = [
        loss.copy(),
        output.copy(),
        derivatives[0].copy(),
        derivatives[1].copy(),
        derivatives[2].copy(),
    ]
    var plan = inspect_schedule(roots)
    if fixture.device:
        var transfers = 0
        for node in plan.nodes:
            if node.operation == "transfer":
                transfers += 1
        assert_true(transfers >= 2)
    assert_false(output.is_realized())
    assert_true(realize_all(roots).expressions > 0)
    assert_equal(realize_all(roots).expressions, 0)
    var names = ["local", "remote", "dx", "db", "zero"]
    for i in range(len(names)):
        fixture.emit(names[i], roots[i].to_tensor().to(fixture.device))


def sharded_collectives(fixture: Fixture) raises:
    var x = fixture.tensor("x", tracked=True)
    var devices: List[Optional[GPU]] = [
        fixture.device.copy(),
        fixture.peer.copy(),
    ]
    var sharded = ShardedTensor.split(x, devices, 0)
    var parts = sharded.shards()
    assert_equal(sharded.shape(), x.shape())
    assert_equal(sharded.axis(), 0)
    _assert_placement(parts[0].device(), fixture.device)
    _assert_placement(parts[1].device(), fixture.peer)
    var replicas = all_reduce_sum([parts[0].sum(0), parts[1].sum(0)])
    _assert_placement(replicas[0].device(), fixture.device)
    _assert_placement(replicas[1].device(), fixture.peer)
    assert_false(replicas[0].shares_storage(replicas[1]))
    var replica = replicas[1].to(fixture.device)
    assert_equal(replicas[0].values(), replica.values())
    _ = (replicas[0] + replica).square().sum().backward()
    fixture.emit("gathered", sharded.gather(fixture.device))
    fixture.emit("reduced", replicas[0])
    fixture.emit_gradient("dx", x)
    with assert_raises(contains="uneven sharding requires explicit sizes"):
        _ = ShardedTensor.split(x.slice([Slice(0, 1)]), devices, 0)
    fixture.emit_string("uneven", "rejected")

    var empty_rank = ShardedTensor.split(x, devices, 0, [0, 2])
    assert_equal(empty_rank.shards()[0].shape(), [0, 2])
    assert_equal(empty_rank.gather(fixture.device).values(), x.values())
    with assert_raises(contains="sum to axis length"):
        _ = ShardedTensor.split(x, devices, 0, [0, 3])
    with assert_raises(contains="one shard size per rank"):
        _ = ShardedTensor.split(x, devices, 0, [2])
    with assert_raises(contains="match off the shard axis"):
        _ = ShardedTensor([x.copy(), x.slice([Slice(), Slice(0, 1)])], 0)
    with assert_raises(contains="equal shapes"):
        _ = all_reduce_sum([x.copy(), parts[0].copy()])
    with assert_raises(contains="at least one rank"):
        _ = all_reduce_sum([])


def _sharded_adamw(parameter: Tensor) raises -> AdamW:
    return AdamW(parameter, lr=0.125, b1=0.5, b2=0.75, weight_decay=0.25)


def _check_sharded_result(actual: Tensor, expected: Tensor) raises:
    assert_equal(actual.shape(), expected.shape())
    var lhs = actual.values()
    var rhs = expected.values()
    for i in range(len(lhs)):
        assert_true(abs(lhs[i] - rhs[i]) <= 2e-6 + 2e-6 * abs(rhs[i]))


def sharded_training(fixture: Fixture) raises:
    var weight = fixture.tensor("weight", tracked=True)
    var x = fixture.tensor("x", tracked=True)
    var dense_x = fixture.tensor("x", tracked=True)
    var target = fixture.tensor("target")
    var devices: List[Optional[GPU]] = [
        fixture.device.copy(),
        fixture.peer.copy(),
    ]
    var split = ShardedTensor.split(weight.detach(), devices, -1, [1, 2])
    var params = List[Tensor]()
    for part in split.shards():
        params.append(
            Tensor.from_typed(part.clone().as_typed(), requires_grad=True)
        )
    var shards = ShardedTensor(params.copy(), 1)
    var labels = ShardedTensor.split(target, devices, 1, [1, 2]).shards()
    var first = _sharded_adamw(params[0])
    var second = _sharded_adamw(params[1])
    var optimizer = OptimizerGroup(
        [first.optimizer.copy(), second.optimizer.copy()]
    )
    var dense = _sharded_adamw(weight)
    for step in range(2):
        optimizer.zero_grad()
        dense.zero_grad()
        x.zero_grad()
        dense_x.zero_grad()
        var outputs = shards.left_matmul(x)
        var local = outputs.shards()
        for i in range(len(local)):
            _assert_placement(local[i].device(), devices[i])
        var losses = all_reduce_sum(
            [
                (local[0] - labels[0]).square().sum(),
                (local[1] - labels[1]).square().sum(),
            ]
        )
        _ = losses[0].backward()
        for i in range(len(params)):
            _assert_placement(params[i].grad_tensor().device(), devices[i])
        var unsharded = dense_x @ weight
        var dense_loss = (unsharded - target).square().sum()
        _ = dense_loss.backward()
        var dw = ShardedTensor(
            [params[0].grad_tensor(), params[1].grad_tensor()], 1
        )
        var observations: List[Tensor] = [
            outputs.gather(fixture.device),
            losses[0].copy(),
            x.grad_tensor(),
            dw.gather(fixture.device),
        ]
        var expected: List[Tensor] = [
            unsharded.copy(),
            dense_loss.copy(),
            dense_x.grad_tensor(),
            weight.grad_tensor(),
        ]
        var names: List[String] = ["output", "loss", "dx", "dw"]
        for i in range(len(names)):
            _check_sharded_result(observations[i], expected[i])
            fixture.emit(String(t"{names[i]}_{step}"), observations[i])
        optimizer.step()
        dense.step()
        assert_true(first.parameter().is_same(params[0]))
        assert_true(second.parameter().is_same(params[1]))
        var first_moments = ShardedTensor(
            [
                first.optimizer.first_moments()[0].copy(),
                second.optimizer.first_moments()[0].copy(),
            ],
            1,
        )
        var second_moments = ShardedTensor(
            [
                first.optimizer.second_moments()[0].copy(),
                second.optimizer.second_moments()[0].copy(),
            ],
            1,
        )
        observations = [
            shards.gather(fixture.device),
            first_moments.gather(fixture.device),
            second_moments.gather(fixture.device),
        ]
        expected = [
            weight.copy(),
            dense.optimizer.first_moments()[0].copy(),
            dense.optimizer.second_moments()[0].copy(),
        ]
        names = ["weight", "first", "second"]
        for i in range(len(names)):
            _check_sharded_result(observations[i], expected[i])
            fixture.emit(String(t"{names[i]}_{step}"), observations[i])


def main() raises:
    var args = argv()
    if len(args) < 4:
        raise Error(
            "usage: run_fixtures <input-file> <cpu|gpu|multi-gpu> <case>..."
        )
    var device: Optional[GPU] = None
    var peer: Optional[GPU] = None
    match args[2]:
        case "cpu":
            pass
        case "gpu":
            device = GPU()
        case "multi-gpu":
            var first = GPU(0)
            var second = GPU(1)
            assert_equal(first.ordinal(), 0)
            assert_equal(second.ordinal(), 1)
            assert_false(first.is_same_stream(second))
            device = first^
            peer = second^
        case _:
            raise Error("backend must be cpu, gpu or multi-gpu")
    if case .Some(gpu) = device:
        print(t"# MAX {gpu.api()} device {gpu.ordinal()}: {gpu.name()}")
    if case .Some(gpu) = peer:
        print(t"# MAX {gpu.api()} device {gpu.ordinal()}: {gpu.name()}")
    var fixture = Fixture("", read_inputs(String(args[1])), device^, peer^)
    for index in range(3, len(args)):
        fixture.name = String(args[index])
        match fixture.name:
            case "device_transfer":
                device_transfer(fixture)
            case "deferred_multi_device":
                deferred_multi_device(fixture)
            case "sharded_collectives":
                sharded_collectives(fixture)
            case "sharded_training":
                sharded_training(fixture)
            case "custom_gemm":
                custom_gemm(fixture)
            case "custom_inspection":
                custom_inspection(fixture)
            case "variable_binding":
                variable_binding(fixture)
            case "jit_replay":
                jit_replay(fixture)
            case "jit_symbolic":
                jit_symbolic(fixture)
            case "jit_training":
                jit_training(fixture)
            case "deferred_fusion":
                deferred_fusion(fixture)
            case "deferred_training":
                deferred_training(fixture)
            case "deferred_adjoint":
                deferred_adjoint(fixture)
            case "deferred_realization":
                deferred_realization(fixture)
            case "deferred_assignment":
                deferred_assignment(fixture)
            case "deferred_views":
                deferred_views(fixture)
            case "optimizer_fused":
                optimizer_fused(fixture)
            case "optimizer_groups":
                optimizer_groups(fixture)
            case "optimizer_muon":
                optimizer_muon(fixture)
            case "offline_classifier":
                offline_classifier(fixture)
            case "normalization_layers":
                normalization_layers(fixture)
            case "spatial_layers":
                spatial_layers(fixture)
            case "sequence_layers":
                sequence_layers(fixture)
            case "attention_layer":
                attention_layer(fixture)
            case "categorical_losses":
                categorical_losses(fixture)
            case "offline_records":
                offline_records(fixture)
            case "spatial_convolution":
                spatial_convolution(fixture)
            case "spatial_transposed":
                spatial_transposed(fixture)
            case "spatial_rank":
                spatial_rank(fixture)
            case "spatial_pooling":
                spatial_pooling(fixture)
            case "spatial_interpolation":
                spatial_interpolation(fixture)
            case "layer_relu_backward":
                layer_relu_backward(fixture)
            case "train_sgd":
                train_sgd(fixture)
            case "train_muon_adamw":
                train_muon_adamw(fixture)
            case "axis_sum":
                axis_sum(fixture)
            case "axis_reductions":
                axis_reductions(fixture)
            case "reduction_backward":
                reduction_backward(fixture)
            case "stable_normalization":
                stable_normalization(fixture)
            case "typed_reductions":
                typed_reductions(fixture)
            case "scans_ordering":
                scans_ordering(fixture)
            case "empty_view":
                empty_view(fixture)
            case "scalar_roundtrip":
                scalar_roundtrip(fixture)
            case "tensor_metadata":
                tensor_metadata(fixture)
            case "tensor_creation":
                tensor_creation(fixture)
            case "tensor_hashing":
                tensor_hashing(fixture)
            case "transposed_offset_view":
                transposed_offset_view(fixture)
            case "movement_chain":
                movement_chain(fixture)
            case "movement_padding":
                movement_padding(fixture)
            case "elementwise_backward":
                elementwise_backward(fixture)
            case "indexed_reads":
                indexed_reads(fixture)
            case "gather_mask":
                gather_mask(fixture)
            case "indexed_writes":
                indexed_writes(fixture)
            case "scatter_updates":
                scatter_updates(fixture)
            case "concat_split":
                concat_split(fixture)
            case "matmul_vectors":
                matmul_vectors(fixture)
            case "matmul_broadcast":
                matmul_broadcast(fixture)
            case "matmul_empty":
                matmul_empty(fixture)
            case "einsum":
                einsum(fixture)
            case "qr":
                qr(fixture)
            case "svd":
                svd(fixture)
            case "gradient_seeds":
                gradient_seeds(fixture)
            case "gradient_repeated":
                gradient_repeated(fixture)
            case "gradient_higher":
                gradient_higher(fixture)
            case "detach_assign":
                detach_assign(fixture)
            case "tied_parameter":
                tied_parameter(fixture)
            case "random_streams":
                random_streams(fixture)
            case "random_initializers":
                random_initializers(fixture)
            case "random_sampling":
                random_sampling(fixture)
            case "random_dropout":
                random_dropout(fixture)
            case "random_distributions":
                random_distributions(fixture)
            case "stored_parameter":
                stored_parameter(fixture)
            case _:
                raise Error(t"unknown fixture {fixture.name}")
