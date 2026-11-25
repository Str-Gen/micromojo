from std.sys import argv
from std.testing import assert_equal, assert_raises, assert_true
from replay_support import supports_float64

from mojograd import (
    AdamW,
    BatchNorm,
    Conv2d,
    FileTensor,
    GPU,
    Linear,
    Muon,
    OptimizerGroup,
    RNG,
    SafeArchive,
    SafeWriter,
    StateDict,
    Stateful,
    Tensor,
    TypedTensor,
    get_parameters,
    get_state_dict,
    load_checkpoint,
    load_state_dict,
    save_checkpoint,
)


def _copy_entry[
    dtype: DType
](
    mut source: SafeArchive,
    mut target: SafeWriter,
    name: String,
    device: Optional[GPU],
) raises:
    var tensor = source.load[dtype](name, device=device)
    assert_equal(tensor.is_gpu(), Bool(device))
    target.add(name, tensor)


def exchange(directory: String, device: Optional[GPU]) raises:
    var source = SafeArchive(directory + "/upstream.safetensors")
    var meta = source.metadata()
    assert_equal(meta["description"], "state 😃")
    assert_equal(len(source.names()), 16)
    var target = SafeWriter()
    _copy_entry[.bool](source, target, "BOOL", device)
    _copy_entry[.int8](source, target, "I8", device)
    _copy_entry[.uint8](source, target, "U8", device)
    _copy_entry[.int16](source, target, "I16", device)
    _copy_entry[.uint16](source, target, "U16", device)
    _copy_entry[.int32](source, target, "I32", device)
    _copy_entry[.uint32](source, target, "U32", device)
    _copy_entry[.int64](source, target, "I64", device)
    _copy_entry[.uint64](source, target, "U64", device)
    _copy_entry[.float16](source, target, "F16", device)
    _copy_entry[.bfloat16](source, target, "BF16", device)
    _copy_entry[.float32](source, target, "F32", device)
    if supports_float64(device):
        _copy_entry[.float64](source, target, "F64", device)
    else:
        with assert_raises(contains="Metal does not support float64"):
            _ = source.load[.float64]("F64", device=device)
    _copy_entry[.float32](source, target, 'key"\\\n☃😃', device)
    _copy_entry[.int32](source, target, "", device)
    _copy_entry[.float32](source, target, "scalar", device)
    var matrix = TypedTensor[.int32]([0, 1, 2, 3, 4, 5], [2, 3], device=device)
    target.add("view", matrix.shrink([(0, 2), (1, 3)]).permute([1, 0]))
    with assert_raises():
        target.add("view", matrix)
    with assert_raises():
        _ = source.load[.float32]("U64")
    with assert_raises():
        _ = source.shape("absent")
    target.save(directory + "/mojo.safetensors", metadata=meta)
    target.save(directory + "/mojo.safetensors", metadata=meta)
    with assert_raises():
        target.save(
            directory + "/protected"
        )  # A directory cannot be replaced with a checkpoint.

    var raw = FileTensor[.int32](directory + "/raw", [2, 3], offset=4)
    var values = raw.materialize(device=device)
    assert_equal(values.is_gpu(), Bool(device))
    assert_true(values.values() == [0, 1, 2, 3, 4, 5])
    assert_true(
        values.shrink([(0, 2), (1, 3)]).permute([1, 0]).values() == [1, 4, 2, 5]
    )
    var empty = FileTensor[.int32](directory + "/raw", [3, 0], offset=28)
    assert_true(empty.materialize(device=device).shape() == [3, 0])
    with assert_raises():
        _ = FileTensor[.int32](directory + "/raw", [7], offset=4)


def tagged_state(directory: String, device: Optional[GPU]) raises:
    var rng = RNG(13, default_device=device)
    var conv = Conv2d(rng, 3, 5, [3, 3], device=device)
    var weight = conv.weight.copy()
    var bias = conv.bias.value().copy()
    var state = get_state_dict(conv)
    assert_true(state.names() == ["weight", "bias"])
    assert_equal(len(get_parameters(conv)), 2)
    var good = SafeArchive(directory + "/conv.safetensors")
    load_state_dict(conv, good)
    assert_true(weight.is_same(conv.weight))
    assert_true(bias.is_same(conv.bias.value()))
    assert_true(weight.values() == good.load[.float32]("weight").values())
    assert_true(bias.values() == good.load[.float32]("bias").values())

    var old = weight.values()
    var malformed = SafeArchive(directory + "/bad-shape.safetensors")
    with assert_raises():
        load_state_dict(conv, malformed)
    assert_true(weight.values() == old)

    var missing = SafeArchive(directory + "/partial.safetensors")
    with assert_raises():
        load_state_dict(conv, missing)
    assert_true(weight.values() == old)
    load_state_dict(conv, missing, strict=False)
    assert_true(weight.values() == missing.load[.float32]("weight").values())

    var norm = BatchNorm(1, track_running_stats=False, device=device)
    var bn = SafeArchive(directory + "/norm.safetensors")
    var norm_state = get_state_dict(norm)
    assert_true(norm_state.names() == ["weight", "bias", "num_batches_tracked"])
    assert_equal(len(norm_state.parameters()), 2)
    load_state_dict(norm, bn)
    assert_equal(norm.num_batches_tracked(), 7)


struct Model(Stateful):
    var linear: Linear
    var norm: BatchNorm

    def __init__(out self, mut rng: RNG, device: Optional[GPU]) raises:
        self.linear = Linear(rng, 3, 2, bias=False, device=device)
        self.norm = BatchNorm(2, device=device)
        var weight = TypedTensor[.float32](
            [0.2, -0.3, 0.4, 0.1, 0.5, -0.25], [2, 3], device=device
        )
        self.linear.weight.assign(Tensor.from_typed(weight))

    def add_state(self, mut state: StateDict, prefix: String) raises:
        self.linear.add_state(
            state, prefix + ".linear" if prefix else String("linear")
        )
        self.norm.add_state(
            state, prefix + ".norm" if prefix else String("norm")
        )

    def optimizers(self, lr: Float32) raises -> OptimizerGroup:
        var adam = AdamW(
            [self.norm.weight.value().copy(), self.norm.bias.value().copy()],
            lr=lr,
            b1=0.8,
            b2=0.9,
            weight_decay=0.02,
        )
        var muon = Muon(
            self.linear.weight,
            lr=0.015,
            weight_decay=0.03,
            momentum=0.7,
            ns_steps=2,
        )
        return OptimizerGroup([adam.optimizer.copy(), muon.optimizer.copy()])


def step(
    mut model: Model, group: OptimizerGroup, mut rng: RNG, device: Optional[GPU]
) raises -> Tuple[Tensor, Tensor]:
    group.zero_grad()
    var x = Tensor.from_typed(
        TypedTensor[.float32](
            [1, 2, -1, 0.5, -0.5, 1, -1, 1, 3, 2, 0, -2], [4, 3], device=device
        )
    )
    var y = Tensor.from_typed(
        TypedTensor[.float32](
            [1, -0.5, 0.25, 0, -1, 0.75, 0, 2], [4, 2], device=device
        )
    )
    var prediction = (model.norm(model.linear(x), training=True)).dropout(
        rng, 0.25, training=True
    )
    var error = prediction - y
    var loss = (error * error).mean()
    loss.backward()
    group.step()
    return (prediction^, loss^)


def _save_result(
    path: String,
    state: StateDict,
    outputs: Tuple[Tensor, Tensor],
    group: OptimizerGroup,
    mut rng: RNG,
    device: Optional[GPU],
) raises:
    var writer = SafeWriter()
    state.save(writer)
    writer.add("prediction", outputs[0].detach().as_typed())
    writer.add("loss", outputs[1].detach().as_typed())
    writer.add("next_cpu_draw", rng.rand[.float32]([9]))
    if device:
        writer.add("next_gpu_draw", rng.rand[.float32]([9], device=device))
    var params = group.parameters()
    for i in range(len(params)):
        writer.add(String(t"grad.{i}"), params[i].grad_tensor().as_typed())
    writer.save(path)


def resume(directory: String, device: Optional[GPU]) raises:
    var rng = RNG(0)
    var model = Model(rng, device)
    rng.manual_seed(203)
    _ = rng.rand[.float32](
        [3]
    )  # Use the CPU stream first even on the GPU runner.
    var group = model.optimizers(0.025)
    var state = StateDict()
    model.add_state(state, "model")
    group.add_state(state, "optimizer")
    _ = step(model, group, rng, device)
    group[0].set_learning_rate(0.017)
    save_checkpoint(directory + "/checkpoint.safetensors", state, rng)
    var output = step(model, group, rng, device)
    _save_result(
        directory + "/uninterrupted.safetensors",
        state,
        output,
        group,
        rng,
        device,
    )

    var restored_rng = RNG(91)
    var restored_model = Model(restored_rng, device)
    var restored_group = restored_model.optimizers(0.75)
    var restored_state = StateDict()
    restored_model.add_state(restored_state, "model")
    restored_group.add_state(restored_state, "optimizer")
    var weight = restored_model.linear.weight.copy()
    var momentum = restored_group[1].momentum_buffers()[0].copy()
    var before = weight.values()
    with assert_raises():
        load_checkpoint(
            directory + "/invalid-rng.safetensors", restored_state, restored_rng
        )
    assert_true(weight.values() == before)
    load_checkpoint(
        directory + "/checkpoint.safetensors", restored_state, restored_rng
    )
    assert_true(weight.is_same(restored_group[1].parameter()))
    assert_true(momentum.is_same(restored_group[1].momentum_buffers()[0]))
    assert_equal(restored_group[0].learning_rate(), Float32(0.017))
    assert_equal(restored_model.norm.num_batches_tracked(), 1)
    var restored_output = step(
        restored_model, restored_group, restored_rng, device
    )
    _save_result(
        directory + "/resumed.safetensors",
        restored_state,
        restored_output,
        restored_group,
        restored_rng,
        device,
    )

    if not device:
        load_checkpoint(
            directory + "/reference-checkpoint.safetensors",
            restored_state,
            restored_rng,
        )
        var exchanged_output = step(
            restored_model, restored_group, restored_rng, device
        )
        _save_result(
            directory + "/exchanged.safetensors",
            restored_state,
            exchanged_output,
            restored_group,
            restored_rng,
            device,
        )


def main() raises:
    var args = argv()
    if len(args) != 3:
        raise Error("expected a fixture directory and cpu or gpu")
    var directory = String(args[1])
    var device: Optional[GPU] = None
    if args[2] == "gpu":
        device = GPU()
    elif args[2] != "cpu":
        raise Error("expected cpu or gpu")
    if case .Some(gpu) = device:
        print(t"# MAX {gpu.api()} device {gpu.ordinal()}: {gpu.name()}")
    for name in [
        "short",
        "duplicate",
        "gap",
        "overlap",
        "bad-dtype",
        "bad-escape",
        "bad-empty",
        "trailing",
    ]:
        with assert_raises():
            _ = SafeArchive(directory + "/" + name)
    exchange(directory, device)
    tagged_state(directory, device)
    resume(directory, device)
    print("Checkpoint assertions passed")
