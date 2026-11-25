"""Run named differential fixtures through native Mojo."""

from std.sys import argv

from mojograd import AdamW, GPU, Muon, Slice, Tensor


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
                    values.append(Float32(Float64(String(value))))
            inputs[name] = TensorInput(shape^, values^)
    return inputs^


@fieldwise_init
struct Fixture:
    var name: String
    var inputs: Dict[String, TensorInput]
    var device: Optional[GPU]

    def tensor(self, name: String, *, tracked: Bool = False) raises -> Tensor:
        ref input = self.inputs[self.name + "." + name]
        if case .Some(device) = self.device:
            return Tensor.on_gpu(
                device, input.values, input.shape.copy(), requires_grad=tracked
            )
        return Tensor(
            input.values.copy(), input.shape.copy(), requires_grad=tracked
        )

    def emit_tensor(
        self,
        name: String,
        shape: List[Int],
        values: List[Float32],
        dtype: DType,
        on_gpu: Bool,
    ):
        var device = "GPU" if on_gpu else "CPU"
        print(
            t'{self.name}.{name}\t{{"shape": {shape}, "dtype": "{dtype}", '
            t'"device": "{device}", "values": {values}}}'
        )

    def emit(self, name: String, tensor: Tensor) raises:
        self.emit_tensor(
            name,
            tensor.shape(),
            tensor.values(),
            tensor.dtype(),
            tensor.is_gpu(),
        )

    def emit_gradient(self, name: String, tensor: Tensor) raises:
        var grad = tensor._node[].gradient()
        self.emit_tensor(
            name,
            tensor.shape(),
            grad.read(),
            grad.buffer.dtype,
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
    var weights = Muon(
        fixture.tensor("weight", tracked=True), lr=0.04, weight_decay=0.01
    )
    var biases = AdamW(fixture.tensor("bias", tracked=True), lr=0.02)
    for epoch in range(51):
        var error = (
            x @ weights.parameter() + biases.parameter()
        ).relu() - target
        var loss = (error * error).mean()
        if epoch % 10 == 0:
            fixture.emit(String(t"loss_{epoch}"), loss)
        loss.backward()
        weights.step()
        biases.step()
    fixture.emit("weight", weights.parameter())
    fixture.emit("bias", biases.parameter())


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


def stored_parameter(fixture: Fixture) raises:
    var stored = fixture.tensor("weight", tracked=True)
    var optimizer = AdamW(stored, lr=0.02)
    fixture.emit("before", stored)
    (stored * fixture.tensor("gradient")).sum().backward()
    optimizer.step()
    var registered = optimizer.parameter()
    fixture.emit("stored", stored)
    fixture.emit("registered", registered)
    var same_handle = Pointer(to=stored._node[]) == Pointer(
        to=registered._node[]
    )
    fixture.emit_bool("same_handle", same_handle)


def main() raises:
    var args = argv()
    if len(args) < 4:
        raise Error("usage: run_fixtures <input-file> <cpu|gpu> <case>...")
    var device: Optional[GPU] = None
    match args[2]:
        case "cpu":
            pass
        case "gpu":
            device = GPU()
        case _:
            raise Error("backend must be cpu or gpu")
    var fixture = Fixture("", read_inputs(String(args[1])), device^)
    for index in range(3, len(args)):
        fixture.name = String(args[index])
        match fixture.name:
            case "layer_relu_backward":
                layer_relu_backward(fixture)
            case "train_sgd":
                train_sgd(fixture)
            case "train_muon_adamw":
                train_muon_adamw(fixture)
            case "axis_sum":
                print(
                    'axis_sum.unsupported\t"axis reduction and seeded backward"'
                )
            case "empty_view":
                empty_view(fixture)
            case "scalar_roundtrip":
                scalar_roundtrip(fixture)
            case "transposed_offset_view":
                transposed_offset_view(fixture)
            case "movement_chain":
                movement_chain(fixture)
            case "movement_padding":
                movement_padding(fixture)
            case "elementwise_backward":
                elementwise_backward(fixture)
            case "stored_parameter":
                stored_parameter(fixture)
            case _:
                raise Error(t"unknown fixture {fixture.name}")
